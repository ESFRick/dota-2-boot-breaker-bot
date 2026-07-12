"""Exact rectangle geometry predictor for Boot Bash.

This replaces the v0.60/v0.61 SDF-gradient raycaster.  The rendered board is
converted into a union of small axis-aligned rectangles and the boot centre is
traced with swept collisions against their radius-expanded bounds.  Therefore a
collision normal can only be horizontal, vertical, or an explicit corner tie;
there is no distance-field gradient that can invent a diagonal normal.

The module deliberately separates three things:
* extraction of a conservative colour mask from a frame;
* lossless-ish rectangle decomposition of that mask;
* exact collision/routing with an uncertainty gate.

A route is considered control-safe only when small perturbations of the current
visual state preserve the collision signature and endpoint.  Otherwise callers
fall back to the direct visual trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, inf
from time import perf_counter
from typing import Iterable, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Rect:
    left: float
    top: float
    right: float
    bottom: float
    tag: str = "tile"

    def expanded(self, radius: float) -> "Rect":
        return Rect(
            self.left - radius,
            self.top - radius,
            self.right + radius,
            self.bottom + radius,
            self.tag,
        )


@dataclass(frozen=True)
class GeometryEvent:
    t: float
    x: float
    y: float
    nx: int
    ny: int
    kind: str
    tag: str


@dataclass(frozen=True)
class GeometryRoute:
    landing_x: float
    seconds: float
    hits: tuple[GeometryEvent, ...]


@dataclass(frozen=True)
class BoardPrediction:
    landing_x: float
    seconds: float
    collisions: int
    confidence: float
    first_event: Optional[GeometryEvent]
    endpoint_spread: float
    stable: bool


@dataclass(frozen=True)
class BoardMapSnapshot:
    rects: tuple[Rect, ...]
    expanded_rects: tuple[Rect, ...]
    coverage: float
    built_at: float
    build_ms: float
    raw_rect_count: int
    geometry_quality: float
    boot_local: Optional[tuple[float, float]]


@dataclass(frozen=True)
class _SweepHit:
    t: float
    x: float
    y: float
    nx: int
    ny: int
    rect: Rect


def _axis_times(origin: float, velocity: float, low: float, high: float) -> tuple[float, float]:
    if abs(velocity) < 1e-12:
        if low <= origin <= high:
            return -inf, inf
        return inf, -inf
    a = (low - origin) / velocity
    b = (high - origin) / velocity
    return (a, b) if a <= b else (b, a)


def _point_inside(rect: Rect, x: float, y: float, eps: float = 1e-5) -> bool:
    return rect.left + eps < x < rect.right - eps and rect.top + eps < y < rect.bottom - eps


def first_hit(
    x: float,
    y: float,
    vx: float,
    vy: float,
    rects: Iterable[Rect],
    max_t: float,
) -> Optional[_SweepHit]:
    """First point-vs-AABB swept hit.

    Rectangles passed here are already expanded by the boot radius.  A point
    that begins infinitesimally inside its previous collision rectangle is not
    allowed to re-hit it at t=0; the caller has already nudged it outward after
    the previous reflection.
    """
    best: Optional[_SweepHit] = None
    eps_t = 1e-7
    for rect in rects:
        if _point_inside(rect, x, y):
            # This can happen from visual centre jitter after a real impact.
            # A re-hit at zero would create a fictitious ping-pong loop.
            continue
        tx_in, tx_out = _axis_times(x, vx, rect.left, rect.right)
        ty_in, ty_out = _axis_times(y, vy, rect.top, rect.bottom)
        enter = max(tx_in, ty_in)
        leave = min(tx_out, ty_out)
        if leave < max(enter, 0.0) or enter > max_t:
            continue
        t = max(0.0, enter)
        if t <= eps_t:
            # Touching but moving away or a numerical contact from the last
            # nudge must not consume the next route segment.
            continue
        tie_eps = 1e-6
        if abs(tx_in - ty_in) <= tie_eps:
            nx = -1 if vx > 0.0 else 1
            ny = -1 if vy > 0.0 else 1
        elif tx_in > ty_in:
            nx = -1 if vx > 0.0 else 1
            ny = 0
        else:
            nx = 0
            ny = -1 if vy > 0.0 else 1
        candidate = _SweepHit(t=t, x=x + vx * t, y=y + vy * t, nx=nx, ny=ny, rect=rect)
        if best is None or candidate.t < best.t:
            best = candidate
    return best


def trace_to_roof(
    *,
    x: float,
    y: float,
    vx: float,
    vy: float,
    roof_y: float,
    rects: Iterable[Rect],
    max_time: float,
    max_hits: int,
) -> Optional[GeometryRoute]:
    """Trace a constant-speed route until a descending roof crossing."""
    rects = tuple(rects)
    px, py, pvx, pvy = float(x), float(y), float(vx), float(vy)
    elapsed = 0.0
    hits: list[GeometryEvent] = []
    # Move a very short distance along the observed direction before the first
    # sweep. It avoids a false immediate collision when the detected sprite
    # centre is one or two pixels into the visual edge of the block it just hit.
    initial_speed = hypot(pvx, pvy)
    if initial_speed > 1e-6:
        initial_nudge = min(1.5, 0.0015 * initial_speed)
        px += pvx / initial_speed * initial_nudge
        py += pvy / initial_speed * initial_nudge

    while elapsed < max_time and len(hits) < max_hits:
        remaining = max_time - elapsed
        roof_t = inf
        if pvy > 1e-8:
            candidate = (roof_y - py) / pvy
            if 0.0 <= candidate <= remaining:
                roof_t = candidate
        hit = first_hit(px, py, pvx, pvy, rects, min(remaining, roof_t))
        if hit is None:
            if roof_t < inf:
                return GeometryRoute(px + pvx * roof_t, elapsed + roof_t, tuple(hits))
            return None

        # The cart roof is terminal even when a visual rectangle coincides with
        # it. A speculative post-roof reflection cannot influence this catch.
        if roof_t <= hit.t + 1e-7:
            return GeometryRoute(px + pvx * roof_t, elapsed + roof_t, tuple(hits))

        if hit.rect.tag.startswith("wall_"):
            kind = hit.rect.tag
        elif hit.nx and hit.ny:
            kind = "tile_corner"
        elif hit.nx:
            kind = "tile_vertical"
        else:
            kind = "tile_horizontal"
        hits.append(
            GeometryEvent(
                t=elapsed + hit.t,
                x=hit.x,
                y=hit.y,
                nx=hit.nx,
                ny=hit.ny,
                kind=kind,
                tag=hit.rect.tag,
            )
        )
        if hit.nx:
            pvx = -pvx
        if hit.ny:
            pvy = -pvy
        # Nudge outside the selected face(s). The nudge is small relative to
        # the radius but greater than the raster-extraction quantisation.
        norm = hypot(hit.nx, hit.ny)
        nudge = 0.65
        px = hit.x + (hit.nx / max(norm, 1e-6)) * nudge
        py = hit.y + (hit.ny / max(norm, 1e-6)) * nudge
        elapsed += hit.t + 1e-6
    return None


class RectBoardPredictor:
    """Visual board extractor + exact rectangle route predictor.

    The public methods intentionally match the former ``BoardRaycaster`` API
    so BootBot can keep its background snapshot worker and all trace plumbing.
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        board_width: int,
        wall_left: float,
        wall_right: float,
        catch_y: float,
        x_scale: float,
        map_downscale: float = 1.0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.board_width = int(board_width)
        self.wall_left = float(wall_left)
        self.wall_right = float(wall_right)
        self.catch_y = float(catch_y)
        self.x_scale = float(x_scale)
        # Kept only for call compatibility. Exact geometry uses a compact
        # internally downsampled binary mask and returns full-space rectangles.
        self.map_downscale = float(np.clip(map_downscale, 0.45, 1.0))
        self.play_top = max(0, int(round(18.0 * self.x_scale)))
        self.map_bottom = min(self.height, int(round(self.catch_y - 22.0 * self.x_scale)))
        self.boot_radius = max(6.0, 16.0 * self.x_scale)
        self.boot_clear_radius = max(28.0, 33.0 * self.x_scale)
        self.side_exclusion = max(4, int(round(7.0 * self.x_scale)))
        self.max_time = 2.5
        self.max_collisions = 18
        self.max_update_interval = 0.65
        self._snapshot: Optional[BoardMapSnapshot] = None
        self._last_update_time: Optional[float] = None
        self._validation_streak = 0
        self._validation_failures = 0
        # A single correct collision can happen by coincidence on a coarse
        # visual map.  Two consecutive observed deflections are the minimum
        # evidence before geometry may change the cart's live catch target.
        self.required_validation_streak = 2
        self._pending_first: Optional[tuple[float, float, GeometryEvent]] = None
        self._disabled_until: float = 0.0
        # Last validation is intentionally retained for trace/audit after the
        # pending event is consumed.  It lets a failed run distinguish a bad
        # visual map from a tracker timing/association problem.
        self.last_validation_status: str = "none"
        self.last_validation_distance: Optional[float] = None
        self.last_validation_time_error: Optional[float] = None
        self.last_validation_axis_ok: Optional[bool] = None

    @property
    def ready(self) -> bool:
        return self._snapshot is not None

    @property
    def coverage(self) -> float:
        return 0.0 if self._snapshot is None else self._snapshot.coverage

    @property
    def validation_streak(self) -> int:
        return self._validation_streak

    @property
    def disabled(self) -> bool:
        return self._disabled_until > 0.0

    def reset(self) -> None:
        self._snapshot = None
        self._last_update_time = None
        self._validation_streak = 0
        self._validation_failures = 0
        self._pending_first = None
        self._disabled_until = 0.0
        self.last_validation_status = "none"
        self.last_validation_distance = None
        self.last_validation_time_error = None
        self.last_validation_axis_ok = None

    @staticmethod
    def _find_runs(values: np.ndarray, *, minimum: int, merge_gap: int = 1) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        start: Optional[int] = None
        last = -10
        for idx in np.flatnonzero(values):
            index = int(idx)
            if start is None:
                start = last = index
                continue
            if index <= last + merge_gap + 1:
                last = index
                continue
            if last - start + 1 >= minimum:
                runs.append((start, last + 1))
            start = last = index
        if start is not None and last - start + 1 >= minimum:
            runs.append((start, last + 1))
        return runs

    def _colour_mask(self, frame: np.ndarray, boot_x: Optional[float], boot_y: Optional[float]) -> np.ndarray:
        """Conservative tile material mask, before rectangle decomposition."""
        full = np.zeros((self.height, self.width), dtype=np.uint8)
        if frame.ndim != 3:
            return full
        height = min(self.height, frame.shape[0])
        width = min(self.board_width, frame.shape[1])
        y0 = min(max(0, self.play_top), height)
        y1 = min(max(y0, self.map_bottom), height)
        if width <= 0 or y1 <= y0:
            return full
        roi = frame[y0:y1, :width]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Warm breakable/cream blocks, blue blocks and green reward blocks.
        # Background blue is low-value and excluded by the V lower bound.
        warm = cv2.inRange(hsv, (4, 30, 70), (38, 255, 255))
        cream = cv2.inRange(hsv, (8, 10, 115), (35, 205, 255))
        cyan = cv2.inRange(hsv, (76, 38, 105), (114, 255, 255))
        green = cv2.inRange(hsv, (34, 34, 85), (88, 255, 255))
        mask = cv2.bitwise_or(cv2.bitwise_or(warm, cream), cv2.bitwise_or(cyan, green))
        # Fill only one/two pixel seams in a block face. Large closing kernels
        # were the source of v0.60's false diagonal contours.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
        # Side walls are analytic geometry. Excluding their decorative pixels
        # keeps extraction focused on destructible interior blocks.
        edge = min(self.side_exclusion, max(0, width // 6))
        if edge:
            mask[:, :edge] = 0
            mask[:, max(0, width - edge):] = 0
        full[y0:y1, :width] = mask
        if boot_x is not None and boot_y is not None:
            cx = int(round(boot_x))
            cy = int(round(boot_y))
            cv2.circle(full, (cx, cy), int(round(self.boot_clear_radius)), 0, -1)
        return full

    def _mask_to_rects(self, mask: np.ndarray) -> tuple[Rect, ...]:
        """Decompose a binary mask into vertically merged scanline rectangles.

        This preserves the actual silhouette as a union of axis-aligned boxes
        rather than collapsing a connected brick cluster into one giant box.
        """
        scale = self.map_downscale
        small_w = max(8, int(round(self.board_width * scale)))
        small_h = max(8, int(round(self.map_bottom * scale)))
        compact = cv2.resize(mask[:self.map_bottom, :self.board_width], (small_w, small_h), interpolation=cv2.INTER_AREA)
        binary = compact >= 72
        # Remove isolated coloured particles from effects without joining
        # separated brick islands.  The small kernel is intentionally local.
        binary = cv2.morphologyEx(binary.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0

        active: list[dict[str, int]] = []
        completed: list[tuple[int, int, int, int]] = []
        min_run = max(2, int(round(3.0 * scale)))
        max_edge_drift = max(1, int(round(3.0 * scale)))
        for y in range(small_h):
            runs = self._find_runs(binary[y], minimum=min_run, merge_gap=1)
            matched: set[int] = set()
            next_active: list[dict[str, int]] = []
            for left, right in runs:
                best_idx: Optional[int] = None
                best_overlap = -1
                for idx, rect in enumerate(active):
                    if idx in matched:
                        continue
                    overlap = min(right, rect["right"]) - max(left, rect["left"])
                    if overlap <= 0:
                        continue
                    common = overlap / max(1, min(right - left, rect["right"] - rect["left"]))
                    drift = max(abs(left - rect["left"]), abs(right - rect["right"]))
                    if common >= 0.58 and drift <= max_edge_drift and overlap > best_overlap:
                        best_idx, best_overlap = idx, overlap
                if best_idx is None:
                    next_active.append({"left": left, "right": right, "top": y, "bottom": y + 1})
                else:
                    rect = active[best_idx].copy()
                    rect["left"] = min(rect["left"], left)
                    rect["right"] = max(rect["right"], right)
                    rect["bottom"] = y + 1
                    next_active.append(rect)
                    matched.add(best_idx)
            for idx, rect in enumerate(active):
                if idx not in matched:
                    completed.append((rect["left"], rect["top"], rect["right"], rect["bottom"]))
            active = next_active
        for rect in active:
            completed.append((rect["left"], rect["top"], rect["right"], rect["bottom"]))

        inv = 1.0 / scale
        rects: list[Rect] = []
        min_width = max(4.0, 4.0 * inv)
        min_height = max(3.0, 3.0 * inv)
        for index, (left, top, right, bottom) in enumerate(completed):
            l, t, r, b = left * inv, top * inv, right * inv, bottom * inv
            l = max(float(self.side_exclusion), l)
            r = min(float(self.board_width - self.side_exclusion), r)
            t = max(float(self.play_top), t)
            b = min(float(self.map_bottom), b)
            if r - l < min_width or b - t < min_height:
                continue
            # Reject UI fragments at the very top (the ornate header line),
            # but keep real brick bands that begin lower in the board.
            if t <= self.play_top + 4.0 * self.x_scale and b - t < 9.0 * self.x_scale:
                continue
            rects.append(Rect(l, t, r, b, f"tile_{index}"))
        return tuple(rects)

    def build_snapshot(
        self,
        frame: np.ndarray,
        *,
        boot_x: Optional[float],
        boot_y: Optional[float],
        now: float,
    ) -> Optional[BoardMapSnapshot]:
        started = perf_counter()
        if frame.ndim != 3 or frame.shape[0] < 8 or frame.shape[1] < 8:
            return None
        mask = self._colour_mask(frame, boot_x, boot_y)
        rects = self._mask_to_rects(mask)
        # Explicit walls are not extracted from colours. These coordinates
        # already express permitted boot-centre boundaries in local ROI space.
        wall_pad = max(float(self.width), float(self.height)) * 4.0
        walls = (
            Rect(-wall_pad, -wall_pad, self.wall_left, self.catch_y + wall_pad, "wall_left"),
            Rect(self.wall_right, -wall_pad, wall_pad, self.catch_y + wall_pad, "wall_right"),
            Rect(-wall_pad, -wall_pad, wall_pad, self.play_top, "wall_top"),
        )
        # Tiles are expanded by the boot radius. Walls are already centre-space
        # bounds and intentionally remain unexpanded.
        expanded = tuple(rect.expanded(self.boot_radius) for rect in rects) + walls
        relevant = mask[self.play_top:self.map_bottom, self.side_exclusion:max(self.side_exclusion + 1, self.board_width - self.side_exclusion)]
        coverage = 0.0 if relevant.size == 0 else float(np.count_nonzero(relevant)) / float(relevant.size)
        # A healthy map has some coloured material but not a near-solid field.
        density_ok = 0.005 <= coverage <= 0.78
        count_ok = 1 <= len(rects) <= 1600
        quality = 1.0 if density_ok and count_ok else 0.0
        return BoardMapSnapshot(
            rects=rects,
            expanded_rects=expanded,
            coverage=coverage,
            built_at=float(now),
            build_ms=(perf_counter() - started) * 1000.0,
            raw_rect_count=len(rects),
            geometry_quality=quality,
            boot_local=None if boot_x is None or boot_y is None else (float(boot_x), float(boot_y)),
        )

    def apply_snapshot(self, snapshot: BoardMapSnapshot) -> None:
        self._snapshot = snapshot
        self._last_update_time = snapshot.built_at

    def update(self, frame: np.ndarray, *, boot_x: Optional[float], boot_y: Optional[float], now: float, force: bool = False) -> bool:
        if not force and self.ready and self._last_update_time is not None and now - self._last_update_time < self.max_update_interval:
            return False
        snapshot = self.build_snapshot(frame, boot_x=boot_x, boot_y=boot_y, now=now)
        if snapshot is None:
            self.reset()
            return False
        self.apply_snapshot(snapshot)
        return True

    def carve_collision_region(self, x: float, y: float, *, radius: Optional[float] = None) -> None:
        """Remove exactly one observed destroyed tile from the active state."""
        if self._snapshot is None:
            return
        source = list(self._snapshot.rects)
        if not source:
            return
        influence = self.boot_radius + (40.0 * self.x_scale if radius is None else float(radius))
        best_index: Optional[int] = None
        best_distance = inf
        for index, rect in enumerate(source):
            cx = min(max(x, rect.left), rect.right)
            cy = min(max(y, rect.top), rect.bottom)
            distance = hypot(x - cx, y - cy)
            if distance < best_distance:
                best_distance, best_index = distance, index
        if best_index is None or best_distance > influence:
            return
        del source[best_index]
        wall_pad = max(float(self.width), float(self.height)) * 4.0
        walls = (
            Rect(-wall_pad, -wall_pad, self.wall_left, self.catch_y + wall_pad, "wall_left"),
            Rect(self.wall_right, -wall_pad, wall_pad, self.catch_y + wall_pad, "wall_right"),
            Rect(-wall_pad, -wall_pad, wall_pad, self.play_top, "wall_top"),
        )
        expanded = tuple(rect.expanded(self.boot_radius) for rect in source) + walls
        old = self._snapshot
        self._snapshot = BoardMapSnapshot(
            rects=tuple(source),
            expanded_rects=expanded,
            coverage=old.coverage,
            built_at=old.built_at,
            build_ms=old.build_ms,
            raw_rect_count=len(source),
            geometry_quality=old.geometry_quality,
            boot_local=old.boot_local,
        )

    @staticmethod
    def _signature(route: GeometryRoute) -> tuple[tuple[int, int, str], ...]:
        # A wall reflection in the final few milliseconds can change the exact
        # endpoint by only a few pixels because of visual fit jitter. It is not
        # a different strategic brick route, so exclude that terminal artifact
        # from the route-stability signature while still retaining it in the
        # returned collision list/landing calculation.
        return tuple(
            (event.nx, event.ny, event.kind)
            for event in route.hits
            if not (event.kind.startswith("wall_") and route.seconds - event.t <= 0.10)
        )

    def _single_route(self, x: float, y: float, vx: float, vy: float, limit: float) -> Optional[GeometryRoute]:
        if self._snapshot is None:
            return None
        return trace_to_roof(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            roof_y=self.catch_y,
            rects=self._snapshot.expanded_rects,
            max_time=limit,
            max_hits=self.max_collisions,
        )

    def predict(
        self,
        *,
        x: float,
        y: float,
        vx: float,
        vy: float,
        max_time: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[BoardPrediction]:
        if self._snapshot is None or self._snapshot.geometry_quality <= 0.0:
            return None
        speed = hypot(vx, vy)
        if speed < 90.0 * self.x_scale:
            return None
        limit = self.max_time if max_time is None else float(max_time)
        route = self._single_route(x, y, vx, vy, limit)
        if route is None:
            return None

        # Exact geometry is only useful when it is robust to normal visual
        # measurement noise. Check a compact set of position/velocity variants.
        pos = max(2.0 * self.x_scale, 2.5)
        # The tracker already smooths segment velocity across several samples.
        # This tests the measured residual jitter, not a different outgoing
        # collision branch; large alternative branches are handled by online
        # deflection validation before geometry obtains authority.
        vel = max(7.0 * self.x_scale, 9.0)
        variants = (
            (-pos, 0.0, 0.0, 0.0),
            (pos, 0.0, 0.0, 0.0),
            (0.0, -pos, 0.0, 0.0),
            (0.0, pos, 0.0, 0.0),
            (0.0, 0.0, -vel, 0.0),
            (0.0, 0.0, vel, 0.0),
            (0.0, 0.0, 0.0, -vel),
            (0.0, 0.0, 0.0, vel),
        )
        variants_routes: list[GeometryRoute] = []
        base_signature = self._signature(route)
        stable = True
        for dx, dy, dvx, dvy in variants:
            candidate = self._single_route(x + dx, y + dy, vx + dvx, vy + dvy, limit)
            if candidate is None or self._signature(candidate) != base_signature:
                stable = False
                continue
            variants_routes.append(candidate)
        endpoints = [route.landing_x] + [entry.landing_x for entry in variants_routes]
        spread = max(endpoints) - min(endpoints)
        spread_limit = max(34.0 * self.x_scale, 42.0)
        if spread > spread_limit:
            stable = False

        # Until one future collision has been confirmed on the live board, the
        # predictor remains shadow-only. This stops a fresh HSV extraction from
        # producing a high-confidence wrong command on the very first bounce.
        # A wrong route must return to shadow mode immediately.  The optional
        # cooldown is a diagnostics/state aid only; trust itself is the hard
        # control gate, so callers do not need wall-clock time to stay safe.
        in_cooldown = now is not None and now < self._disabled_until
        trusted = (
            self._validation_streak >= self.required_validation_streak
            and self._validation_failures == 0
            and not in_cooldown
        )
        confidence = 0.0
        if stable:
            confidence = 0.82 + 0.10 * min(1.0, len(variants_routes) / len(variants))
            if not trusted:
                confidence = min(confidence, 0.70)
        if not route.hits:
            # Geometry has no information advantage when no collision lies
            # ahead; direct visible descent is the correct authority.
            confidence = 0.0
        first = route.hits[0] if route.hits else None
        if first is not None:
            # Keep the visual time at which this route was made.  A later
            # observed deflection must match not only its point/axis but its
            # expected time; otherwise an unrelated future hit could falsely
            # validate a stale map.
            self._pending_first = (float(0.0 if now is None else now), first.t, first)
        return BoardPrediction(
            landing_x=float(route.landing_x),
            seconds=float(route.seconds),
            collisions=len(route.hits),
            confidence=float(confidence),
            first_event=first,
            endpoint_spread=float(spread),
            stable=bool(stable and trusted),
        )

    def observe_deflection(
        self,
        *,
        now: float,
        x: float,
        y: float,
        incoming_vx: Optional[float] = None,
        incoming_vy: Optional[float] = None,
        outgoing_vx: Optional[float] = None,
        outgoing_vy: Optional[float] = None,
    ) -> bool:
        """Validate the next real deflection against the predicted position and axis.

        The position check catches a wrong brick/route. When the tracker has
        enough pre/post samples, the normal check also rejects a route that
        predicts a horizontal reflection while the actual boot reverses in Y.
        """
        pending = self._pending_first
        self._pending_first = None
        if pending is None:
            self.last_validation_status = "none"
            self.last_validation_distance = None
            self.last_validation_time_error = None
            self.last_validation_axis_ok = None
            return False
        created_at, predicted_t, event = pending
        distance = hypot(x - event.x, y - event.y)
        tolerance = max(34.0 * self.x_scale, self.boot_radius * 2.8)
        # Segment confirmation naturally arrives one or two visual samples
        # after the actual contact, so this tolerance intentionally includes
        # tracker confirmation latency.  It still rejects a later unrelated
        # brick hit from validating this route.
        expected_at = created_at + predicted_t
        time_tolerance = max(0.24, 0.12 + 3.0 * self.boot_radius / max(110.0 * self.x_scale, 1.0))
        time_ok = abs(float(now) - expected_at) <= time_tolerance
        axis_ok = True
        speed_floor = 110.0 * self.x_scale
        if None not in (incoming_vx, incoming_vy, outgoing_vx, outgoing_vy):
            assert incoming_vx is not None and incoming_vy is not None
            assert outgoing_vx is not None and outgoing_vy is not None
            if event.nx and abs(incoming_vx) >= speed_floor and abs(outgoing_vx) >= speed_floor:
                axis_ok = axis_ok and incoming_vx * outgoing_vx < 0.0
            if event.ny and abs(incoming_vy) >= speed_floor and abs(outgoing_vy) >= speed_floor:
                axis_ok = axis_ok and incoming_vy * outgoing_vy < 0.0
        self.last_validation_distance = float(distance)
        self.last_validation_time_error = float(now - expected_at)
        self.last_validation_axis_ok = bool(axis_ok)
        if distance <= tolerance and time_ok and axis_ok:
            self._validation_streak = min(4, self._validation_streak + 1)
            self._validation_failures = 0
            self.last_validation_status = "match"
            return True
        self._validation_streak = 0
        self._validation_failures += 1
        self._disabled_until = max(self._disabled_until, now + 0.70)
        if not time_ok:
            self.last_validation_status = "time_mismatch"
        elif not axis_ok:
            self.last_validation_status = "axis_mismatch"
        else:
            self.last_validation_status = "position_mismatch"
        return False

    def invalidate_after_deflection(self) -> None:
        self._pending_first = None


# Backwards-compatible alias: BootBot keeps the same construction plumbing,
# but the implementation no longer contains an SDF/distance-transform raycast.
BoardRaycaster = RectBoardPredictor
