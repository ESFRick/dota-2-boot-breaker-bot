"""Generic multi-hypothesis visual tracker for the Boot Bash sprite.

The detector deliberately remains separate from this module. It supplies a
small list of coloured/moving candidate blobs; this tracker decides which
candidate, if any, is the same physical boot across time.

v0.31 changes the recovery rule that caused the v0.30 stalls:
- a short detector gap is an occlusion candidate, not an automatic new flight
  segment;
- association predicts vertical motion with a bounded local acceleration term;
- a segment changes only when the observed motion itself demonstrates a
  deflection (reversal / strong velocity residual / large positional break);
- after an unambiguous short occlusion, the same segment is emitted immediately
  instead of spending two more frames in ``ambiguous_recovery``.

A bright one-frame effect is still safe because it must either beat a coherent
continuation over time or pass the explicit ambiguity probe after a gap.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, hypot, log1p
from typing import Any, Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    quality: float
    payload: Any = None


@dataclass
class Hypothesis:
    """A beam-search path for one possible boot identity."""

    # Observed samples only. Missing frames do not inject fake positions; the
    # model extrapolates between real samples and preserves the local fit.
    samples: list[tuple[float, float, float]]
    score: float
    segment_id: int = 0
    segment_samples: int = 1
    missed_frames: int = 0
    last_transition: str = "acquire"  # acquire | normal | bridged_gap | deflection
    transition_reason: str = "acquire"
    last_observed: bool = True
    last_candidate: Optional[Candidate] = None
    bridge_probe_pending: bool = False
    bridge_probe_samples: int = 0
    last_distance: Optional[float] = None
    last_gate: float = 0.0
    last_predicted_x: Optional[float] = None
    last_predicted_y: Optional[float] = None
    # Retained only across a temporary visual blackout. It prevents a bright
    # impact effect from becoming the reference used to judge the real rebound.
    recovery_anchor: Optional[tuple[float, float, float, float, float]] = None
    rebound_recovery_active: bool = False
    rebound_recovery_samples: int = 0
    # A generic high-residual/vertical-flip split can be caused by a visual
    # effect. It needs an extra observed continuation before it may be emitted
    # to the controller. A direct post-gap rebound below the trusted anchor is
    # the stronger exception and keeps its existing two-frame rule.
    unverified_deflection: bool = False

    def clone(self) -> "Hypothesis":
        return Hypothesis(
            samples=list(self.samples),
            score=self.score,
            segment_id=self.segment_id,
            segment_samples=self.segment_samples,
            missed_frames=self.missed_frames,
            last_transition=self.last_transition,
            transition_reason=self.transition_reason,
            last_observed=self.last_observed,
            last_candidate=self.last_candidate,
            bridge_probe_pending=self.bridge_probe_pending,
            bridge_probe_samples=self.bridge_probe_samples,
            last_distance=self.last_distance,
            last_gate=self.last_gate,
            last_predicted_x=self.last_predicted_x,
            last_predicted_y=self.last_predicted_y,
            recovery_anchor=self.recovery_anchor,
            rebound_recovery_active=self.rebound_recovery_active,
            rebound_recovery_samples=self.rebound_recovery_samples,
            unverified_deflection=self.unverified_deflection,
        )

    @property
    def last(self) -> tuple[float, float, float]:
        return self.samples[-1]


@dataclass(frozen=True)
class TrackerResult:
    candidate: Optional[Candidate]
    history: tuple[tuple[float, float, float], ...]
    vx: float
    vy: float
    ay: float
    confidence: float
    mode: str
    selected_score: float
    runner_up_score: Optional[float]
    segment_changed: bool
    active: bool
    roof_occlusion: bool
    association_gate: float
    selected_distance: Optional[float]
    candidate_count: int
    gated_count: int
    # Diagnostics and safe short-occlusion continuation data.
    segment_id: int
    segment_samples: int
    missed_frames: int
    occlusion_age: float
    predicted_x: Optional[float]
    predicted_y: Optional[float]
    predicted_vx: float
    predicted_vy: float
    transition_reason: str
    bridge_probe_pending: bool


class MultiHypothesisTracker:
    """Track one object through ambiguous visual observations with a bounded beam.

    The tracker preserves several identity hypotheses, but no longer treats a
    missing visual frame as proof that the boot bounced. A normal continuation
    after a short gap remains in the existing segment. A genuinely different
    trajectory starts a fresh segment and is confirmed on the next observation.
    """

    def __init__(
        self,
        *,
        x_scale: float,
        catch_y: float,
        max_hypotheses: int = 12,
        max_speed_ref: float = 2800.0,
        max_accel_ref: float = 14000.0,
        normal_gate_ref: float = 48.0,
        recovery_gate_ref: float = 92.0,
        normal_gap_seconds: float = 0.22,
        confirmed_recovery_gap_seconds: float = 0.62,
        roof_gap_seconds: float = 0.58,
        roof_margin_ref: float = 92.0,
        bridge_probe_gap_seconds: float = 0.090,
        rebound_min_drop_ref: float = 22.0,
        rebound_min_upward_speed_ref: float = 170.0,
        rebound_priority_bonus: float = 2.0,
        max_post_gap_rebound_speed_ratio: float = 0.90,
    ) -> None:
        self.x_scale = x_scale
        self.catch_y = catch_y
        self.max_hypotheses = max_hypotheses
        self.max_speed = max_speed_ref * x_scale
        self.max_accel = max_accel_ref * x_scale
        self.normal_gate = normal_gate_ref * x_scale
        self.recovery_gate = recovery_gate_ref * x_scale
        self.normal_gap_seconds = normal_gap_seconds
        # Identity may survive a collision blackout; no stale position is
        # emitted during it, so control still neutralises uncertainty.
        self.confirmed_recovery_gap_seconds = confirmed_recovery_gap_seconds
        self.roof_gap_seconds = roof_gap_seconds
        self.roof_margin = roof_margin_ref * x_scale
        self.bridge_probe_gap_seconds = bridge_probe_gap_seconds
        self.rebound_min_drop = rebound_min_drop_ref * x_scale
        self.rebound_min_upward_speed = rebound_min_upward_speed_ref * x_scale
        self.rebound_priority_bonus = rebound_priority_bonus
        self.max_post_gap_rebound_speed_ratio = max_post_gap_rebound_speed_ratio
        self.hypotheses: list[Hypothesis] = []
        self._last_emitted_segment: Optional[int] = None
        self._last_result: Optional[TrackerResult] = None

    def reset(self) -> None:
        self.hypotheses.clear()
        self._last_emitted_segment = None
        self._last_result = None

    @property
    def has_active(self) -> bool:
        return bool(self.hypotheses)

    @property
    def last_result(self) -> Optional[TrackerResult]:
        return self._last_result

    def _quality(self, candidate: Candidate) -> float:
        # Candidate scores vary with sprite rotation and capture resolution. Log
        # compression prevents one bright effect from outweighing temporal
        # consistency by colour alone.
        return min(3.4, 0.62 * log1p(max(0.0, candidate.quality)))

    def _kinematics(self, hypothesis: Hypothesis) -> tuple[float, float, float]:
        """Return vx, vy and ay at the latest observed sample.

        x is fitted linearly. y uses a bounded quadratic only when the local
        segment has enough time span; otherwise a stable finite-difference
        fallback is safer than reacting to contour jitter as acceleration.
        """
        points = hypothesis.samples[-6:]
        if len(points) < 2:
            return 0.0, 0.0, 0.0
        latest_t = points[-1][0]
        ts = np.asarray([t - latest_t for t, _x, _y in points], dtype=np.float64)
        xs = np.asarray([x for _t, x, _y in points], dtype=np.float64)
        ys = np.asarray([y for _t, _x, y in points], dtype=np.float64)
        span = float(np.ptp(ts))
        try:
            if len(points) >= 4 and span >= 0.055:
                vx = float(np.polyfit(ts, xs, 1)[0])
                ycoef = np.polyfit(ts, ys, 2)
                vy = float(ycoef[1])
                ay = float(2.0 * ycoef[0])
            else:
                dt = max(points[-1][0] - points[0][0], 1e-4)
                vx = float((points[-1][1] - points[0][1]) / dt)
                vy = float((points[-1][2] - points[0][2]) / dt)
                ay = 0.0
        except (np.linalg.LinAlgError, ValueError):
            return 0.0, 0.0, 0.0

        speed = hypot(vx, vy)
        if speed > self.max_speed and speed > 1e-6:
            factor = self.max_speed / speed
            vx *= factor
            vy *= factor
        ay = max(-self.max_accel, min(self.max_accel, ay))
        return vx, vy, ay

    def _predict(
        self, hypothesis: Hypothesis, now: float
    ) -> tuple[float, float, float, float, float, float]:
        last_t, last_x, last_y = hypothesis.last
        dt = max(0.0, now - last_t)
        vx, vy, ay = self._kinematics(hypothesis)
        predicted_x = last_x + vx * dt
        predicted_y = last_y + vy * dt + 0.5 * ay * dt * dt
        predicted_vy = vy + ay * dt
        return predicted_x, predicted_y, vx, predicted_vy, ay, dt

    def _survival_limit(self, hypothesis: Hypothesis) -> float:
        _t, _x, last_y = hypothesis.last
        if last_y >= self.catch_y - self.roof_margin:
            return self.roof_gap_seconds
        # Initial acquisition stays strict against decorative effects. Only an
        # already confirmed physical segment earns the wider impact-recovery
        # envelope.
        if hypothesis.segment_samples >= 3 or hypothesis.recovery_anchor is not None:
            return self.confirmed_recovery_gap_seconds
        return self.normal_gap_seconds

    @staticmethod
    def _angle_change(vx: float, vy: float, nvx: float, nvy: float) -> float:
        a = hypot(vx, vy)
        b = hypot(nvx, nvy)
        if a < 120.0 or b < 120.0:
            return 0.0
        dot = max(-1.0, min(1.0, (vx * nvx + vy * nvy) / (a * b)))
        return acos(dot)

    def _extend(
        self,
        hypothesis: Hypothesis,
        candidate: Candidate,
        now: float,
        *,
        potentially_ambiguous_after_gap: bool,
    ) -> tuple[Hypothesis, float, float, bool]:
        (
            predicted_x,
            predicted_y,
            expected_vx,
            expected_vy,
            ay,
            dt,
        ) = self._predict(hypothesis, now)
        last_t, last_x, last_y = hypothesis.last
        elapsed = max(now - last_t, 1e-4)
        distance = hypot(candidate.x - predicted_x, candidate.y - predicted_y)

        expected_speed = hypot(expected_vx, expected_vy)
        normal_gate = self.normal_gate + 0.58 * expected_speed * dt + 0.23 * self.max_accel * dt * dt
        normal_gate = min(315.0 * self.x_scale, max(self.normal_gate, normal_gate))
        recovery_gate = self.recovery_gate + 0.92 * self.max_speed * dt + 0.34 * self.max_accel * dt * dt
        recovery_gate = min(520.0 * self.x_scale, max(self.recovery_gate, recovery_gate))
        if distance > recovery_gate:
            raise ValueError("candidate is outside recovery envelope")

        # Velocity measured from the last real observation. Unlike v0.30, the
        # parent may have missed frames and that alone is *not* discontinuity.
        measured_vx = (candidate.x - last_x) / elapsed
        measured_vy = (candidate.y - last_y) / elapsed
        measured_speed = hypot(measured_vx, measured_vy)
        raw_measured_speed = measured_speed
        if measured_speed > self.max_speed * 1.35 and measured_speed > 1e-6:
            factor = (self.max_speed * 1.35) / measured_speed
            measured_vx *= factor
            measured_vy *= factor

        had_gap = hypothesis.missed_frames > 0
        # The recovery anchor remains tied to the last trusted body, not to a
        # transient effect candidate accepted as a bridge during the blackout.
        recovery_anchor = hypothesis.recovery_anchor
        rebound_after_gap = bool(
            recovery_anchor is not None
            and recovery_anchor[4] <= -self.rebound_min_upward_speed
            and candidate.y >= recovery_anchor[2] + self.rebound_min_drop
        )
        velocity_residual = hypot(measured_vx - expected_vx, measured_vy - expected_vy)
        turn = self._angle_change(expected_vx, expected_vy, measured_vx, measured_vy)
        vertical_flip = (
            abs(expected_vy) >= 170.0 * self.x_scale
            and abs(measured_vy) >= 170.0 * self.x_scale
            and expected_vy * measured_vy < 0.0
        )
        # A post-gap reversal may be a genuine ricochet, but it cannot teleport
        # hundreds of pixels at a speed beyond the calibrated visual envelope.
        # The old tracker clipped that velocity *after* association, allowing a
        # particle/effect to seed a high-score "vertical flip" branch. Reject the
        # observation before it becomes a segment; the miss branch remains alive
        # to accept the next coherent body.
        if (
            had_gap
            and vertical_flip
            and raw_measured_speed > self.max_speed * self.max_post_gap_rebound_speed_ratio
        ):
            raise ValueError("post-gap vertical flip exceeds physical envelope")
        # A true hit has a coherent velocity break *and* an appreciable
        # positional residual. A single missed detector frame has neither when
        # the acceleration-aware prediction is correct.
        strong_velocity_break = velocity_residual > max(520.0 * self.x_scale, 0.55 * self.max_accel * elapsed)
        direction_break = turn > 1.18 and expected_speed >= 240.0 * self.x_scale
        positional_break = distance > max(0.62 * normal_gate, 22.0 * self.x_scale)
        discontinuity = bool(
            rebound_after_gap
            or (vertical_flip and distance > 0.35 * normal_gate)
            or (positional_break and (strong_velocity_break or direction_break))
        )

        # A newly-created deflection has only one observation. Its next sample
        # establishes the outgoing velocity; it must not be recursively split
        # into another "collision" just because a one-point velocity estimate
        # is still zero/noisy.
        if hypothesis.segment_samples <= 1 and not had_gap:
            normal_gate = max(normal_gate, recovery_gate)
            discontinuity = False

        # A post-gap bridge probe exists solely to verify one candidate. If the
        # next observation does not continue that candidate, let the probe die
        # instead of allowing a score flash to spawn a chain of fake segments.
        if hypothesis.bridge_probe_pending and discontinuity and not rebound_after_gap:
            raise ValueError("unconfirmed bridge cannot spawn a deflection")

        clone = hypothesis.clone()
        q = self._quality(candidate)
        gate = recovery_gate if discontinuity else normal_gate
        residual = min(2.0, distance / max(gate, 1e-6))
        gain = 1.34 + q - 1.48 * residual * residual
        clone.last_distance = distance
        clone.last_gate = gate
        clone.last_predicted_x = predicted_x
        clone.last_predicted_y = predicted_y

        if discontinuity:
            clone.segment_id += 1
            clone.samples = [(now, candidate.x, candidate.y)]
            clone.segment_samples = 1
            clone.last_transition = "deflection"
            if rebound_after_gap:
                clone.transition_reason = "post_gap_rebound"
                clone.unverified_deflection = False
                # A body that returns below the last trusted ascending point is
                # direct collision evidence. It still needs one coherent follow-
                # up frame, but must beat a short score-effect continuation.
                gain += self.rebound_priority_bonus
                clone.rebound_recovery_active = True
                clone.rebound_recovery_samples = 1
            elif vertical_flip:
                clone.transition_reason = "vertical_flip"
                clone.unverified_deflection = had_gap
                clone.rebound_recovery_active = False
                clone.rebound_recovery_samples = 0
            elif direction_break:
                clone.transition_reason = "turn_break"
                clone.unverified_deflection = had_gap
                clone.rebound_recovery_active = False
                clone.rebound_recovery_samples = 0
            else:
                clone.transition_reason = "velocity_residual"
                clone.unverified_deflection = had_gap
                clone.rebound_recovery_active = False
                clone.rebound_recovery_samples = 0
            clone.bridge_probe_pending = False
            clone.bridge_probe_samples = 0
            clone.recovery_anchor = None
            gain -= 0.34
        else:
            clone.samples.append((now, candidate.x, candidate.y))
            clone.samples = clone.samples[-8:]
            clone.segment_samples += 1
            clone.last_transition = "bridged_gap" if had_gap else "normal"
            clone.transition_reason = "short_occlusion" if had_gap else "normal"
            # A post-gap observation needs one extra confirmation only if its
            # identity was actually ambiguous (two candidates) or the gap was
            # unusually long. In the common case of one normal candidate after
            # one missed cycle, control continues immediately.
            require_bridge_probe = had_gap and (
                potentially_ambiguous_after_gap or elapsed > self.bridge_probe_gap_seconds
            )
            if require_bridge_probe:
                clone.bridge_probe_pending = True
                clone.bridge_probe_samples = 1
            elif clone.bridge_probe_pending:
                clone.bridge_probe_samples += 1
                if clone.bridge_probe_samples >= 2:
                    clone.bridge_probe_pending = False
            else:
                clone.bridge_probe_samples = 0
            if had_gap:
                gain -= 0.08
            if clone.rebound_recovery_active:
                clone.rebound_recovery_samples += 1
                # Keep the diagnostic flag through the first two confirmation
                # frames. After that it is an ordinary stable flight again.
                clone.transition_reason = "post_gap_rebound"
                if clone.rebound_recovery_samples >= 4:
                    clone.rebound_recovery_active = False
                    clone.rebound_recovery_samples = 0
            if clone.unverified_deflection:
                # One observation seeded the turn. A second coherent sample
                # explains identity, but a third is required before control can
                # consume the branch. After that it becomes an ordinary arc.
                if clone.segment_samples >= 3:
                    clone.unverified_deflection = False
                    if not clone.rebound_recovery_active:
                        clone.transition_reason = "normal"
            # A normal post-gap bridge retains its anchor until it is itself
            # confirmed, so an authentic rebound can still pre-empt it.
            if (
                clone.recovery_anchor is not None
                and not clone.bridge_probe_pending
                and not had_gap
                and not clone.rebound_recovery_active
            ):
                clone.recovery_anchor = None

        clone.score += gain
        clone.missed_frames = 0
        clone.last_observed = True
        clone.last_candidate = candidate
        return clone, distance, gate, discontinuity

    def _miss(self, hypothesis: Hypothesis, now: float) -> Optional[Hypothesis]:
        elapsed = now - hypothesis.last[0]
        if elapsed > self._survival_limit(hypothesis):
            return None
        clone = hypothesis.clone()
        if clone.recovery_anchor is None and clone.segment_samples >= 3:
            last_t, last_x, last_y = hypothesis.last
            vx, vy, _ay = self._kinematics(hypothesis)
            clone.recovery_anchor = (last_t, last_x, last_y, vx, vy)
        clone.missed_frames += 1
        clone.last_observed = False
        # A missing frame weakens but does not rewrite the trajectory. This is
        # the distinction v0.30 was missing.
        clone.score -= 0.42 + 0.55 * min(1.0, elapsed / self.normal_gap_seconds)
        return clone

    @staticmethod
    def _dedupe_key(hypothesis: Hypothesis) -> tuple[int, int]:
        # Distinct parent histories ending on the same blob are alternative
        # explanations of one observation, not independent objects. Keeping
        # both made one physical boot look permanently "ambiguous" after a
        # sequence of bounces. Retain only the strongest path for each blob.
        _t, x, y = hypothesis.last
        return (round(x / 10.0), round(y / 10.0))

    def _prune(self, proposed: Iterable[Hypothesis]) -> list[Hypothesis]:
        best_by_key: dict[tuple[int, int], Hypothesis] = {}
        for hypothesis in proposed:
            key = self._dedupe_key(hypothesis)
            incumbent = best_by_key.get(key)
            if incumbent is None or hypothesis.score > incumbent.score:
                best_by_key[key] = hypothesis
        return sorted(best_by_key.values(), key=lambda h: h.score, reverse=True)[: self.max_hypotheses]

    def _result_lost(
        self,
        *,
        candidate_count: int,
        gated_count: int,
        best_gate: float,
        selected_distance: Optional[float],
    ) -> TrackerResult:
        result = TrackerResult(
            candidate=None,
            history=(),
            vx=0.0,
            vy=0.0,
            ay=0.0,
            confidence=0.0,
            mode="lost",
            selected_score=0.0,
            runner_up_score=None,
            segment_changed=False,
            active=False,
            roof_occlusion=False,
            association_gate=best_gate,
            selected_distance=selected_distance,
            candidate_count=candidate_count,
            gated_count=gated_count,
            segment_id=-1,
            segment_samples=0,
            missed_frames=0,
            occlusion_age=0.0,
            predicted_x=None,
            predicted_y=None,
            predicted_vx=0.0,
            predicted_vy=0.0,
            transition_reason="lost",
            bridge_probe_pending=False,
        )
        self._last_result = result
        return result

    def update(
        self,
        candidates: list[Candidate],
        now: float,
        *,
        acquisition_candidates: Optional[list[Candidate]] = None,
    ) -> TrackerResult:
        """Advance the tracker by one captured frame."""
        proposed: list[Hypothesis] = []
        gated_count = 0
        best_gate = 0.0
        min_distance: Optional[float] = None

        if not self.hypotheses:
            seeds = acquisition_candidates if acquisition_candidates is not None else candidates
            for candidate in seeds:
                proposed.append(Hypothesis(
                    samples=[(now, candidate.x, candidate.y)],
                    score=self._quality(candidate),
                    segment_id=0,
                    segment_samples=1,
                    missed_frames=0,
                    last_transition="acquire",
                    transition_reason="acquire",
                    last_observed=True,
                    last_candidate=candidate,
                ))
        else:
            # The exact count is intentionally conservative. It tells a branch
            # that returned after a gap whether it must wait for one coherent
            # continuation, without encoding any level/impact special case.
            potentially_ambiguous_after_gap = len(candidates) > 1
            for hypothesis in self.hypotheses:
                missed = self._miss(hypothesis, now)
                if missed is not None:
                    proposed.append(missed)
                for candidate in candidates:
                    try:
                        extended, distance, gate, _changed = self._extend(
                            hypothesis,
                            candidate,
                            now,
                            potentially_ambiguous_after_gap=potentially_ambiguous_after_gap,
                        )
                    except ValueError:
                        continue
                    gated_count += 1
                    best_gate = max(best_gate, gate)
                    if min_distance is None or distance < min_distance:
                        min_distance = distance
                    proposed.append(extended)

        self.hypotheses = self._prune(proposed)
        if not self.hypotheses:
            return self._result_lost(
                candidate_count=len(candidates),
                gated_count=gated_count,
                best_gate=best_gate,
                selected_distance=min_distance,
            )

        best = self.hypotheses[0]
        runner_up = self.hypotheses[1] if len(self.hypotheses) > 1 else None
        confidence = best.score - (runner_up.score if runner_up is not None else best.score - 2.5)
        vx, vy, ay = self._kinematics(best)
        px, py, pvx, pvy, _pay, _dt = self._predict(best, now)
        last_t, _last_x, last_y = best.last
        occlusion_age = max(0.0, now - last_t) if not best.last_observed else 0.0
        roof_occlusion = (
            not best.last_observed
            and last_y >= self.catch_y - self.roof_margin
            and occlusion_age <= self.roof_gap_seconds
        )

        # Initial launch still needs 3 observations. A true deflection needs 2.
        # A short normal occlusion does not reset either requirement.
        required = 3 if best.segment_id == 0 or best.unverified_deflection else 2
        stable_segment = best.segment_samples >= required
        # A competing observed branch matters only if it is genuinely close in
        # accumulated evidence. Miss-only alternatives cannot suppress control.
        ambiguous = runner_up is not None and confidence < 0.72 and runner_up.last_observed
        # A two-frame post-impact rebound is stronger evidence than a competing
        # effect branch. Waiting for a large score margin here was the source of
        # the avoidable L4 reaction delay.
        if best.rebound_recovery_active and best.segment_samples >= 2:
            ambiguous = False
        emit = bool(
            best.last_observed
            and stable_segment
            and not best.bridge_probe_pending
            and not ambiguous
        )

        segment_changed = False
        if emit and self._last_emitted_segment != best.segment_id:
            segment_changed = self._last_emitted_segment is not None
            self._last_emitted_segment = best.segment_id

        if emit:
            candidate = best.last_candidate
            if best.rebound_recovery_active or best.last_transition == "deflection":
                mode = "recovered"
            elif best.last_transition == "bridged_gap":
                mode = "tracking"
            else:
                mode = "tracking"
        elif roof_occlusion:
            candidate = None
            mode = "roof_occlusion"
        elif best.last_observed:
            candidate = None
            if best.bridge_probe_pending:
                mode = "bridge_probe"
            else:
                mode = "acquiring" if best.segment_id == 0 else "ambiguous_recovery"
        else:
            candidate = None
            mode = "occluded"

        result = TrackerResult(
            candidate=candidate,
            history=tuple(best.samples),
            vx=vx,
            vy=vy,
            ay=ay,
            confidence=confidence,
            mode=mode,
            selected_score=best.score,
            runner_up_score=None if runner_up is None else runner_up.score,
            segment_changed=segment_changed,
            active=True,
            roof_occlusion=roof_occlusion,
            association_gate=best.last_gate if best.last_gate > 0.0 else best_gate,
            selected_distance=best.last_distance if best.last_distance is not None else min_distance,
            candidate_count=len(candidates),
            gated_count=gated_count,
            segment_id=best.segment_id,
            segment_samples=best.segment_samples,
            missed_frames=best.missed_frames,
            occlusion_age=occlusion_age,
            predicted_x=px,
            predicted_y=py,
            predicted_vx=pvx,
            predicted_vy=pvy,
            transition_reason=best.transition_reason,
            bridge_probe_pending=best.bridge_probe_pending,
        )
        self._last_result = result
        return result
