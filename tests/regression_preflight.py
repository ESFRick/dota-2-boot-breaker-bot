"""Regression for the 2026-07-12 L2 immediate-return miss.

The first boot leaves the cart upward/right, clips a low right block, and is
back at roof height roughly 0.43 s after the first trustworthy three-sample
launch track. v0.76 waited for a fresh post-impact control segment and did not
send D until only about 0.18 s remained. The cart therefore crossed the roof
corridor after the boot.

v0.80 builds the static board map before the throw and may use its shadow route
only when the initial launch route is perturbation-stable, has an imminent first
collision, and returns within a short horizon. The shadow plan has a strict
control-authority deadline and is replaced as soon as a real continuous segment
exists. Initial HSV/contour work is also cropped to the same cart-centred launch
corridor already enforced by the identity gate.

This test uses the real L2 board crop and the exact first three acquisition
samples; no runtime level number or level-specific branch is involved.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from boot_bot import (
    BootBot,
    Detection,
    ScreenGeometry,
    LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS,
)
from tracking import Candidate
from control import RIGHT

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "l2_preflight_v080.jpg"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def build_bot(width: int = 1920, height: int = 1080) -> BootBot:
    bot = BootBot(ScreenGeometry(width, height), dry_run=True)
    frame = cv2.imread(str(FIXTURE))
    require(frame is not None, f"missing fixture: {FIXTURE}")
    if (width, height) != (1920, 1080):
        # The supplied recording is a 1920x1080 downscale of the live
        # 2560x1440 game. Linear restoration is enough to verify that the
        # geometry path is scale-normalised rather than tied to fixture pixels.
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    snapshot = bot.board_raycast.build_snapshot(
        frame,
        boot_x=None,
        boot_y=None,
        now=30.0,
    )
    require(snapshot is not None and snapshot.geometry_quality > 0.0, "preflight map failed")
    bot.board_raycast.apply_snapshot(snapshot)
    bot.preflight_map_installed = True
    return bot


def observed_launch_result(bot: BootBot):
    scale = bot.g.width / 2560.0
    # Exact first three detector centres from boot_trace_L02_20260712_001249.
    points = (
        (31.019, 1537.5 * scale, 977.0 * scale),
        (31.050, 1545.0 * scale, 961.5 * scale),
        (31.081, 1553.5 * scale, 948.0 * scale),
    )
    result = None
    for t, x, y in points:
        detection = Detection(x, y, 28 * bot.x_scale, 28 * bot.x_scale, 600.0)
        candidate = Candidate(x, y, 2600.0, payload=detection)
        result = bot.tracker.update(
            [candidate],
            t,
            acquisition_candidates=[candidate],
        )
    require(result is not None and result.candidate is not None, "launch track was not emitted")
    require(len(result.history) >= 3, f"insufficient launch history: {result.history}")
    return result


def urgent_l2_route_acts_early() -> None:
    bot = build_bot()
    result = observed_launch_result(bot)
    now = 31.081
    created = bot._create_launch_geometry_plan(result, now)
    require(created, "stable urgent preflight route was rejected")
    require(bot.launch_plan_target == float(bot.cart_max_x), f"wrong route target: {bot.launch_plan_target}")
    require(bot.launch_plan_confidence >= 0.65, f"weak route accepted: {bot.launch_plan_confidence}")
    require(bot.launch_plan_collisions >= 1, "route contains no collision")

    start_x = 1465.0 * 0.75
    bot.cart_model_x = start_x
    bot.cart_model_v = 0.0
    bot.cart_model_time = now
    bot.cart_track.append((now, start_x))
    require(bot._service_launch_plan(start_x, now), "launch plan did not execute")
    require(bot.current_move == RIGHT, f"urgent plan did not send D: {bot.current_move}")
    require(bot.last_prediction_source == "launch_geometry", bot.last_prediction_source)

    # Actual roof crossing in the aligned recording is around video 31.515 s.
    # Counterfactually evolve the calibrated cart from the early v0.80 command.
    contact_time = 31.515
    x, v = start_x, 0.0
    elapsed = 0.0
    duration = contact_time - now
    while elapsed < duration - 1e-9:
        dt = min(0.001, duration - elapsed)
        x, v = bot.predictive_controller._advance(x, v, RIGHT, dt)
        elapsed += dt
    require(x >= bot.cart_max_x - 1.0, f"early command still misses edge: x={x:.3f}")

    # v0.76 first sent D around video 31.331 s. Under the same plant that is
    # materially too late, matching the recorded miss.
    old_start = 31.331
    old_x, old_v = start_x, 0.0
    elapsed = 0.0
    duration = contact_time - old_start
    while elapsed < duration - 1e-9:
        dt = min(0.001, duration - elapsed)
        old_x, old_v = bot.predictive_controller._advance(old_x, old_v, RIGHT, dt)
        elapsed += dt
    require(old_x < bot.cart_max_x - 20.0, f"regression no longer distinguishes late control: {old_x:.3f}")


def native_2560_route_is_not_fixture_scaled() -> None:
    bot = build_bot(2560, 1440)
    result = observed_launch_result(bot)
    require(bot._create_launch_geometry_plan(result, 31.081), "2560x1440 launch route was rejected")
    require(bot.launch_plan_target == float(bot.cart_max_x), f"2560 target is not right edge: {bot.launch_plan_target}")
    require(bot.launch_plan_collisions >= 1, "2560 route has no collision")


def shadow_authority_is_bounded() -> None:
    bot = build_bot()
    result = observed_launch_result(bot)
    now = 31.081
    require(bot._create_launch_geometry_plan(result, now), "authority test plan missing")
    cart_x = 1465.0 * 0.75
    require(bot._service_launch_plan(cart_x, now), "authority test did not start")
    require(bot.current_move == RIGHT, "authority test did not press D")
    expiry = now + LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS + 0.001
    require(expiry < bot.launch_plan_until, "fixture route is too short to exercise authority cap")
    require(bot._service_launch_plan(cart_x, expiry), "expired shadow plan was not handled")
    require(bot.current_move is None, "unvalidated launch route kept driving after authority cap")
    require(bot.last_decision == "launch_authority_expired_release", bot.last_decision)


def bootstrap_crop_matches_identity_gate() -> None:
    bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
    bot.bootstrap_active = True
    board = np.zeros((bot.cart_bottom - bot.boot_top, bot.capture_width, 3), dtype=np.uint8)
    cart_x = 1465.0
    rect = bot._bootstrap_search_rect(board, cart_x)
    require(rect is not None, "bootstrap crop was not created")
    x0, y0, width, height = rect
    x1, y1 = x0 + width, y0 + height
    pad = 1.0
    # Every centre accepted by the existing acquisition identity gate remains
    # inside the detector crop; therefore the optimisation changes latency only.
    full_x, _full_y, full_w, _full_h = bot._full_search_rect(board)
    accepted_left = max(full_x, cart_x - bot.bootstrap_max_x_from_cart - bot.field_left)
    accepted_right = min(full_x + full_w, cart_x + bot.bootstrap_max_x_from_cart - bot.field_left)
    accepted_top = bot.bootstrap_min_y - bot.boot_top
    require(x0 <= accepted_left + pad and x1 >= accepted_right - pad, "bootstrap crop clips accepted x corridor")
    require(y0 <= accepted_top + pad and y1 >= _full_y + _full_h, "bootstrap crop clips accepted y corridor")
    full_area = board.shape[0] * min(bot.field_right - bot.field_left, board.shape[1])
    require(width * height < 0.30 * full_area, "bootstrap crop does not materially reduce first-detection work")
    bot.bootstrap_active = False
    require(bot._bootstrap_search_rect(board, cart_x) is None, "bootstrap crop survived launch acquisition")


def guard_scope() -> None:
    # No clean preflight map: shadow geometry must never get authority.
    no_map = BootBot(ScreenGeometry(1920, 1080), dry_run=True)
    result = observed_launch_result(no_map)
    require(not no_map._create_launch_geometry_plan(result, 31.081), "launch route ran without preflight map")

    # A descending segment is not an initial-launch emergency and must remain
    # under the normal direct/validated controller.
    descending = build_bot()
    result = None
    for t, x, y in (
        (40.000, 1000.0, 650.0),
        (40.030, 1010.0, 670.0),
        (40.060, 1020.0, 692.0),
    ):
        detection = Detection(x, y, 28, 28, 600.0)
        candidate = Candidate(x, y, 2600.0, payload=detection)
        result = descending.tracker.update([candidate], t, acquisition_candidates=[candidate])
    require(result is not None, "descending tracker setup failed")
    require(not descending._create_launch_geometry_plan(result, 40.060), "descending segment used launch assist")


def main() -> int:
    urgent_l2_route_acts_early()
    native_2560_route_is_not_fixture_scaled()
    shadow_authority_is_bounded()
    bootstrap_crop_matches_identity_gate()
    guard_scope()
    print(
        "PASS: v0.80 prebuilds a clean unknown-level board map, turns the exact "
        "L2 first-launch route into an early D command at both supported "
        "resolutions, bounds unvalidated authority, and accelerates bootstrap "
        "without narrowing the identity gate."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
