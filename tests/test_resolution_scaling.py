"""Resolution-scaling regressions for the public release.

The live recordings used for calibration are 2560x1440. These tests verify
that geometry, cart dynamics, controller decisions and the preflight board map
remain scale-normalised on common 16:9 resolutions.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from boot_bot import BootBot, ScreenGeometry, configure_runtime_profile
from control import RIGHT
from regression_preflight import build_bot, observed_launch_result


VERIFIED_RESOLUTIONS = (
    (1280, 720),
    (1366, 768),
    (1600, 900),
    (1920, 1080),
    (2560, 1440),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_geometry_and_cart_detection() -> None:
    configure_runtime_profile(30)
    for width, height in VERIFIED_RESOLUTIONS:
        bot = BootBot(ScreenGeometry(width, height), dry_run=True, trace_enabled=False)
        try:
            require(bot.field_left < bot.cart_min_x < bot.cart_max_x < bot.field_right, f"bad x geometry at {width}x{height}")
            require(bot.boot_top < bot.cart_top < bot.catch_y < bot.cart_bottom, f"bad y geometry at {width}x{height}")

            # Synthetic red roof in the exact compact ROI used by live capture.
            frame = np.zeros((bot.cart_bottom - bot.boot_top, bot.capture_width, 3), dtype=np.uint8)
            expected = 0.5 * (bot.cart_min_x + bot.cart_max_x)
            local_x = int(round(expected - bot.field_left))
            roof_y0 = bot.cart_top - bot.boot_top + max(1, int(round(4 * bot.x_scale)))
            roof_y1 = min(frame.shape[0], roof_y0 + max(4, int(round(14 * bot.x_scale))))
            half = max(20, int(round(55 * bot.x_scale)))
            cv2.rectangle(frame, (local_x - half, roof_y0), (local_x + half, roof_y1), (0, 0, 255), -1)
            detected = bot.detect_cart_x(frame)
            require(detected is not None, f"cart not detected at {width}x{height}")
            require(abs(detected - expected) <= max(2.0, 2.5 * bot.x_scale), f"cart scale error at {width}x{height}: {detected} vs {expected}")
        finally:
            bot.stop()


def test_normalised_cart_physics() -> None:
    configure_runtime_profile(30)
    reference: tuple[float, float] | None = None
    for width, height in VERIFIED_RESOLUTIONS + ((3840, 2160),):
        bot = BootBot(ScreenGeometry(width, height), dry_run=True, trace_enabled=False)
        try:
            x = bot.cart_min_x + 0.25 * (bot.cart_max_x - bot.cart_min_x)
            v = 0.0
            elapsed = 0.0
            while elapsed < 0.42 - 1e-12:
                dt = min(0.001, 0.42 - elapsed)
                x, v = bot.predictive_controller._advance(x, v, RIGHT, dt)
                elapsed += dt
            normalised = (x / width, v / width)
            if reference is None:
                reference = normalised
            else:
                require(math.isclose(normalised[0], reference[0], abs_tol=6e-4), f"position scaling drift at {width}x{height}")
                require(math.isclose(normalised[1], reference[1], abs_tol=2e-4), f"velocity scaling drift at {width}x{height}")
        finally:
            bot.stop()


def test_controller_decision_is_scale_invariant() -> None:
    configure_runtime_profile(30)
    reference_move = None
    for width, height in VERIFIED_RESOLUTIONS + ((3840, 2160),):
        bot = BootBot(ScreenGeometry(width, height), dry_run=True, trace_enabled=False)
        try:
            span = bot.cart_max_x - bot.cart_min_x
            choice = bot.predictive_controller.choose(
                cart_x=bot.cart_min_x + 0.28 * span,
                cart_v=0.18 * bot.cart_max_speed,
                low=bot.cart_min_x + 0.70 * span,
                high=bot.cart_min_x + 0.82 * span,
                seconds=0.48,
                current_move=None,
            )
            if reference_move is None:
                reference_move = choice.move
            require(choice.move == reference_move == RIGHT, f"controller scaling changed at {width}x{height}: {choice.move}")
        finally:
            bot.stop()


def test_preflight_geometry_on_common_modes() -> None:
    # This is the most resolution-sensitive visual path. The fixture is resized
    # exactly as a fullscreen capture would be and must still produce the same
    # early right-edge route.
    for width, height in VERIFIED_RESOLUTIONS:
        bot = build_bot(width, height)
        try:
            result = observed_launch_result(bot)
            require(bot._create_launch_geometry_plan(result, 31.081), f"preflight route rejected at {width}x{height}")
            target_fraction = (bot.launch_plan_target - bot.cart_min_x) / max(1.0, bot.cart_max_x - bot.cart_min_x)
            require(target_fraction >= 0.90, f"route no longer reaches the right catch zone at {width}x{height}: {target_fraction:.3f}")
            require(bot.launch_plan_collisions >= 1, f"no collision route at {width}x{height}")
        finally:
            bot.stop()


def test_support_classification() -> None:
    for width, height in VERIFIED_RESOLUTIONS:
        status, _ = ScreenGeometry(width, height).compatibility()
        require(status == "verified", f"{width}x{height} classified as {status}")
    require(ScreenGeometry(3840, 2160).compatibility()[0] == "experimental", "4K classification changed")
    require(ScreenGeometry(3440, 1440).compatibility()[0] == "unsupported", "ultrawide must not be silently accepted")
    require(ScreenGeometry(1024, 576).compatibility()[0] == "unsupported", "sub-720p must not be silently accepted")


def main() -> int:
    test_geometry_and_cart_detection()
    test_normalised_cart_physics()
    test_controller_decision_is_scale_invariant()
    test_preflight_geometry_on_common_modes()
    test_support_classification()
    print("PASS: resolution scaling is verified on 720p, 768p, 900p, 1080p and 1440p 16:9 modes; 4K remains experimental.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
