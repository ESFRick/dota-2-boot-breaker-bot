"""Launch-latency regressions for v0.80."""
from __future__ import annotations

import time as std_time
import unittest

import numpy as np

import boot_bot as module
from boot_bot import BootBot, ScreenGeometry, THROW_KEY


class LaunchTimingTests(unittest.TestCase):
    def test_second_space_has_vision_enabled_before_keydown(self) -> None:
        bot = BootBot(ScreenGeometry(1920, 1080), dry_run=True)
        bot.running = True
        bot.armed = True
        bot.launch_in_progress = True
        bot.launch_token = 7
        bot.vision_enabled_at = float("inf")
        calls: list[tuple[str, float, float]] = []

        def fake_press(key: str) -> None:
            calls.append((key, bot.vision_enabled_at, std_time.monotonic()))

        bot._press = fake_press  # type: ignore[method-assign]
        bot._launch_rescue_worker = lambda _token: None  # type: ignore[method-assign]
        original_sleep = module.time.sleep
        module.time.sleep = lambda _seconds: None
        try:
            bot._start_round_worker(7)
        finally:
            module.time.sleep = original_sleep

        self.assertEqual([entry[0] for entry in calls], [THROW_KEY, THROW_KEY])
        _key, enabled_at, pressed_at = calls[1]
        self.assertLessEqual(enabled_at, pressed_at)
        self.assertIsNotNone(bot.awaiting_boot_confirmation_until)
        bot.stop()

    def test_disabled_selector_loop_primes_motion_reference(self) -> None:
        bot = BootBot(ScreenGeometry(1920, 1080), dry_run=True)
        bot.armed = True
        bot.launch_in_progress = True
        bot.vision_enabled_at = float("inf")
        bot.preflight_map_requested = True
        frame = np.zeros(
            (bot.cart_bottom - bot.boot_top, bot.capture_width, 3),
            dtype=np.uint8,
        )
        frame[10:20, 10:20] = 127
        bot.update(frame, 10.0)
        self.assertIsNotNone(bot.motion_reference)
        self.assertEqual(
            bot.motion_reference.shape,
            (bot.boot_bottom - bot.boot_top, bot.capture_width, 3),
        )
        self.assertTrue(np.array_equal(bot.motion_reference[10:20, 10:20], frame[10:20, 10:20]))
        bot.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
