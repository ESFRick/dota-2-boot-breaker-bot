"""Regression tests for the 30-FPS terminal fit dropout from 2026-07-12."""
from __future__ import annotations

import unittest

from boot_bot import BootBot, Detection, LEFT_KEY, ScreenGeometry


class TerminalFitDropoutTests(unittest.TestCase):
    def make_bot(self) -> BootBot:
        bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
        self.addCleanup(bot.stop)
        return bot

    @staticmethod
    def seed_descending_track(bot: BootBot, now: float) -> Detection:
        # The exact terminal neighbourhood from the slow L1 trace.  The visible
        # UI updates are about 30 ms apart and the final fitted root can vanish
        # for one sample even though the boot continues descending.
        bot.track = [
            (now - 0.062, 1008.0, 1140.0),
            (now - 0.031, 1001.5, 1145.5),
            (now, 1001.0, 1153.5),
        ]
        return Detection(x=1001.0, y=1153.5, w=28, h=34, area=600.0)

    def test_exact_slow_ui_dropout_keeps_needed_left_command(self) -> None:
        bot = self.make_bot()
        now = 100.0
        boot = self.seed_descending_track(bot, now)
        bot.current_move = LEFT_KEY
        bot.last_move_change_time = now - 0.2

        handled = bot._service_terminal_fit_dropout(
            boot=boot,
            cart_x=1069.0,
            now=now,
            previous_remaining=0.057,
            previous_low=979.0,
            previous_high=1032.478,
            previous_target=1001.0,
            previous_prediction_source="legacy_direct",
        )

        self.assertTrue(handled)
        self.assertEqual(bot.current_move, LEFT_KEY)
        self.assertEqual(bot.last_decision, "terminal_fit_dropout_hold")
        self.assertAlmostEqual(bot.last_time_to_catch or 0.0, 0.057, places=6)
        self.assertEqual((bot.last_window_low, bot.last_window_high), (979.0, 1032.478))

    def test_upward_rebound_never_inherits_terminal_command(self) -> None:
        bot = self.make_bot()
        now = 200.0
        bot.track = [
            (now - 0.062, 1000.0, 1154.0),
            (now - 0.031, 1002.0, 1135.0),
            (now, 1004.0, 1110.0),
        ]
        bot.current_move = LEFT_KEY
        boot = Detection(x=1004.0, y=1110.0, w=28, h=34, area=600.0)

        handled = bot._service_terminal_fit_dropout(
            boot=boot,
            cart_x=1030.0,
            now=now,
            previous_remaining=0.050,
            previous_low=979.0,
            previous_high=1032.0,
            previous_target=1004.0,
            previous_prediction_source="legacy_direct",
        )

        self.assertFalse(handled)

    def test_old_or_missing_countdown_does_not_latch(self) -> None:
        bot = self.make_bot()
        now = 300.0
        boot = self.seed_descending_track(bot, now)
        bot.current_move = LEFT_KEY

        for remaining in (None, 0.0, 0.250):
            with self.subTest(remaining=remaining):
                handled = bot._service_terminal_fit_dropout(
                    boot=boot,
                    cart_x=1069.0,
                    now=now,
                    previous_remaining=remaining,
                    previous_low=979.0,
                    previous_high=1032.478,
                    previous_target=1001.0,
                    previous_prediction_source="legacy_direct",
                )
                self.assertFalse(handled)


    def test_update_path_bridges_visible_invalid_fit(self) -> None:
        import numpy as np

        bot = self.make_bot()
        now = 400.0
        boot = self.seed_descending_track(bot, now)
        bot.armed = True
        bot.vision_enabled_at = 0.0
        bot.current_move = LEFT_KEY
        bot.last_move_change_time = now - 0.2
        bot.last_time_to_catch = 0.057
        bot.last_ttc_reference_time = now
        bot.last_window_low = 979.0
        bot.last_window_high = 1032.478
        bot.last_target_x = 1001.0
        bot.last_prediction_source = "legacy_direct"

        bot._service_board_map_worker = lambda: None
        bot._update_transition_detector = lambda frame, timestamp: False
        bot.detect_cart_x = lambda frame: 1069.0
        bot.update_cart_track = lambda cart_x, timestamp: None
        bot.detect_boot = lambda frame, timestamp, cart_x: boot
        bot.tracker_result = None
        bot._ingest_control_observation = lambda detection, result, timestamp: None
        bot._maintain_board_map = lambda frame, detection, timestamp: None
        bot._observe_post_bounce_motion = lambda **kwargs: False
        bot.has_confirmed_motion = lambda: True
        bot._clear_launch_plan = lambda: None

        def invalid_fit(_boot: Detection, _now: float):
            # Match the live failure: the new fit clears its own output before
            # returning no usable roof root.
            bot.last_time_to_catch = None
            bot.last_window_low = None
            bot.last_window_high = None
            bot.last_target_x = None
            return None

        bot.choose_catch_window = invalid_fit
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        _, _, target = bot.update(frame, now)

        self.assertEqual(bot.current_move, LEFT_KEY)
        self.assertEqual(bot.last_decision, "terminal_fit_dropout_hold")
        self.assertAlmostEqual(target or 0.0, 1001.0, places=3)

    def test_holding_left_is_safer_than_neutral_on_recorded_endpoint(self) -> None:
        bot = self.make_bot()
        controller = bot.predictive_controller
        # The live trace released at x=1069 with v=-297 px/s.  The video shows
        # roughly one more 30-FPS game update before the boot reached the roof.
        # Neutral stops outside the last valid corridor, while continuing A
        # crosses into it.  This test is not a guarantee of the game physics;
        # it protects the direction of the fix against future refactors.
        release_x, _ = controller._simulate(
            x=1069.0,
            v=-297.27,
            current_move=LEFT_KEY,
            candidate_move=None,
            total_seconds=0.090,
        )
        hold_x, _ = controller._simulate(
            x=1069.0,
            v=-297.27,
            current_move=LEFT_KEY,
            candidate_move=LEFT_KEY,
            total_seconds=0.090,
        )
        self.assertGreater(release_x, 1032.478)
        self.assertGreaterEqual(hold_x, 979.0)
        self.assertLessEqual(hold_x, 1032.478)


if __name__ == "__main__":
    unittest.main(verbosity=2)
