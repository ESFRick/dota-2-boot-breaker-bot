"""Regression tests for v0.72 controller/state handoff.

These tests deliberately target the real v0.71 failure class: tracker
association may retain a hypothesis across a visual gap, but that history must
not be used as one continuous ballistic fit for cart decisions.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from boot_bot import (
    BootBot,
    Detection,
    ScreenGeometry,
    CART_EFFECTIVE_COMMAND_HOLD_SECONDS,
    CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS,
    LEFT_KEY,
    RIGHT_KEY,
)


class ControlIntegrityTests(unittest.TestCase):
    def make_bot(self) -> BootBot:
        return BootBot(ScreenGeometry(2560, 1440), dry_run=True)

    def test_control_track_drops_pre_gap_points(self) -> None:
        bot = self.make_bot()
        try:
            # A clean descending segment already existed.
            bot.track.extend([
                (10.000, 1400.0, 780.0),
                (10.032, 1412.0, 820.0),
                (10.064, 1424.0, 865.0),
            ])
            bot.control_track_last_visible_time = 10.064

            # A material detector/association blackout follows. The next body
            # must become a fresh control segment, not get fitted with the
            # previous upward/descending samples.
            bot._mark_control_track_gap(
                10.064 + CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS + 0.010,
                "tracker_vertical_flip",
            )
            bot._ingest_control_observation(
                Detection(1530.0, 596.0, 20, 20, 400.0),
                None,
                10.150,
            )

            self.assertEqual(len(bot.track), 1)
            self.assertEqual(bot.track[-1], (10.150, 1530.0, 596.0))
            self.assertEqual(bot.control_track_reset_reason, "tracker_vertical_flip")
            self.assertFalse(bot.has_confirmed_motion())
            self.assertIsNone(bot.last_time_to_catch)
        finally:
            bot.stop()

    def test_controller_needs_three_contiguous_emitted_observations(self) -> None:
        bot = self.make_bot()
        try:
            bot._ingest_control_observation(Detection(1000.0, 600.0, 20, 20, 400.0), None, 20.000)
            bot._ingest_control_observation(Detection(1015.0, 640.0, 20, 20, 400.0), None, 20.033)
            self.assertFalse(bot.has_confirmed_motion())

            bot._ingest_control_observation(Detection(1030.0, 690.0, 20, 20, 400.0), None, 20.067)
            self.assertTrue(bot.has_confirmed_motion())
        finally:
            bot.stop()

    def test_same_tracker_segment_bridges_short_gap_without_new_warmup(self) -> None:
        bot = self.make_bot()
        try:
            segment = 7
            # Existing emitted trajectory has enough samples to steer.
            for now, x, y in [
                (50.000, 1400.0, 780.0),
                (50.032, 1408.0, 815.0),
                (50.064, 1416.0, 855.0),
            ]:
                result = SimpleNamespace(segment_changed=False, segment_id=segment, mode="tracking")
                bot._ingest_control_observation(Detection(x, y, 20, 20, 400.0), result, now)
            self.assertTrue(bot.has_confirmed_motion())

            bot._mark_control_track_gap(50.110, "tracker_short_occlusion")
            # The tracker later emits the same segment at a physically plausible
            # speed. This must retain the clean path, not impose a three-frame
            # cold re-acquisition.
            result = SimpleNamespace(segment_changed=False, segment_id=segment, mode="tracking")
            bot._ingest_control_observation(Detection(1450.0, 970.0, 20, 20, 400.0), result, 50.158)

            self.assertTrue(bot.control_track_bridged_gap)
            self.assertEqual(len(bot.track), 4)
            self.assertTrue(bot.has_confirmed_motion())
            self.assertEqual(bot.control_track_reset_reason, "tracker_same_segment_bridge")
        finally:
            bot.stop()

    def test_new_direction_cannot_be_cancelled_inside_transport_window(self) -> None:
        bot = self.make_bot()
        try:
            t0 = 30.0
            self.assertTrue(bot.set_move(RIGHT_KEY, t0))
            # A planner tick 31 ms later requests release. v0.71 accepted this
            # even though its calibrated input latency is 78 ms.
            accepted = bot.set_move(None, t0 + 0.031)
            self.assertFalse(accepted)
            self.assertEqual(bot.current_move, RIGHT_KEY)
            self.assertTrue(bot.input_hold_blocked)
            self.assertGreater(bot.input_hold_remaining_s, 0.0)

            # The original command is allowed to change only after its effective
            # hold horizon.
            self.assertTrue(
                bot.set_move(LEFT_KEY, t0 + CART_EFFECTIVE_COMMAND_HOLD_SECONDS + 0.002)
            )
            self.assertEqual(bot.current_move, LEFT_KEY)
        finally:
            bot.stop()

    def test_reentering_after_release_is_not_treated_as_a_reverse(self) -> None:
        bot = self.make_bot()
        try:
            t0 = 60.0
            bot.set_move(RIGHT_KEY, t0)
            bot.last_drive_key = RIGHT_KEY
            bot.last_drive_command_time = t0
            # A force release represents a lifecycle/occlusion path.
            bot.set_move(None, t0 + 0.120, force=True)
            self.assertIsNone(bot.current_move)

            # Re-entering D is a fresh command, not a forbidden A<->D reversal.
            bot._apply_stable_control_move(LEFT_KEY, t0 + 0.130, emergency=False)
            self.assertEqual(bot.current_move, LEFT_KEY)
        finally:
            bot.stop()

    def test_reversal_uses_only_real_command_commitment(self) -> None:
        """v0.73 removes the false extra 150 ms reversal ban.

        A fresh D may not be cancelled at 50 ms, but after the measured
        effective command hold a visual landing correction can send A.  The
        physical input layer itself inserts the short neutral gap.
        """
        bot = self.make_bot()
        try:
            t0 = 40.0
            bot.set_move(RIGHT_KEY, t0)
            bot.last_decision = "mpc_left"

            blocked = bot._apply_stable_control_move(LEFT_KEY, t0 + 0.050, emergency=False)
            self.assertFalse(blocked)
            self.assertEqual(bot.current_move, RIGHT_KEY)
            self.assertTrue(bot.input_hold_blocked)

            applied = bot._apply_stable_control_move(
                LEFT_KEY, t0 + CART_EFFECTIVE_COMMAND_HOLD_SECONDS + 0.002, emergency=False
            )
            self.assertTrue(applied)
            self.assertEqual(bot.current_move, LEFT_KEY)
            self.assertFalse(bot.input_hold_blocked)
        finally:
            bot.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
