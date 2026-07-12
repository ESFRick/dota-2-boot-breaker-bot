"""Regression tests for rejecting impossible post-gap rebound seeds."""
from __future__ import annotations

import unittest

from tracking import Candidate, MultiHypothesisTracker


class TrackerIntegrityTests(unittest.TestCase):
    def test_post_gap_teleporting_vertical_flip_is_not_emitted(self) -> None:
        tracker = MultiHypothesisTracker(x_scale=2560.0 / 1920.0, catch_y=1173.0)

        # A normal descending run, matching the geometry of the latest L4 loss.
        for now, x, y in [
            (0.000, 1380.0, 760.0),
            (0.032, 1395.0, 795.0),
            (0.064, 1406.5, 828.0),
        ]:
            result = tracker.update([Candidate(x, y, 2700.0)], now)
        self.assertIsNotNone(result.candidate)

        # After two capture intervals a low-confidence blob jumps upward by
        # ~247 px, implying ~3.6k px/s. v0.71 created a vertical-flip segment
        # from this and let it influence control.
        tracker.update([], 0.110)
        result = tracker.update(
            [Candidate(1536.0, 581.0, 1030.0)],
            0.142,
        )
        self.assertIsNone(result.candidate)
        self.assertIn(result.mode, {"occluded", "ambiguous_recovery", "bridge_probe"})
        self.assertNotEqual(result.transition_reason, "vertical_flip")

    def test_coherent_post_gap_rebound_remains_possible(self) -> None:
        tracker = MultiHypothesisTracker(x_scale=2560.0 / 1920.0, catch_y=1173.0)
        for now, x, y in [
            (0.000, 1300.0, 760.0),
            (0.032, 1315.0, 805.0),
            (0.064, 1330.0, 850.0),
        ]:
            tracker.update([Candidate(x, y, 2600.0)], now)

        # A modest, physically plausible upward return after a collision stays
        # eligible. It requires its usual confirmation frame before emission.
        first = tracker.update([Candidate(1352.0, 815.0, 2500.0)], 0.110)
        second = tracker.update([Candidate(1368.0, 780.0, 2500.0)], 0.142)
        self.assertTrue(second.active)
        self.assertIn(second.mode, {"tracking", "recovered", "ambiguous_recovery", "bridge_probe"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
