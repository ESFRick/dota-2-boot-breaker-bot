"""Unit coverage for the bounded v0.88 mid-flight identity recovery."""
from __future__ import annotations

import unittest

import numpy as np

from boot_bot import (
    BootBot,
    Detection,
    MIDFLIGHT_REACQUIRE_WINDOW_SECONDS,
    ScreenGeometry,
)
from tracking import Candidate as TrackCandidate


class MidflightReacquireTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
        self.bot.armed = True
        self.bot.level_has_seen_boot = True
        self.bot.bootstrap_active = False

    def _established_result(self):
        assert self.bot.tracker is not None
        result = None
        for now, x, y in [
            (0.000, 960.0, 510.0),
            (0.032, 944.0, 555.0),
            (0.064, 928.0, 602.5),
        ]:
            result = self.bot.tracker.update(
                [TrackCandidate(x, y, 2300.0)], now
            )
        assert result is not None and result.active
        return result

    def test_l31_candidate_is_accepted_but_low_score_effect_is_rejected(self) -> None:
        previous = self._established_result()
        self.bot.last_identity_observation = (0.064, 928.0, 602.5)
        self.assertTrue(self.bot._begin_midflight_reacquire(0.627, previous))

        true_boot = TrackCandidate(
            921.5, 873.5, 1264.64,
            payload=Detection(921.5, 873.5, 40, 34, 900.0),
        )
        nearby_effect = TrackCandidate(
            1084.0, 608.0, 629.0,
            payload=Detection(1084.0, 608.0, 35, 22, 500.0),
        )
        far_bright_effect = TrackCandidate(
            1510.0, 420.0, 3000.0,
            payload=Detection(1510.0, 420.0, 45, 30, 800.0),
        )
        accepted = self.bot._midflight_acquisition_candidates(
            [true_boot, nearby_effect, far_bright_effect], 0.627
        )
        self.assertEqual(accepted, [true_boot])

    def test_startup_never_uses_midflight_reacquire(self) -> None:
        previous = self._established_result()
        self.bot.last_identity_observation = (0.064, 928.0, 602.5)
        self.bot.level_has_seen_boot = False
        self.assertFalse(self.bot._begin_midflight_reacquire(0.20, previous))
        self.assertIsNone(self.bot.midflight_reacquire_anchor)

    def test_near_roof_loss_uses_existing_roof_logic_instead(self) -> None:
        previous = self._established_result()
        self.bot.last_identity_observation = (
            0.064,
            1100.0,
            self.bot.catch_y - 20.0,
        )
        self.assertFalse(self.bot._begin_midflight_reacquire(0.20, previous))

    def test_detect_boot_reseeds_on_the_same_lost_frame(self) -> None:
        previous = self._established_result()
        self.assertTrue(previous.active)
        self.bot.last_identity_observation = (0.064, 928.0, 602.5)

        detections = iter([
            Detection(921.5, 873.5, 40, 34, 900.0),
            Detection(925.5, 906.5, 40, 34, 900.0),
            Detection(929.5, 908.0, 40, 34, 900.0),
        ])
        current = {"detection": next(detections)}

        self.bot._moving_mask = lambda board, now: np.ones(board.shape[:2], dtype=np.uint8)
        self.bot._detect_candidates_in_rect = lambda board, motion, rect: [
            (current["detection"], 1500.0)
        ]
        frame = np.zeros(
            (self.bot.boot_bottom - self.bot.boot_top, self.bot.capture_width, 3),
            dtype=np.uint8,
        )

        assert self.bot.tracker is not None
        real_update = self.bot.tracker.update
        forced_loss = {"pending": True}

        def update_with_one_forced_loss(candidates, now, *, acquisition_candidates=None):
            if forced_loss["pending"]:
                forced_loss["pending"] = False
                self.bot.tracker.hypotheses.clear()
                return self.bot.tracker._result_lost(
                    candidate_count=len(candidates),
                    gated_count=0,
                    best_gate=0.0,
                    selected_distance=None,
                )
            return real_update(
                candidates, now, acquisition_candidates=acquisition_candidates
            )

        self.bot.tracker.update = update_with_one_forced_loss
        first = self.bot.detect_boot(frame, 0.700, 1221.0)
        self.assertIsNone(first)
        self.assertEqual(self.bot.association_kind, "midflight_reacquire")
        self.assertTrue(self.bot._midflight_reacquire_is_active(0.700))
        self.assertTrue(self.bot.tracker.has_active)

        current["detection"] = next(detections)
        second = self.bot.detect_boot(frame, 0.731, 1221.0)
        self.assertIsNone(second)

        current["detection"] = next(detections)
        third = self.bot.detect_boot(frame, 0.762, 1221.0)
        self.assertIsNotNone(third)
        assert third is not None
        self.assertAlmostEqual(third.x, 929.5)
        self.assertFalse(self.bot._midflight_reacquire_is_active(0.762))

    def test_window_expiry_discards_unconfirmed_seed(self) -> None:
        previous = self._established_result()
        self.bot.last_identity_observation = (0.064, 928.0, 602.5)
        start = 0.627
        self.assertTrue(self.bot._begin_midflight_reacquire(start, previous))
        assert self.bot.tracker is not None
        self.bot.tracker.reset()
        self.bot.tracker.update(
            [TrackCandidate(921.5, 873.5, 1264.64)],
            start,
            acquisition_candidates=[TrackCandidate(921.5, 873.5, 1264.64)],
        )
        self.assertTrue(self.bot.tracker.has_active)
        self.bot._expire_midflight_reacquire(
            start + MIDFLIGHT_REACQUIRE_WINDOW_SECONDS + 0.001
        )
        self.assertFalse(self.bot.tracker.has_active)
        self.assertIsNone(self.bot.midflight_reacquire_anchor)


if __name__ == "__main__":
    unittest.main(verbosity=2)
