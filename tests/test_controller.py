"""v0.73 actuator-aware MPC regressions.

These are intentionally small, deterministic checks for the controller/model
contract.  The full L3 trace replay lives in ``regression_l3_actuator_mpc_v073``.
"""
from __future__ import annotations

import unittest

from control import LEFT, RIGHT, PredictiveCartController


class ActuatorAwareControllerTests(unittest.TestCase):
    def make_controller(self) -> PredictiveCartController:
        # 2560x1440 calibration from cart_calibration_v040_session.json.
        return PredictiveCartController(
            min_x=979.0,
            max_x=1577.0,
            accel=4130.96,
            coast_decel=6477.27,
            max_speed=1185.21,
            minimum_command_hold=0.100,
            reverse_neutral=0.012,
        )

    def test_fresh_command_is_not_scored_as_an_executable_reversal(self) -> None:
        controller = self.make_controller()
        choice = controller.choose(
            cart_x=1200.0,
            cart_v=600.0,
            low=1300.0,
            high=1400.0,
            seconds=0.25,
            current_move=RIGHT,
            command_age=0.031,
        )
        self.assertTrue(choice.command_locked)
        self.assertGreater(choice.lock_remaining, 0.06)
        self.assertEqual(choice.move, RIGHT)

    def test_l3_overshoot_prefers_release_to_full_countersteer(self) -> None:
        """Exact v0.72 L3 sample at 93216.734.

        The old MPC kept D for a fictitious 78 ms, then imagined an 85 ms A
        pulse.  It therefore chose A.  The real input switched immediately and
        held A, throwing the cart left.  With the executable state model,
        release stops inside the current catch corridor.
        """
        controller = self.make_controller()
        choice = controller.choose(
            cart_x=1386.0,
            cart_v=1066.734,
            low=1433.798,
            high=1540.465,
            seconds=0.20519,
            current_move=RIGHT,
            command_age=0.266,
        )
        self.assertIsNone(choice.move)
        self.assertGreaterEqual(choice.predicted_x, 1433.798)
        self.assertLessEqual(choice.predicted_x, 1540.465)
        self.assertLess(abs(choice.predicted_v), 1.0)

    def test_l3_recovery_can_reverse_after_real_hold_not_150ms_timer(self) -> None:
        """Exact later L3 sample at 93216.843.

        A had already been held for 109 ms.  The new corridor moved right and
        D must be legal now; v0.72's policy-only 150 ms hold denied it.
        """
        controller = self.make_controller()
        choice = controller.choose(
            cart_x=1416.0,
            cart_v=268.772,
            low=1454.610,
            high=1561.277,
            seconds=0.17716,
            current_move=LEFT,
            command_age=0.109,
        )
        self.assertFalse(choice.command_locked)
        self.assertEqual(choice.move, RIGHT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
