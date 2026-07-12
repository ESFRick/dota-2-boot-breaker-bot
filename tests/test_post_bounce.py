from __future__ import annotations

import unittest

from boot_bot import BootBot, LEFT_KEY, RIGHT_KEY, ScreenGeometry


class PostBouncePursuitTests(unittest.TestCase):
    def make_bot(self) -> BootBot:
        bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
        self.addCleanup(bot.stop)
        return bot

    def test_l1_near_vertical_rebound_does_not_guess_left(self) -> None:
        """Exact v0.81 L1 rebound: outgoing vx never earns pursuit."""
        bot = self.make_bot()
        t = 100.0
        roof_y = bot.catch_y - 42.0
        bounced = bot._observe_post_bounce_motion(
            now=t,
            boot_y=roof_y,
            vx=172.942,
            vy=-338.898,
            previous_vy=313.149,
            raw_vx=-187.5,
        )
        self.assertTrue(bounced)
        self.assertIsNone(bot.post_bounce_pursuit_move)

        for dt, vx, vy in (
            (0.015, 43.196, -725.575),
            (0.031, -35.396, -1192.938),
            (0.047, -54.978, -1192.354),
        ):
            bot._observe_post_bounce_motion(
                now=t + dt,
                boot_y=roof_y - 20.0,
                vx=vx,
                vy=vy,
                previous_vy=-338.898,
            )
        self.assertIsNone(bot.post_bounce_pursuit_move)

        # The broad preview band contains the cart, so stable v0.80 behaviour is
        # neutral.  v0.81 incorrectly forced A for another 300 ms here.
        bot.last_prediction_source = "preview"
        bot.last_time_to_catch = None
        bot.cart_model_x = 1576.0
        bot.cart_model_v = 0.0
        bot.cart_model_time = t + 0.050
        bot.steer_prediction_window(1530.0, 1577.0, 1576.0, t + 0.050)
        self.assertIsNone(bot.current_move)
        self.assertTrue(bot.last_decision.startswith("preview_"))

    def test_l4_strong_raw_displacement_activates_immediately(self) -> None:
        """Exact v0.80 L4 bounce: one decisive observed displacement is enough."""
        bot = self.make_bot()
        t = 200.0
        roof_y = bot.catch_y - 48.0
        bot._observe_post_bounce_motion(
            now=t,
            boot_y=roof_y,
            vx=-228.760,
            vy=-674.410,
            previous_vy=913.658,
            raw_vx=-866.667,
        )
        self.assertEqual(bot.post_bounce_pursuit_move, LEFT_KEY)

        # The old preview policy could coast because its stop point reached the
        # provisional band or because the cruise cap was exceeded.  A confirmed
        # moving rebound must instead keep A while the cart is still behind it.
        bot.current_move = RIGHT_KEY
        bot.last_move_change_time = t - 0.20
        bot.cart_model_x = 1575.0
        bot.cart_model_v = 650.0
        bot.cart_model_time = t
        bot.last_prediction_source = "preview"
        bot.last_time_to_catch = None
        bot.steer_prediction_window(1489.0, 1537.0, 1575.0, t)
        self.assertEqual(bot.current_move, LEFT_KEY)
        self.assertEqual(bot.last_decision, "post_bounce_pursuit_left")

        # Once a real countdown appears, the same observed flight must remain
        # authoritative while the cart is still behind the moving corridor.
        bot.last_prediction_source = "legacy_direct"
        bot.last_time_to_catch = 0.13
        bot.cart_model_x = 1300.0
        bot.cart_model_v = -700.0
        bot.cart_model_time = t + 0.050
        bot.steer_prediction_window(1155.0, 1262.0, 1300.0, t + 0.050)
        self.assertEqual(bot.current_move, LEFT_KEY)
        self.assertEqual(bot.last_decision, "post_bounce_intercept_left")

    def test_pursuit_is_live_and_can_reverse_or_expire(self) -> None:
        bot = self.make_bot()
        t = 300.0
        roof_y = bot.catch_y - 40.0
        bot._observe_post_bounce_motion(
            now=t,
            boot_y=roof_y,
            vx=-260.0,
            vy=-700.0,
            previous_vy=800.0,
        )
        bot._observe_post_bounce_motion(
            now=t + 0.016,
            boot_y=roof_y - 10.0,
            vx=-350.0,
            vy=-900.0,
            previous_vy=-700.0,
        )
        self.assertEqual(bot.post_bounce_pursuit_move, LEFT_KEY)

        # Two real opposite samples replace the direction. This proves the mode
        # is observation-driven rather than a timed blind latch.
        bot._observe_post_bounce_motion(
            now=t + 0.032,
            boot_y=roof_y - 18.0,
            vx=320.0,
            vy=-850.0,
            previous_vy=-900.0,
        )
        self.assertIsNone(bot.post_bounce_pursuit_move)
        bot._observe_post_bounce_motion(
            now=t + 0.048,
            boot_y=roof_y - 25.0,
            vx=410.0,
            vy=-800.0,
            previous_vy=-850.0,
        )
        self.assertEqual(bot.post_bounce_pursuit_move, RIGHT_KEY)

        self.assertIsNone(
            bot._post_bounce_preview_request(
                centre=1400.0,
                cart_x=1300.0,
                now=t + 0.048 + 0.100,
            )
        )
        self.assertIsNone(bot.post_bounce_pursuit_move)


if __name__ == "__main__":
    unittest.main(verbosity=2)
