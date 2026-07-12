import unittest
from boot_bot import (
    BootBot, ScreenGeometry, RIGHT_KEY, LEFT_KEY,
    CART_MIN_RELEASE_HOLD_SECONDS, CART_EFFECTIVE_COMMAND_HOLD_SECONDS,
)

class PreviewPolicyTests(unittest.TestCase):
    def make_bot(self):
        return BootBot(ScreenGeometry(2560, 1440), dry_run=True)

    def test_preview_dispatch_does_not_call_terminal_mpc(self):
        bot = self.make_bot()
        now = 100.0
        bot.last_prediction_source = 'preview'
        bot.last_time_to_catch = None
        bot.steer_prediction_window(1418.0, 1466.0, 1365.0, now)
        self.assertEqual(bot.control_regime, 'preview')
        self.assertEqual(bot.current_move, RIGHT_KEY)
        self.assertTrue(bot.last_decision.startswith('preview_'))

    def test_preview_neutralizes_instead_of_countersteering(self):
        bot = self.make_bot()
        now = 100.0
        bot.current_move = RIGHT_KEY
        bot.last_move_change_time = now - CART_EFFECTIVE_COMMAND_HOLD_SECONDS - 0.05
        bot.last_prediction_source = 'preview'
        bot.last_time_to_catch = None
        # Cart is slightly beyond an uncertain preview centre while still moving right.
        # Terminal MPC used to send A here. Preview must coast first.
        bot.cart_model_v = 720.0
        bot.cart_model_x = 1458.0
        bot.cart_model_time = now
        bot.steer_prediction_window(1433.0, 1481.0, 1458.0, now)
        self.assertNotEqual(bot.current_move, LEFT_KEY)
        self.assertIsNone(bot.current_move)
        self.assertTrue(bot.last_decision.startswith('preview_'))

    def test_preview_is_not_held_through_reacquire(self):
        bot = self.make_bot()
        bot.current_move = RIGHT_KEY
        bot.control_regime = 'preview'
        bot.control_track_break_time = 100.0
        self.assertFalse(bot._hold_command_during_reacquire(100.03))

    def test_release_is_legal_before_opposite_direction(self):
        bot = self.make_bot()
        t0 = 20.0
        self.assertTrue(bot.set_move(RIGHT_KEY, now=t0))
        self.assertFalse(bot.set_move(None, now=t0 + CART_MIN_RELEASE_HOLD_SECONDS - 0.001))
        self.assertTrue(bot.set_move(None, now=t0 + CART_MIN_RELEASE_HOLD_SECONDS + 0.001))
        self.assertTrue(bot.set_move(RIGHT_KEY, now=30.0))
        self.assertFalse(bot.set_move(LEFT_KEY, now=30.0 + CART_EFFECTIVE_COMMAND_HOLD_SECONDS - 0.001))
        self.assertTrue(bot.set_move(LEFT_KEY, now=30.0 + CART_EFFECTIVE_COMMAND_HOLD_SECONDS + 0.001))

if __name__ == '__main__':
    unittest.main(verbosity=2)
