"""Tests for releasing stale steering immediately after roof contact."""
from __future__ import annotations

import unittest

from boot_bot import BootBot, ScreenGeometry, LEFT_KEY


class ContactReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
        self.bot.current_move = LEFT_KEY
        self.bot.last_time_to_catch = 0.050
        self.bot.last_ttc_reference_time = 100.0

    def test_imminent_contact_preserves_current_command(self) -> None:
        handled = self.bot._handle_contact_deadtime(0.050)
        self.assertTrue(handled)
        self.assertEqual(self.bot.current_move, LEFT_KEY)
        self.assertEqual(self.bot.last_decision, "contact_deadtime_hold")

    def test_elapsed_contact_releases_stale_command(self) -> None:
        handled = self.bot._handle_contact_deadtime(0.0)
        self.assertTrue(handled)
        self.assertIsNone(self.bot.current_move)
        self.assertEqual(self.bot.last_decision, "contact_elapsed_release")
        self.assertEqual(self.bot.planner_choice, "release")
        self.assertIsNone(self.bot.last_time_to_catch)
        self.assertIsNone(self.bot.last_ttc_reference_time)


if __name__ == "__main__":
    unittest.main(verbosity=2)
