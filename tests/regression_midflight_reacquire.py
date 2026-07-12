"""Replay the L31 identity-loss candidate sequence through v0.88 recovery."""
from __future__ import annotations

import csv
from pathlib import Path

from boot_bot import BootBot, Detection, ScreenGeometry
from tracking import Candidate as TrackCandidate

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "v088" / "l31_midflight_reacquire.csv"


def main() -> None:
    bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
    bot.armed = True
    bot.level_has_seen_boot = True
    bot.bootstrap_active = False
    assert bot.tracker is not None

    previous = None
    for now, x, y in [
        (5236.000, 937.5, 570.5),
        (5236.031, 931.0, 590.5),
        (5236.062, 928.0, 602.5),
    ]:
        previous = bot.tracker.update([TrackCandidate(x, y, 2200.0)], now)
    assert previous is not None and previous.active
    bot.last_identity_observation = (5236.062, 928.0, 602.5)

    rows = list(csv.DictReader(FIXTURE.open(newline="", encoding="utf-8")))
    first_t = float(rows[0]["t_s"])
    assert bot._begin_midflight_reacquire(first_t, previous)

    cart_x = 1221.0
    first_x = float(rows[0]["x"])
    old_launch_corridor_accepts = (
        float(rows[0]["y"]) >= bot.bootstrap_min_y
        and abs(first_x - cart_x) <= bot.bootstrap_max_x_from_cart
    )
    assert not old_launch_corridor_accepts, "fixture must reproduce the v0.87 rejection"

    bot.tracker.reset()
    emitted = None
    emitted_time = None
    for row in rows:
        now = float(row["t_s"])
        detection = Detection(
            float(row["x"]), float(row["y"]), 40, 34, 900.0
        )
        candidate = TrackCandidate(
            detection.x,
            detection.y,
            float(row["score"]),
            payload=detection,
        )
        acquisition = None
        if not bot.tracker.has_active:
            acquisition = bot._midflight_acquisition_candidates([candidate], now)
        result = bot.tracker.update(
            [candidate], now, acquisition_candidates=acquisition
        )
        if result.candidate is not None:
            emitted = result.candidate
            emitted_time = now
            break

    assert emitted is not None, "v0.88 failed to re-emit the visible boot"
    assert emitted_time is not None and emitted_time <= 5236.703 + 1e-9
    assert abs(emitted.x - 929.5) < 1e-6
    assert abs(emitted.y - 908.0) < 1e-6

    print("PASS: L31 mid-flight identity is reacquired in three coherent frames")
    print(f"old launch corridor accepted first body: {old_launch_corridor_accepts}")
    print(f"v0.88 emitted at t={emitted_time:.3f}, x={emitted.x:.1f}, y={emitted.y:.1f}")


if __name__ == "__main__":
    main()
