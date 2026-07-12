"""Measured 30-FPS cart-plant regression for v0.87."""
from __future__ import annotations

import csv
from pathlib import Path
from math import sqrt

from boot_bot import BootBot, ScreenGeometry, configure_runtime_profile

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "v087" / "slow30_cart_acceleration.csv"


def load_fixture() -> list[tuple[float, float]]:
    with FIXTURE.open(newline="", encoding="utf-8") as fh:
        return [(float(row["t_s"]), float(row["cart_x"])) for row in csv.DictReader(fh)]


def main() -> None:
    configure_runtime_profile(30)
    bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
    points = load_fixture()
    x0 = points[0][1]
    errors: list[float] = []
    for t_s, observed_x in points:
        predicted_x, _ = bot.predictive_controller._simulate(
            x=x0,
            v=0.0,
            current_move="d",
            candidate_move="d",
            total_seconds=t_s,
        )
        errors.append(predicted_x - observed_x)

    rmse = sqrt(sum(error * error for error in errors) / len(errors))
    max_error = max(abs(error) for error in errors)
    assert rmse <= 4.0, rmse
    assert max_error <= 7.0, max_error
    assert abs(errors[-1]) <= 2.0, errors[-1]

    # Recorded release: x=1056, roughly -404 px/s, settled near x=1040.
    stop_x, stop_v = bot.predictive_controller._simulate(
        x=1056.0,
        v=-404.0,
        current_move=None,
        candidate_move=None,
        total_seconds=0.219,
    )
    assert 1031.0 <= stop_x <= 1042.0, stop_x
    assert abs(stop_v) <= 1.0, stop_v

    # The failed live catch required the cart centre to enter [1343.1, 1449.8].
    # The calibrated model correctly says that starting at x=1231 with 141 ms
    # left cannot reach that corridor; the legacy vmax falsely said it could.
    predicted_x, _ = bot.predictive_controller._simulate(
        x=1231.0,
        v=506.0,
        current_move="d",
        candidate_move="d",
        total_seconds=0.14071,
    )
    assert predicted_x < 1343.096, predicted_x

    print(
        "PASS: v0.87 slow30 cart model matches the measured run "
        f"(RMSE={rmse:.3f}px, max={max_error:.3f}px)."
    )


if __name__ == "__main__":
    main()
