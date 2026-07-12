"""Closed-loop terminal-catch replay for the v0.87 30-FPS profile."""
from __future__ import annotations

import csv
from pathlib import Path

from boot_bot import BootBot, ScreenGeometry, configure_runtime_profile

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "v087" / "slow30_terminal_windows.csv"


def load_rows() -> list[dict[str, float]]:
    with FIXTURE.open(newline="", encoding="utf-8") as fh:
        return [
            {name: float(value) for name, value in row.items()}
            for row in csv.DictReader(fh)
        ]


def advance(bot: BootBot, x: float, v: float, move: str | None, dt: float) -> tuple[float, float]:
    remaining = dt
    while remaining > 1e-9:
        step = min(0.0025, remaining)
        x, v = bot.predictive_controller._advance(x, v, move, step)
        remaining -= step
    return x, v


def main() -> None:
    configure_runtime_profile(30)
    bot = BootBot(ScreenGeometry(1920, 1080), dry_run=True)
    rows = load_rows()

    # State at the beginning of the final visible descent, measured from the
    # supplied 30-FPS run.  The fixture contains the actual visual catch windows
    # emitted by the full tracker/ballistic pipeline after duplicate-frame
    # gating; this test exercises the real MPC and calibrated cart plant.
    x = 785.0
    v = 0.0
    move: str | None = None
    last_change = -1.0
    decisions: list[str | None] = []

    for index, row in enumerate(rows):
        now = row["t_s"]
        command_age = None if move is None else max(0.0, now - last_change)
        choice = bot.predictive_controller.choose(
            cart_x=x,
            cart_v=v,
            low=row["low"],
            high=row["high"],
            seconds=row["ttc"],
            current_move=move,
            command_age=command_age,
        )
        if choice.move != move:
            move = choice.move
            last_change = now
        decisions.append(move)

        if index + 1 < len(rows):
            dt = rows[index + 1]["t_s"] - now
            x, v = advance(bot, x, v, move, dt)

    final_low = rows[-1]["low"]
    final_high = rows[-1]["high"]
    assert final_low <= x <= final_high, (x, final_low, final_high)
    margin = min(x - final_low, final_high - x)
    assert margin >= 15.0, margin
    assert "d" in decisions, decisions
    # It must also brake/coast before contact rather than hit the roof at vmax.
    assert decisions[-1] is None, decisions[-6:]
    assert abs(v) <= 1.0, v

    print(
        "PASS: v0.87 slow30 closed-loop replay catches at "
        f"x={x:.3f} inside [{final_low:.3f}, {final_high:.3f}] "
        f"with {margin:.3f}px margin."
    )


if __name__ == "__main__":
    main()
