"""Counterfactual replay for the v0.72 L3 terminal-control failure.

It reuses the *observed* boot/catch-window sequence but evolves a fresh cart
through the same v0.73 actuator-aware model that controls the live bot.  This
is not presented as a replacement for a real Dota run; it is a deterministic
regression guard that prevents the exact D->A over-brake from returning.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from control import LEFT, RIGHT, PredictiveCartController


START_T = 93216.468
END_T = 93217.093
MIN_HOLD = 0.100
REVERSE_NEUTRAL = 0.012


@dataclass
class Plant:
    controller: PredictiveCartController
    x: float
    v: float
    t: float
    move: Optional[str]
    move_started: float
    pending_move: Optional[str] = None
    pending_start: float = 0.0

    def _advance(self, dt: float, move: Optional[str]) -> None:
        self.x, self.v = self.controller._advance(self.x, self.v, move, dt)

    def advance_to(self, target_t: float) -> None:
        while self.t + 1e-9 < target_t:
            if self.pending_move is not None and self.t < self.pending_start:
                next_t = min(target_t, self.pending_start)
                self._advance(next_t - self.t, None)
                self.t = next_t
                if self.t + 1e-9 >= self.pending_start:
                    self.move = self.pending_move
                    self.move_started = self.pending_start
                    self.pending_move = None
                continue
            dt = min(0.001, target_t - self.t)
            self._advance(dt, self.move)
            self.t += dt

    def apply(self, desired: Optional[str]) -> None:
        if desired == self.move and self.pending_move is None:
            return
        if self.move is not None and desired is not None and desired != self.move:
            self.move = None
            self.pending_move = desired
            self.pending_start = self.t + REVERSE_NEUTRAL
            return
        self.move = desired
        self.pending_move = None
        self.move_started = self.t


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay v0.73 control against the saved L3 terminal trace.")
    parser.add_argument(
        "trace",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "fixtures/v073/boot_trace_L03_20260705_234626.csv",
    )
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    with args.trace.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            try:
                now = f(row, "t_s")
            except (KeyError, TypeError, ValueError):
                continue
            if START_T - 1e-4 <= now <= END_T + 1e-4 and row.get("window_low") and row.get("cart_x"):
                rows.append(row)
    if len(rows) < 8:
        raise SystemExit("The supplied trace does not contain the expected L3 terminal window.")

    controller = PredictiveCartController(
        min_x=979.0,
        max_x=1577.0,
        accel=4130.961736339539,
        coast_decel=6477.2672616552545,
        max_speed=1185.210096919096,
        minimum_command_hold=MIN_HOLD,
        reverse_neutral=REVERSE_NEUTRAL,
        integration_step=0.001,
    )
    first = rows[0]
    # At 93216.468 the live controller had just started D from an essentially
    # stationary cart. Starting there lets the regression test cover the exact
    # sequence that later produced the erroneous A hold.
    plant = Plant(
        controller=controller,
        x=f(first, "cart_x"),
        v=0.0,
        t=f(first, "t_s"),
        move=RIGHT,
        move_started=f(first, "t_s"),
    )

    choice_at_overbrake: Optional[str] = None
    choice_after_target_moves_right: Optional[str] = None
    final_low = final_high = None

    for row in rows:
        now = f(row, "t_s")
        plant.advance_to(now)
        current_age = now - plant.move_started if plant.move is not None else None
        choice = controller.choose(
            cart_x=plant.x,
            cart_v=plant.v,
            low=f(row, "window_low"),
            high=f(row, "window_high"),
            seconds=f(row, "time_to_catch_s"),
            current_move=plant.move,
            command_age=current_age,
        )
        if abs(now - 93216.734) < 0.002:
            choice_at_overbrake = choice.move
        if abs(now - 93216.843) < 0.002:
            choice_after_target_moves_right = choice.move
        if not choice.command_locked:
            plant.apply(choice.move)
        final_low = f(row, "window_low")
        final_high = f(row, "window_high")

    assert choice_at_overbrake is None, (
        "terminal overshoot sent counter-steer instead of coasting; "
        f"got {choice_at_overbrake!r}"
    )
    assert choice_after_target_moves_right == RIGHT, (
        "controller did not recover toward the later right-shifted corridor; "
        f"got {choice_after_target_moves_right!r}"
    )
    assert final_low is not None and final_high is not None
    assert final_low - 1e-6 <= plant.x <= final_high + 1e-6, (
        f"counterfactual cart missed final window: x={plant.x:.2f}, "
        f"window=[{final_low:.2f}, {final_high:.2f}]"
    )
    print(
        "PASS: L3 replay coasts at the false over-brake, then regains D only "
        f"when the rightward corridor is real; final x={plant.x:.1f} "
        f"inside [{final_low:.1f}, {final_high:.1f}]."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
