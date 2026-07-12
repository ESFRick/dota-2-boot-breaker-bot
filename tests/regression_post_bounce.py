"""Counterfactual replay for the v0.81 L1 regression and v0.80 L4 miss.

The rule under test is level-independent:
* never infer rebound direction from a cart/board edge;
* arm early pursuit only from measured outgoing horizontal displacement;
* keep that live, observed direction authoritative while the cart is still
  behind the moving intercept corridor;
* expire or reverse it when observations stop supporting it.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

from boot_bot import BootBot, LEFT_KEY, RIGHT_KEY, ScreenGeometry

ROOT = Path(__file__).resolve().parent
L1 = ROOT / "fixtures" / "v082" / "l1_v081_early_failure_excerpt.csv"
L4 = ROOT / "fixtures" / "v082" / "l4_v080_cross_board_rebound_excerpt.csv"


def load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = {}
            for key, value in raw.items():
                if key in {"prediction_source", "input", "decision"}:
                    row[key] = value
                elif value in (None, ""):
                    row[key] = None
                else:
                    row[key] = float(value)
            rows.append(row)
    # One control observation per timestamp. Fixtures are already deduplicated,
    # but retaining the last row makes the regression robust to trace flush
    # duplicates from the original live CSV.
    by_time: dict[float, dict[str, object]] = {}
    for row in rows:
        by_time[float(row["t_s"])] = row
    return [by_time[t] for t in sorted(by_time)]


def l1_no_blind_edge_departure() -> None:
    rows = load_rows(L1)
    bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
    try:
        # First visible post-contact body in the failed v0.81 run. The raw
        # displacement is only about -188 px/s: this was a nearly vertical
        # rebound and must not earn a left command.
        before = next(row for row in rows if row["t_s"] == 25051.625)
        after = next(row for row in rows if row["t_s"] == 25051.656)
        raw_vx = (float(after["boot_x"]) - float(before["boot_x"])) / (
            float(after["t_s"]) - float(before["t_s"])
        )
        bounced = bot._observe_post_bounce_motion(
            now=float(after["t_s"]),
            boot_y=float(after["boot_y"]),
            vx=float(after["boot_vx"]),
            vy=float(after["boot_vy"]),
            previous_vy=float(before["boot_vy"]),
            raw_vx=raw_vx,
        )
        assert bounced
        assert bot.post_bounce_pursuit_move is None, (
            "near-vertical L1 rebound incorrectly armed pursuit"
        )

        previous = after
        for row in rows:
            t = float(row["t_s"])
            if not (25051.656 < t <= 25051.703) or row["boot_x"] is None:
                continue
            dt = t - float(previous["t_s"])
            raw = None if dt <= 0.0 else (
                float(row["boot_x"]) - float(previous["boot_x"])
            ) / dt
            bot._observe_post_bounce_motion(
                now=t,
                boot_y=float(row["boot_y"]),
                vx=float(row["boot_vx"]),
                vy=float(row["boot_vy"]),
                previous_vy=float(previous["boot_vy"]),
                raw_vx=raw,
            )
            previous = row
        assert bot.post_bounce_pursuit_move is None

        # v0.81 held A here and moved from roughly x=1576 to x=1192. Stable
        # preview logic with no observed pursuit stays neutral in the broad band.
        bot.last_prediction_source = "preview"
        bot.last_time_to_catch = None
        bot.cart_model_x = 1576.0
        bot.cart_model_v = 0.0
        bot.cart_model_time = 25051.703
        bot.steer_prediction_window(1530.0, 1577.0, 1576.0, 25051.703)
        assert bot.current_move is None
    finally:
        bot.stop()


def l4_cross_board_rebound_reaches_final_window() -> tuple[float, float, float]:
    rows = load_rows(L4)
    bot = BootBot(ScreenGeometry(2560, 1440), dry_run=True)
    try:
        prior = next(row for row in rows if row["t_s"] == 23777.781)
        active = [row for row in rows if float(row["t_s"]) >= 23777.796]
        first = active[0]
        raw_vx = (float(first["boot_x"]) - float(prior["boot_x"])) / (
            float(first["t_s"]) - float(prior["t_s"])
        )
        bot._observe_post_bounce_motion(
            now=float(first["t_s"]),
            boot_y=float(first["boot_y"]),
            vx=float(first["boot_vx"]),
            vy=float(first["boot_vy"]),
            previous_vy=float(prior["boot_vy"]),
            raw_vx=raw_vx,
        )
        assert bot.post_bounce_pursuit_move == LEFT_KEY, (
            "strong observed L4 rebound was not acted on at its first useful frame"
        )

        # Replay the calibrated cart plant from the exact first post-bounce
        # state. Decisions use only observed vx and each trace row's generic
        # preview/intercept corridor; no level number or route is encoded.
        x = 1575.0
        velocity = 99.212
        previous_time = float(first["t_s"])
        logical_move: Optional[str] = RIGHT_KEY
        last_change = previous_time - 0.200
        neutral_until = 0.0

        def advance(to_time: float) -> None:
            nonlocal x, velocity, previous_time
            while previous_time < to_time - 1e-12:
                dt = min(0.001, to_time - previous_time)
                physical_move = None if previous_time < neutral_until else logical_move
                x, velocity = bot.predictive_controller._advance(
                    x, velocity, physical_move, dt
                )
                previous_time += dt

        previous_boot = prior
        for index, row in enumerate(active):
            now = float(row["t_s"])
            advance(now)
            if index > 0 and row["boot_x"] is not None:
                dt = now - float(previous_boot["t_s"])
                raw = None
                if 0.0 < dt <= 0.040 and previous_boot["boot_x"] is not None:
                    raw = (
                        float(row["boot_x"]) - float(previous_boot["boot_x"])
                    ) / dt
                bot._observe_post_bounce_motion(
                    now=now,
                    boot_y=float(row["boot_y"]),
                    vx=float(row["boot_vx"]),
                    vy=float(row["boot_vy"]),
                    previous_vy=float(previous_boot["boot_vy"]),
                    raw_vx=raw,
                )
                previous_boot = row

            low = row["window_low"]
            high = row["window_high"]
            desired = logical_move
            if low is not None and high is not None:
                centre = 0.5 * (float(low) + float(high))
                pursuit = bot._post_bounce_preview_request(centre, x, now)
            else:
                pursuit = None

            if pursuit is not None:
                desired = pursuit
            elif row["prediction_source"] == "preview" and low is not None and high is not None:
                centre = 0.5 * (float(low) + float(high))
                if x < centre - bot.preview_dead:
                    desired = RIGHT_KEY
                elif x > centre + bot.preview_dead:
                    desired = LEFT_KEY
                else:
                    desired = None
            elif (
                row["prediction_source"] == "legacy_direct"
                and row["time_to_catch_s"] is not None
                and low is not None
                and high is not None
            ):
                choice = bot.predictive_controller.choose(
                    cart_x=x,
                    cart_v=velocity,
                    low=float(low),
                    high=float(high),
                    seconds=float(row["time_to_catch_s"]),
                    current_move=logical_move,
                    command_age=(
                        max(0.0, now - last_change)
                        if logical_move is not None
                        else None
                    ),
                )
                desired = choice.move
            # Reacquire/contact-deadtime rows preserve the meaningful existing
            # command, matching the live controller's bounded handoff.

            if desired != logical_move:
                required = 0.078 if desired is None else 0.100
                age = now - last_change if logical_move is not None else 999.0
                if logical_move is None or age >= required:
                    old_move = logical_move
                    logical_move = desired
                    if old_move is not None and desired is not None:
                        neutral_until = now + 0.012
                        last_change = neutral_until
                    else:
                        neutral_until = now
                        last_change = now

        last = active[-1]
        final_time = float(last["t_s"]) + float(last["time_to_catch_s"])
        advance(final_time)
        final_low = float(last["window_low"])
        final_high = float(last["window_high"])
        assert final_low <= x <= final_high, (
            f"counterfactual L4 cart x={x:.3f} missed [{final_low:.3f}, {final_high:.3f}]"
        )
        # Do not accept a one-pixel numerical fluke. The replay must retain a
        # useful margin against either edge of the roof interval.
        margin = min(x - final_low, final_high - x)
        assert margin >= 15.0, f"L4 safety margin too small: {margin:.3f}px"
        return x, velocity, margin
    finally:
        bot.stop()


def main() -> int:
    l1_no_blind_edge_departure()
    final_x, final_v, margin = l4_cross_board_rebound_reaches_final_window()
    print(
        "PASS: v0.81's blind L1 edge departure is absent; the observed L4 "
        f"cross-board rebound finishes at x={final_x:.3f}, v={final_v:.3f}, "
        f"with {margin:.3f}px minimum roof margin."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
