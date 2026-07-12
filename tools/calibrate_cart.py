"""Estimate the cart plant from real Boot Bash traces.

This tool is deliberately offline and advisory.  It extracts a robust estimate
of visible end-stops, input latency, acceleration, coast deceleration and top
speed from normal bot play.  It writes JSON; applying a result to bot constants
remains an explicit later change with replay regression coverage.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Sample:
    file: str
    t: float
    x: float
    move: str


def f(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        output = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return output if math.isfinite(output) else None


def robust(values: list[float], *, lower: float = 0.10, upper: float = 0.90) -> float | None:
    if not values:
        return None
    ordered = np.asarray(sorted(values), dtype=np.float64)
    lo = int(math.floor((len(ordered) - 1) * lower))
    hi = int(math.ceil((len(ordered) - 1) * upper)) + 1
    subset = ordered[lo:hi]
    return float(np.median(subset)) if len(subset) else float(np.median(ordered))


def quantile(values: list[float], q: float) -> float | None:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q)) if values else None


def read_samples(path: Path) -> list[Sample]:
    result: list[Sample] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            t, x = f(row.get("t_s")), f(row.get("cart_x"))
            if t is None or x is None:
                continue
            move = (row.get("input") or "release").strip().lower()
            if move not in {"a", "d", "release"}:
                move = "release"
            result.append(Sample(path.name, t, x, move))
    return result


def local_kinematics(samples: list[Sample]) -> list[tuple[Sample, float, float]]:
    """Return (centre sample, velocity, acceleration) from local quadratic fits."""
    output: list[tuple[Sample, float, float]] = []
    for index in range(2, len(samples) - 2):
        block = samples[index - 2:index + 3]
        if any(point.file != samples[index].file for point in block):
            continue
        moves = {point.move for point in block}
        if len(moves) != 1:
            continue
        times = np.asarray([point.t - samples[index].t for point in block], dtype=np.float64)
        if np.ptp(times) < 0.035 or np.ptp(times) > 0.18:
            continue
        xs = np.asarray([point.x for point in block], dtype=np.float64)
        try:
            coeff = np.polyfit(times, xs, 2)
        except np.linalg.LinAlgError:
            continue
        acceleration = float(2.0 * coeff[0])
        velocity = float(coeff[1])
        if abs(velocity) > 2200.0 or abs(acceleration) > 20000.0:
            continue
        output.append((samples[index], velocity, acceleration))
    return output


def estimate_latency(samples: list[Sample], velocities: dict[tuple[str, float], float]) -> list[float]:
    lags: list[float] = []
    for index in range(1, len(samples)):
        before, current = samples[index - 1], samples[index]
        if before.file != current.file or current.move not in {"a", "d"} or current.move == before.move:
            continue
        sign = 1.0 if current.move == "d" else -1.0
        for later in samples[index:min(len(samples), index + 14)]:
            if later.file != current.file or later.move != current.move:
                break
            velocity = velocities.get((later.file, later.t))
            if velocity is not None and sign * velocity >= 90.0:
                lag = later.t - current.t
                if 0.0 <= lag <= 0.22:
                    lags.append(lag)
                break
    return lags


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate Boot Bash cart parameters from traces.")
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cart_calibration.json"))
    args = parser.parse_args()

    grouped: list[list[Sample]] = []
    all_positions: list[float] = []
    for path in args.traces:
        samples = read_samples(path)
        if samples:
            grouped.append(samples)
            all_positions.extend(sample.x for sample in samples)
    if not grouped:
        raise SystemExit("No usable t_s/cart_x samples found.")

    measurements: list[tuple[Sample, float, float]] = []
    for samples in grouped:
        measurements.extend(local_kinematics(samples))

    left = []
    right = []
    coast = []
    driven_speed = []
    velocity_by_sample: dict[tuple[str, float], float] = {}
    for sample, velocity, acceleration in measurements:
        velocity_by_sample[(sample.file, sample.t)] = velocity
        if sample.move == "d" and velocity >= -80.0 and acceleration > 150.0:
            right.append(acceleration)
            driven_speed.append(abs(velocity))
        elif sample.move == "a" and velocity <= 80.0 and acceleration < -150.0:
            left.append(-acceleration)
            driven_speed.append(abs(velocity))
        elif sample.move == "release" and abs(velocity) >= 120.0 and acceleration * velocity < 0.0:
            coast.append(abs(acceleration))

    all_samples = [sample for group in grouped for sample in group]
    lags = estimate_latency(all_samples, velocity_by_sample)
    drive = robust(left + right)
    coast_decel = robust(coast)
    report = {
        "sources": [str(path) for path in args.traces],
        "coordinate_space": "screen pixels from trace cart_x",
        "samples": {
            "positions": len(all_positions),
            "local_kinematics": len(measurements),
            "drive_left": len(left),
            "drive_right": len(right),
            "coast": len(coast),
            "latency_events": len(lags),
        },
        "observed": {
            "cart_min_x": quantile(all_positions, 0.005),
            "cart_max_x": quantile(all_positions, 0.995),
            "drive_accel_px_s2": drive,
            "drive_accel_left_px_s2": robust(left),
            "drive_accel_right_px_s2": robust(right),
            "coast_decel_px_s2": coast_decel,
            "max_speed_px_s": quantile(driven_speed, 0.95),
            "input_latency_s": robust(lags, lower=0.0, upper=1.0),
        },
        "quality": {
            "sufficient_for_apply": bool(len(left) >= 20 and len(right) >= 20 and len(coast) >= 20 and len(lags) >= 5),
            "note": "Advisory only. Apply parameters only after replay regression of every saved failure clip.",
        },
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
