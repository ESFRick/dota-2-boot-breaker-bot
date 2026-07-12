"""Run the curated regression suite without external test frameworks."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TESTS = ROOT / "tests"

QUICK = [
    "test_policy.py",
    "test_geometry.py",
    "test_control_integrity.py",
    "test_tracker_integrity.py",
    "test_controller.py",
    "test_preview.py",
    "test_contact.py",
    "test_launch.py",
    "test_post_bounce.py",
    "test_terminal_dropout.py",
    "test_frame_gate.py",
    "test_midflight_reacquire.py",
    "test_resolution_scaling.py",
]

REPLAYS = [
    "regression_actuator_replay.py",
    "regression_preview_replay.py",
    "regression_preflight.py",
    "regression_post_bounce.py",
    "regression_slow30_cart.py",
    "regression_slow30_terminal.py",
    "regression_midflight_reacquire.py",
]


def run_script(name: str) -> None:
    script = TESTS / name
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Dota Boot Bot regressions.")
    parser.add_argument("--quick", action="store_true", help="Skip trace-backed replay regressions.")
    args = parser.parse_args()

    for name in QUICK:
        run_script(name)
    if not args.quick:
        for name in REPLAYS:
            run_script(name)

    mode = "quick" if args.quick else "full"
    print(f"\nPASS: {mode} validation suite completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
