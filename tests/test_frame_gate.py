"""Regression checks for the 30-FPS UI frame gate introduced in v0.87."""
from __future__ import annotations

import numpy as np

from boot_bot import UIFrameGate


def frame(x: int) -> np.ndarray:
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[160:188, x:x + 24] = (210, 180, 40)
    image[170:176, x + 5:x + 19] = (255, 255, 255)
    return image


def main() -> None:
    gate = UIFrameGate(heartbeat_seconds=0.12)
    first = gate.inspect(frame(100), 0.000)
    assert first.process and not first.duplicate

    exact = gate.inspect(frame(100), 0.016)
    assert exact.duplicate and not exact.process

    # A one-to-three-level capture/codec fluctuation must still be rejected.
    noisy = frame(100).astype(np.int16)
    noisy += 2
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    near = gate.inspect(noisy, 0.033)
    assert near.duplicate and not near.process

    moved = gate.inspect(frame(108), 0.050)
    assert moved.process and not moved.duplicate

    # A static transition screen receives a bounded heartbeat so wall-clock
    # transition logic cannot stall forever.
    assert not gate.inspect(frame(108), 0.083).process
    heartbeat = gate.inspect(frame(108), 0.183)
    assert heartbeat.process and heartbeat.duplicate and heartbeat.heartbeat

    # Alternating unique/duplicate frames should estimate about 30 FPS.
    gate.reset()
    t = 0.0
    x = 100
    gate.inspect(frame(x), t)
    for _ in range(20):
        t += 1.0 / 60.0
        gate.inspect(frame(x), t)  # duplicate capture
        t += 1.0 / 60.0
        x += 3
        gate.inspect(frame(x), t)  # next rendered UI state
    assert 27.0 <= gate.estimated_fps <= 33.0, gate.estimated_fps
    print("PASS: v0.87 UI frame gate rejects capture duplicates and preserves real motion.")


if __name__ == "__main__":
    main()
