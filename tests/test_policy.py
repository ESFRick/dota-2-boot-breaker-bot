from boot_bot import GEOMETRY_DEFLECTION_REASONS


def main() -> int:
    expected = {"post_gap_rebound", "vertical_flip", "turn_break", "velocity_residual"}
    assert set(GEOMETRY_DEFLECTION_REASONS) == expected
    assert "normal" not in GEOMETRY_DEFLECTION_REASONS
    assert "short_occlusion" not in GEOMETRY_DEFLECTION_REASONS
    print("test_boot_policy_v070: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
