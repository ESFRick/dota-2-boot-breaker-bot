from __future__ import annotations

import cv2
import numpy as np

from board_geometry import Rect, RectBoardPredictor, first_hit, trace_to_roof


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_exact_normals() -> None:
    horizontal = Rect(100, 80, 210, 96, "tile_h").expanded(10)
    hit = first_hit(150, 170, 30, -110, [horizontal], 2.0)
    require(hit is not None, "horizontal scenario did not hit")
    require(hit.nx == 0 and hit.ny == 1, f"horizontal normal wrong: {hit}")
    route = trace_to_roof(
        x=150, y=170, vx=30, vy=-110, roof_y=240, rects=[horizontal], max_time=3.0, max_hits=8
    )
    require(route is not None and route.hits, "horizontal route missing")
    require(route.hits[0].kind == "tile_horizontal", f"wrong kind: {route.hits[0]}")
    require(route.landing_x > 150, "horizontal hit incorrectly flipped X")

    vertical = Rect(195, 70, 212, 195, "tile_v").expanded(10)
    hit = first_hit(140, 130, 115, 25, [vertical], 2.0)
    require(hit is not None, "vertical scenario did not hit")
    require(hit.nx == -1 and hit.ny == 0, f"vertical normal wrong: {hit}")
    route = trace_to_roof(
        x=140, y=130, vx=115, vy=25, roof_y=240, rects=[vertical], max_time=6.0, max_hits=8
    )
    require(route is not None and route.hits, "vertical route missing")
    require(route.hits[0].kind == "tile_vertical", f"wrong kind: {route.hits[0]}")
    require(route.landing_x < 195, "vertical hit did not flip X")


def _make_frame() -> tuple[RectBoardPredictor, np.ndarray]:
    predictor = RectBoardPredictor(
        width=340,
        height=250,
        board_width=300,
        wall_left=12,
        wall_right=288,
        catch_y=220,
        x_scale=1.0,
        map_downscale=1.0,
    )
    predictor.play_top = 0
    predictor.map_bottom = 205
    predictor.boot_radius = 8.0
    predictor.boot_clear_radius = 12.0
    predictor.side_exclusion = 0
    frame = np.zeros((250, 340, 3), dtype=np.uint8)
    return predictor, frame


def test_geometry_extraction_and_axis_route() -> None:
    predictor, frame = _make_frame()
    # HSV-equivalent BGR warm brick: orange, high S/V.
    cv2.rectangle(frame, (125, 78), (240, 94), (0, 195, 230), -1)
    # A second disconnected piece proves extraction does not collapse all
    # coloured content into one connected bounding rectangle.
    cv2.rectangle(frame, (35, 133), (78, 149), (0, 195, 230), -1)
    predictor.update(frame, boot_x=55, boot_y=165, now=0.0, force=True)
    require(predictor.ready, "extractor not ready")
    snapshot = predictor._snapshot
    assert snapshot is not None
    require(snapshot.raw_rect_count >= 2, f"rectangles collapsed: {snapshot.raw_rect_count}")
    route = predictor.predict(x=55, y=165, vx=118, vy=-95)
    require(route is not None, "geometry route absent")
    require(route.collisions >= 1, f"brick was ignored: {route}")
    require(route.first_event is not None and route.first_event.kind == "tile_horizontal", f"bad first event: {route}")
    # No online validation yet: it must be shadow-only despite a geometrically
    # stable route. This is the guard against an unverified map steering live A/D.
    require(route.confidence < 0.74, f"unvalidated map became authoritative: {route.confidence}")


def test_validation_gate_and_mismatch() -> None:
    predictor, frame = _make_frame()
    cv2.rectangle(frame, (125, 78), (240, 94), (0, 195, 230), -1)
    predictor.update(frame, boot_x=55, boot_y=165, now=0.0, force=True)
    shadow = predictor.predict(x=55, y=165, vx=118, vy=-95, now=0.0)
    require(shadow is not None and shadow.first_event is not None, "no shadow prediction")
    event = shadow.first_event
    matched = predictor.observe_deflection(
        now=0.3,
        x=event.x,
        y=event.y,
        incoming_vx=118,
        incoming_vy=-95,
        outgoing_vx=118,
        outgoing_vy=95,
    )
    require(matched, "true axis-aligned observed collision did not validate")
    once = predictor.predict(x=55, y=165, vx=118, vy=-95, now=0.30)
    require(once is not None and once.confidence < 0.74, "one matching collision granted authority")
    second_event = once.first_event
    require(second_event is not None, "second shadow route lost its first collision")
    matched = predictor.observe_deflection(
        now=0.30 + second_event.t,
        x=second_event.x,
        y=second_event.y,
        incoming_vx=118,
        incoming_vy=-95,
        outgoing_vx=118,
        outgoing_vy=95,
    )
    require(matched, "second true collision did not validate")
    trusted = predictor.predict(x=55, y=165, vx=118, vy=-95, now=0.31)
    require(trusted is not None and trusted.confidence >= 0.74, "two validated stable routes did not become eligible")

    # A prediction at the wrong physical location must revoke trust.
    predictor.predict(x=55, y=165, vx=118, vy=-95, now=0.32)
    mismatch = predictor.observe_deflection(
        now=0.4,
        x=event.x + 150,
        y=event.y,
        incoming_vx=118,
        incoming_vy=-95,
        outgoing_vx=118,
        outgoing_vy=95,
    )
    require(not mismatch, "wrong collision position was accepted")
    guarded = predictor.predict(x=55, y=165, vx=118, vy=-95, now=0.40)
    require(guarded is not None and guarded.confidence < 0.74, "mismatched map retained authority")



def test_timing_mismatch_cannot_validate() -> None:
    predictor, frame = _make_frame()
    cv2.rectangle(frame, (125, 78), (240, 94), (0, 195, 230), -1)
    predictor.update(frame, boot_x=55, boot_y=165, now=0.0, force=True)
    shadow = predictor.predict(x=55, y=165, vx=118, vy=-95, now=0.0)
    require(shadow is not None and shadow.first_event is not None, "no route for timing guard")
    event = shadow.first_event
    # Correct location and reflection axis, but far too late: this is an
    # unrelated later hit and must not certify the old map.
    matched = predictor.observe_deflection(
        now=event.t + 0.80,
        x=event.x,
        y=event.y,
        incoming_vx=118,
        incoming_vy=-95,
        outgoing_vx=118,
        outgoing_vy=95,
    )
    require(not matched, "late unrelated collision validated stale geometry")
    require(predictor.last_validation_status == "time_mismatch", predictor.last_validation_status)


def test_corner_is_explicit() -> None:
    corner = Rect(100, 100, 150, 150, "tile_corner").expanded(8)
    hit = first_hit(50, 50, 100, 100, [corner], 1.0)
    require(hit is not None, "corner did not hit")
    require(hit.nx == -1 and hit.ny == -1, f"corner did not produce explicit tie: {hit}")


def main() -> int:
    test_exact_normals()
    test_geometry_extraction_and_axis_route()
    test_validation_gate_and_mismatch()
    test_timing_mismatch_cannot_validate()
    test_corner_is_explicit()
    print("test_geometry_v070: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
