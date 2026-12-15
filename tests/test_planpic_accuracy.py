"""Synthetic end-to-end floor-plan accuracy regression tests (planpic).

Covers five real-world failure modes plus sub-pixel gap sealing in ``rooms_from``:
1. Uneven page lighting / heavy shadow gradients across the page.
2. Hollow double-line CAD walls (with T-junctions, L-corners, openings, and furniture boxes).
3. Heavy 2-px hatching/dimension clutter and isolated bold stubs inside rooms.
4. Exterior front doors with threshold lines and swing arcs vs. exterior glazed windows.
5. Gapped corners (~1.2 * T) and slight collinear wall misalignment across openings.
6. Hairline (0.5-1.0 px) jamb and corner gaps in ``model.rooms_from``.

All fixtures are generated deterministically in memory using NumPy and Pillow (zero external files).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Point

from postterra_sketchmapper.planpic import convert, picture, walls
from postterra_sketchmapper.planpic.model import Opening, Plan, Scale, Wall, rooms_from


def _homography_scale(plan: Plan) -> float:
    """Linear scale factor (straightened px per original px) of ``plan.homography``."""
    assert plan.homography is not None
    H = plan.homography / plan.homography[2, 2]
    return math.sqrt(abs(np.linalg.det(H[:2, :2])))


def _to_straightened(plan: Plan, x: float, y: float) -> tuple[float, float]:
    """Map an original image pixel coordinate ``(x, y)`` into straightened plan pixels."""
    assert plan.homography is not None
    p = plan.homography @ np.array([float(x), float(y), 1.0], dtype=np.float64)
    return float(p[0] / p[2]), float(p[1] / p[2])


def _assert_points_in_distinct_closed_rooms(plan: Plan, points: list[tuple[float, float]]) -> None:
    """Assert that every ``(x, y)`` original-image point lands inside a distinct closed room."""
    assert len(plan.rooms) == len(points), [(r.name, r.closed, r.polygon.bounds) for r in plan.rooms]
    assert all(r.closed for r in plan.rooms), [(r.name, r.closed) for r in plan.rooms]
    seen: set[int] = set()
    for ox, oy in points:
        sx, sy = _to_straightened(plan, ox, oy)
        hits = [idx for idx, r in enumerate(plan.rooms) if r.polygon.covers(Point(sx, sy))]
        assert len(hits) == 1, ((ox, oy), (sx, sy), [(r.name, r.polygon.bounds) for r in plan.rooms])
        seen.add(hits[0])
    assert len(seen) == len(points)


def _fill_rect(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int, value) -> None:
    arr[y0:y1, x0:x1] = value


# --------------------------------------------------------------------------------------------------------------------
# 1. Uneven shadow gradient across the page
# --------------------------------------------------------------------------------------------------------------------

def test_uneven_shadow_gradient_plan():
    """A 2-room plan under a heavy lighting gradient (paper 245 left -> 135 right, ink 20..35) finds all walls
    on both sides and closes 2 rooms."""
    h, w = 1040, 1680
    xs = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    # Paper brightness drops smoothly from 245 on the left to 135 on the right (with mild vertical falloff).
    paper = 245.0 - 110.0 * xs - 4.0 * ys
    # Dark ink intensity scales physically with illumination across 35 (left) .. 20 (right).
    ink = 35.0 - 15.0 * xs

    wall_mask = np.zeros((h, w), dtype=bool)
    t = 12
    ht = t // 2
    # Outer perimeter: x in [120, 1560], y in [120, 920]
    _fill_rect(wall_mask, 120 - ht, 120 - ht, 1560 + ht, 120 + ht, True)   # top
    _fill_rect(wall_mask, 120 - ht, 920 - ht, 1560 + ht, 920 + ht, True)   # bottom
    _fill_rect(wall_mask, 120 - ht, 120 - ht, 120 + ht, 920 + ht, True)    # left (bright side)
    _fill_rect(wall_mask, 1560 - ht, 120 - ht, 1560 + ht, 920 + ht, True)  # right (heavily shadowed side)
    # Interior partition at x = 840 with a 70 px door gap (y = 485..555)
    _fill_rect(wall_mask, 840 - ht, 120 - ht, 840 + ht, 485, True)
    _fill_rect(wall_mask, 840 - ht, 555, 840 + ht, 920 + ht, True)

    gray = np.where(wall_mask, ink, paper)
    rgb = np.repeat(np.clip(np.rint(gray), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)

    plan = convert(rgb)
    assert len(plan.walls) >= 5, plan.walls

    # Confirm vertical walls were detected on BOTH the bright left side and the dark shadowed right side.
    ver_xs = [w_.x0 for w_ in plan.walls if not w_.horizontal]
    left_x, _ = _to_straightened(plan, 120, 520)
    right_x, _ = _to_straightened(plan, 1560, 520)
    assert any(abs(x - left_x) <= 20.0 for x in ver_xs), (left_x, ver_xs)
    assert any(abs(x - right_x) <= 20.0 for x in ver_xs), (right_x, ver_xs)

    _assert_points_in_distinct_closed_rooms(plan, [(480, 520), (1200, 520)])


# --------------------------------------------------------------------------------------------------------------------
# 2. Hollow / double-line CAD walls
# --------------------------------------------------------------------------------------------------------------------

def test_hollow_double_line_cad_plan():
    """A 2-room double-line CAD plan (two 2-px black outlines separated by a 12-px white cavity, T-junction
    partition, L-corners, door gap, glazed window gap, and thin furniture boxes) consolidates into single walls
    of true ~14-16 px thickness, drops furniture boxes, finds the door & window, and closes 2 rooms."""
    h, w = 1040, 1680
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    black = (0, 0, 0)

    # Geometry:
    # Outer face box: x in [120, 1560], y in [120, 920].
    # Line width = 2 px, white cavity = 12 px -> inner face inset by 14 px (total wall thickness = 16 px).
    # Partition centred at x = 840: left outline [832..834], cavity [834..846] (12 px), right outline [846..848].
    # Top exterior glazed window gap: x in [360, 480] (120 px wide).
    # Interior partition door gap: y in [460, 540] (80 px wide).

    # Outer horizontal outlines (top split by window gap; bottom continuous)
    _fill_rect(img, 120, 120, 360, 122, black)
    _fill_rect(img, 480, 120, 1560, 122, black)
    _fill_rect(img, 120, 918, 1560, 920, black)

    # Inner horizontal outlines (top split by window AND T-junction partition; bottom split by T-junction)
    _fill_rect(img, 134, 134, 360, 136, black)
    _fill_rect(img, 480, 134, 834, 136, black)
    _fill_rect(img, 846, 134, 1546, 136, black)
    _fill_rect(img, 134, 904, 834, 906, black)
    _fill_rect(img, 846, 904, 1546, 906, black)

    # Outer & inner vertical exterior outlines (L-corners flush)
    _fill_rect(img, 120, 120, 122, 920, black)
    _fill_rect(img, 134, 134, 136, 906, black)
    _fill_rect(img, 1558, 120, 1560, 920, black)
    _fill_rect(img, 1544, 134, 1546, 906, black)

    # Interior partition vertical double-line wall (T-junctions at top & bottom, door gap y=460..540)
    _fill_rect(img, 832, 134, 834, 460, black)
    _fill_rect(img, 846, 134, 848, 460, black)
    _fill_rect(img, 832, 540, 834, 906, black)
    _fill_rect(img, 846, 540, 848, 906, black)

    # Jamb end-caps sealing the hollow wall cavity at window and door jambs (standard CAD drafting)
    _fill_rect(img, 358, 120, 360, 136, black)
    _fill_rect(img, 480, 120, 482, 136, black)
    _fill_rect(img, 832, 458, 848, 460, black)
    _fill_rect(img, 832, 540, 848, 542, black)

    # Glazed window: two 2-px parallel glazing lines connecting jamb to jamb (spaced 5 px apart, not 14 px)
    _fill_rect(img, 360, 125, 480, 127, black)
    _fill_rect(img, 360, 130, 480, 132, black)

    # Thin 2-px furniture boxes inside both rooms (must NOT become walls)
    furniture = [
        (240, 580, 440, 760),   # bed in left room
        (1080, 320, 1340, 520), # table in right room
    ]
    for fx0, fy0, fx1, fy1 in furniture:
        _fill_rect(img, fx0, fy0, fx1, fy0 + 2, black)
        _fill_rect(img, fx0, fy1 - 2, fx1, fy1, black)
        _fill_rect(img, fx0, fy0, fx0 + 2, fy1, black)
        _fill_rect(img, fx1 - 2, fy0, fx1, fy1, black)

    plan = convert(img)
    k = _homography_scale(plan)

    # Consolidated walls have true ~14-16 px thickness in original image coordinates (NOT 2 px!).
    orig_thicks = [w_.thickness / k for w_ in plan.walls]
    med_thick = float(np.median(orig_thicks))
    assert 11.0 <= med_thick <= 19.0, (med_thick, orig_thicks)

    # Furniture boxes must be dropped (no wall intersecting the furniture interiors).
    for fx0, fy0, fx1, fy1 in furniture:
        ax, ay = _to_straightened(plan, fx0 + 10, fy0 + 10)
        bx, by = _to_straightened(plan, fx1 - 10, fy1 - 10)
        for wall in plan.walls:
            b = wall.polygon().bounds
            assert not (min(b[2], bx) > max(b[0], ax) and min(b[3], by) > max(b[1], ay)), (
                (fx0, fy0, fx1, fy1), wall
            )

    doors = [o for o in plan.openings if o.kind == "door"]
    windows = [o for o in plan.openings if o.kind == "window"]
    assert len(doors) >= 1, plan.openings
    assert len(windows) >= 1, plan.openings

    _assert_points_in_distinct_closed_rooms(plan, [(480, 360), (1200, 720)])


# --------------------------------------------------------------------------------------------------------------------
# 3. Heavy 2-px hatching/dimension clutter + isolated bold clutter blobs
# --------------------------------------------------------------------------------------------------------------------

def test_cluttered_text_and_furniture_plan():
    """A 2-room 10-px solid-wall plan packed with heavy 2-px hatching/dimension/furniture lines and isolated bold
    clutter blobs still locks typical_thickness onto ~10 px (not 2 px), suppresses isolated stubs, and closes 2 rooms."""
    h, w = 1040, 1680
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    black = (0, 0, 0)
    t = 10
    ht = t // 2

    # Outer walls: x in [120, 1560], y in [120, 920]; bottom exterior door gap x in [420, 480] (60 px)
    _fill_rect(img, 120 - ht, 120 - ht, 1560 + ht, 120 + ht, black)
    _fill_rect(img, 120 - ht, 920 - ht, 420, 920 + ht, black)
    _fill_rect(img, 480, 920 - ht, 1560 + ht, 920 + ht, black)
    _fill_rect(img, 120 - ht, 120 - ht, 120 + ht, 920 + ht, black)
    _fill_rect(img, 1560 - ht, 120 - ht, 1560 + ht, 920 + ht, black)
    # Interior partition at x = 840 with a 60 px door gap (y = 480..540)
    _fill_rect(img, 840 - ht, 120 - ht, 840 + ht, 480, black)
    _fill_rect(img, 840 - ht, 540, 840 + ht, 920 + ht, black)

    # Heavy 2-px hatching & dimension lines (enough total 2-px pixel weight to beat 10-px walls under naive argmax)
    for y in range(180, 860, 20):
        _fill_rect(img, 180, y, 780, y + 2, black)    # 34 lines * 600 px = 20,400 linear px
        _fill_rect(img, 900, y, 1500, y + 2, black)   # 34 lines * 600 px = 20,400 linear px
    # Thin 2-px furniture outlines and dimension lines
    for x in (260, 620, 1020, 1380):
        _fill_rect(img, x, 220, x + 2, 760, black)
    _fill_rect(img, 120, 65, 1560, 67, black)  # top dimension line
    _fill_rect(img, 120, 975, 1560, 977, black)  # bottom dimension line

    # Small isolated bold clutter blobs inside rooms (10 x 24 px, well clear of every wall & non-collinear)
    clutter_blobs = [
        (460, 350, 484, 360),   # horizontal 24 x 10 bold bar in left room
        (460, 680, 484, 690),   # horizontal 24 x 10 bold bar in left room
        (1190, 500, 1200, 524), # vertical 10 x 24 bold bar in right room
    ]
    for bx0, by0, bx1, by1 in clutter_blobs:
        _fill_rect(img, bx0, by0, bx1, by1, black)

    # Direct check on raw stroke mask: typical_thickness must lock onto ~10 px (NOT 2 px!).
    st = picture.strokes(img)
    raw_t = walls.typical_thickness(st.mask)
    assert raw_t == pytest.approx(10.0, abs=1.5), raw_t

    plan = convert(img)
    k = _homography_scale(plan)
    assert 8.0 <= plan.thickness / k <= 12.5, (plan.thickness, k)

    # Isolated clutter blobs must be suppressed (no wall polygon covering any blob centre).
    for bx0, by0, bx1, by1 in clutter_blobs:
        cx, cy = _to_straightened(plan, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
        for wall in plan.walls:
            assert not wall.polygon().covers(Point(cx, cy)), ((bx0, by0, bx1, by1), wall)

    _assert_points_in_distinct_closed_rooms(plan, [(320, 520), (1300, 320)])


# --------------------------------------------------------------------------------------------------------------------
# 4. Exterior door (threshold line + quarter-circle swing arc + leaf) vs. exterior glazed window
# --------------------------------------------------------------------------------------------------------------------

def test_exterior_door_with_threshold_and_swing_arc_vs_window():
    """A room with an exterior front door (thin threshold line across the gap + quarter-circle swing arc +
    perpendicular leaf into the room) AND an exterior glazed window classifies the door as 'door' and the
    glazed opening as 'window'."""
    h, w = 1040, 1440
    pil = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(pil)
    black = (0, 0, 0)
    t = 12
    ht = t // 2

    # Single room: x in [120, 1320], y in [120, 920]
    # Top wall has a 120-px exterior glazed window at x = 560..680.
    draw.rectangle([120 - ht, 120 - ht, 560, 120 + ht - 1], fill=black)
    draw.rectangle([680, 120 - ht, 1320 + ht - 1, 120 + ht - 1], fill=black)
    # Parallel glazing lines across the window gap inside the wall band (no swing arc)
    draw.rectangle([560, 117, 680, 118], fill=black)
    draw.rectangle([560, 122, 680, 123], fill=black)

    # Bottom wall has a 72-px exterior front door at x = 560..632.
    draw.rectangle([120 - ht, 920 - ht, 560, 920 + ht - 1], fill=black)
    draw.rectangle([632, 920 - ht, 1320 + ht - 1, 920 + ht - 1], fill=black)
    # Thin threshold line spanning the entire door gap inside the wall band
    draw.rectangle([560, 919, 632, 920], fill=black)

    # Left and right exterior walls
    draw.rectangle([120 - ht, 120 - ht, 120 + ht - 1, 920 + ht - 1], fill=black)
    draw.rectangle([1320 - ht, 120 - ht, 1320 + ht - 1, 920 + ht - 1], fill=black)

    # Door leaf + quarter-circle swing arc centered at left hinge (560, 914) sweeping into the room (-y)
    hinge_x, hinge_y = 560, 920 - ht
    radius = 72
    draw.line([(hinge_x, hinge_y), (hinge_x, hinge_y - radius)], fill=black, width=2)
    draw.arc(
        [hinge_x - radius, hinge_y - radius, hinge_x + radius, hinge_y + radius],
        start=270,
        end=360,
        fill=black,
        width=2,
    )

    rgb = np.asarray(pil, dtype=np.uint8)
    plan = convert(rgb)

    _assert_points_in_distinct_closed_rooms(plan, [(720, 520)])

    doors = [o for o in plan.openings if o.kind == "door"]
    windows = [o for o in plan.openings if o.kind == "window"]
    assert len(doors) == 1, plan.openings
    assert len(windows) == 1, plan.openings
    assert doors[0].exterior is True
    assert windows[0].exterior is True

    # Confirm the bottom opening (threshold + swing arc) is the door and the top opening (glazing) is the window.
    _, top_y = _to_straightened(plan, 620, 120)
    _, bot_y = _to_straightened(plan, 596, 920)
    assert abs(windows[0].y0 - top_y) <= 25.0, (windows[0], top_y)
    assert abs(doors[0].y0 - bot_y) <= 25.0, (doors[0], bot_y)


# --------------------------------------------------------------------------------------------------------------------
# 5. Gapped corners (~1.2 * T) and misaligned collinear T-junction walls
# --------------------------------------------------------------------------------------------------------------------

def test_gapped_corners_and_misaligned_t_junction_close_rooms():
    """A 2-room plan where wall corners have ~1.2 * T gaps and collinear partition walls across a door have
    a 2-px misalignment still aligns, snaps corners closed, finds the door, and closes both rooms."""
    h, w = 1040, 1680
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    black = (0, 0, 0)
    t = 12
    ht = t // 2
    gap = 14  # ~1.17 * T gap between horizontal ends and vertical wall inner faces

    # Outer walls with ~1.2 * T corner gaps on all 4 corners
    # Left vertical wall at x = 120 (inner face x = 126), right vertical wall at x = 1560 (inner face x = 1554)
    _fill_rect(img, 120 - ht, 120 + ht + gap, 120 + ht, 920 - ht - gap, black)
    _fill_rect(img, 1560 - ht, 120 + ht + gap, 1560 + ht, 920 - ht - gap, black)
    # Top horizontal wall at y = 120 (inner face y = 126), bottom horizontal wall at y = 920 (inner face y = 914)
    _fill_rect(img, 120 + ht + gap, 120 - ht, 1560 - ht - gap, 120 + ht, black)
    _fill_rect(img, 120 + ht + gap, 920 - ht, 1560 - ht - gap, 920 + ht, black)

    # Interior partition around x = 840 with T-junction corner gaps (~1.2 * T) AND a 2-px misalignment across
    # the 70-px door gap (top half centered at x = 839, bottom half centered at x = 841)
    _fill_rect(img, 839 - ht, 120 + ht + gap, 839 + ht, 485, black)
    _fill_rect(img, 841 - ht, 555, 841 + ht, 920 - ht - gap, black)

    plan = convert(img)

    # Both partition halves should align cleanly onto a shared axis and detect the door between them.
    part_x, _ = _to_straightened(plan, 840, 520)
    part_walls = [w_ for w_ in plan.walls if not w_.horizontal and abs(w_.x0 - part_x) <= 25.0]
    assert len(part_walls) == 2, part_walls
    assert abs(part_walls[0].x0 - part_walls[1].x0) <= 1.5, part_walls
    assert any(o.kind == "door" and not o.horizontal and abs(o.x0 - part_x) <= 25.0 for o in plan.openings), (
        plan.openings
    )

    _assert_points_in_distinct_closed_rooms(plan, [(480, 520), (1200, 520)])


# --------------------------------------------------------------------------------------------------------------------
# 6. Hairline sub-pixel / 1-px gap sealing in model.rooms_from
# --------------------------------------------------------------------------------------------------------------------

def test_rooms_from_seals_subpixel_jamb_and_corner_gaps():
    """Tiny 0.5-1.0 px gaps at a wall corner or opening jamb must not leak a room to the outside or merge two
    adjacent rooms, while a genuinely open balcony remains unclosed."""
    t = 10.0
    scale = Scale(0.01, 0.01)
    # Two-room box with a 0.9 px gap at the top-right exterior corner AND a 1.0 px gap at the interior door jamb.
    walls_gapped = [
        Wall(0.0, 0.0, 399.1, 0.0, t),     # stops 0.9 px short of right wall inner face (x = 400.0)
        Wall(0.0, 300.0, 405.0, 300.0, t),
        Wall(0.0, 0.0, 0.0, 300.0, t),
        Wall(405.0, 0.0, 405.0, 300.0, t),
        Wall(200.0, 0.0, 200.0, 100.0, t),
        Wall(200.0, 160.0, 200.0, 300.0, t),
    ]
    # Opening has a 1.0 px gap at its top jamb (y=101.0 vs wall end y=100.0) and 0.6 px gap at bottom jamb.
    openings_gapped = [Opening("door", 200.0, 101.0, 200.0, 159.4, t)]

    rooms = rooms_from(walls_gapped, openings_gapped, None, scale)
    assert len(rooms) == 2, [(r.name, r.closed, r.polygon.area) for r in rooms]
    assert all(r.closed for r in rooms)
    areas = sorted(r.polygon.area for r in rooms)
    assert areas[0] == pytest.approx(190.0 * 290.0, rel=0.01)
    assert areas[1] == pytest.approx(195.0 * 290.0, rel=0.01)

    # A genuinely missing exterior wall must still produce an open (closed=False) room when outside is supplied.
    walls_open = [w_ for w_ in walls_gapped if not (not w_.horizontal and w_.x0 == 405.0)]
    outside = np.ones((340, 460), dtype=bool)
    outside[0:305, 0:405] = False
    rooms_open = rooms_from(walls_open, openings_gapped, outside, scale)
    assert len(rooms_open) == 2
    rooms_open.sort(key=lambda r: r.label_point()[0])
    assert rooms_open[0].closed is True
    assert rooms_open[1].closed is False
