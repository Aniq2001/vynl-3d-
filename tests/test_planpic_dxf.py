"""Tests for DXF export of detected and hand-built floor plans (planpic.dxf)."""
from __future__ import annotations

import math
import os
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from ezdxf import recover
from ezdxf.enums import TextEntityAlignment
from shapely.geometry import Point, Polygon

from postterra_sketchmapper import dxf_import
from postterra_sketchmapper.planpic import convert
from postterra_sketchmapper.planpic.dxf import LAYERS, plan_document, write_dxf
from postterra_sketchmapper.planpic.model import Opening, Plan, Scale, Wall, rooms_from

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")


def _hand_plan() -> Plan:
    """Two-room apartment (10 px = 1 m):
    - Left room: 2.0 m x 3.0 m (clear ~1.8 x 2.8 = 5.04 m²)
    - Right room: 5.0 m x 3.0 m (clear ~4.8 x 2.8 = 13.44 m²)
    - Exterior single door on bottom of left room (width 0.9 m)
    - Inner single door on shared wall between left and right rooms (width 0.9 m -> swings into larger right room)
    - Exterior double door on bottom of right room (width 1.6 m -> 2 leaves, 2 arcs)
    - Two exterior windows (one top horizontal, one right vertical)
    """
    # Scale: 100 px per metre (sx = sy = 0.01 m/px)
    # Outer rectangle in px: x in [100, 800] (7 m), y in [100, 400] (3 m), thickness = 20 px (0.20 m)
    # Partition wall at x = 300 (left room x 100..300 = 2 m, right room x 300..800 = 5 m)
    scale = Scale(0.01, 0.01, guessed=False)
    t = 20.0
    walls = [
        # Top exterior wall (split by window at x=450..600)
        Wall(100.0, 100.0, 450.0, 100.0, t, exterior=True),
        Wall(600.0, 100.0, 800.0, 100.0, t, exterior=True),
        # Bottom exterior wall (split by single door x=150..240 and double door x=470..630)
        Wall(100.0, 400.0, 150.0, 400.0, t, exterior=True),
        Wall(240.0, 400.0, 470.0, 400.0, t, exterior=True),
        Wall(630.0, 400.0, 800.0, 400.0, t, exterior=True),
        # Left exterior wall
        Wall(100.0, 100.0, 100.0, 400.0, t, exterior=True),
        # Right exterior wall (split by vertical window y=180..320)
        Wall(800.0, 100.0, 800.0, 180.0, t, exterior=True),
        Wall(800.0, 320.0, 800.0, 400.0, t, exterior=True),
        # Inner partition wall at x = 300 (split by inner door y=200..290)
        Wall(300.0, 100.0, 300.0, 200.0, t, exterior=False),
        Wall(300.0, 290.0, 300.0, 400.0, t, exterior=False),
    ]
    openings = [
        Opening("door", 150.0, 400.0, 240.0, 400.0, t, exterior=True),     # 0.9 m exterior single door
        Opening("door", 470.0, 400.0, 630.0, 400.0, t, exterior=True),     # 1.6 m exterior double door
        Opening("door", 300.0, 200.0, 300.0, 290.0, t, exterior=False),    # 0.9 m inner single door
        Opening("window", 450.0, 100.0, 600.0, 100.0, t, exterior=True),   # 1.5 m top horizontal window
        Opening("window", 800.0, 180.0, 800.0, 320.0, t, exterior=True),   # 1.4 m right vertical window
    ]
    outside = np.ones((500, 900), dtype=bool)
    outside[100:400, 100:800] = False
    rooms = rooms_from(walls, openings, outside, scale)
    return Plan(
        walls=walls,
        openings=openings,
        rooms=rooms,
        scale=scale,
        thickness=t,
        origin_px=(90.0, 410.0),
        outside=outside,
    )


def _double_door_count(plan: Plan) -> int:
    count = 0
    for op in plan.openings:
        if op.kind != "door":
            continue
        p0 = plan.to_metres(op.x0, op.y0)
        p1 = plan.to_metres(op.x1, op.y1)
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1.2:
            count += 1
    return count


def _check_layers_and_counts(plan: Plan, path: Path) -> None:
    out = write_dxf(plan, path)
    assert out == path
    assert path.is_file()

    doc = ezdxf.readfile(str(path))
    for name, color in LAYERS.items():
        assert name in doc.layers, f"Missing layer {name}"
        assert doc.layers.get(name).dxf.color == color
    assert doc.layers.get("WALLS").dxf.lineweight == 50
    assert doc.layers.get("WALL-AXES").dxf.linetype.upper() == "CENTER"

    msp = doc.modelspace()
    by_layer: dict[str, list] = {name: [] for name in LAYERS}
    for e in msp:
        lay = e.dxf.layer
        assert lay in by_layer, f"Unexpected layer {lay}"
        by_layer[lay].append(e)

    # WALL-AXES: one LINE per wall
    axes_lines = [e for e in by_layer["WALL-AXES"] if e.dxftype() == "LINE"]
    assert len(axes_lines) == len(plan.walls)

    # DOORS: one LINE + one ARC per leaf (+1 each per double door > 1.2 m)
    doors = [o for o in plan.openings if o.kind == "door"]
    expected_leaves = len(doors) + _double_door_count(plan)
    door_arcs = [e for e in by_layer["DOORS"] if e.dxftype() == "ARC"]
    door_lines = [e for e in by_layer["DOORS"] if e.dxftype() == "LINE"]
    assert len(door_arcs) == expected_leaves
    assert len(door_lines) == expected_leaves

    # WINDOWS: 5 LINEs per window (3 parallel + 2 jambs)
    windows = [o for o in plan.openings if o.kind == "window"]
    win_lines = [e for e in by_layer["WINDOWS"] if e.dxftype() == "LINE"]
    assert len(win_lines) == 5 * len(windows)

    # ROOMS: one closed LWPOLYLINE per room
    room_polys = [e for e in by_layer["ROOMS"] if e.dxftype() == "LWPOLYLINE"]
    assert len(room_polys) == len(plan.rooms)
    assert all(e.closed for e in room_polys)

    # TEXT: 2 TEXT entities per room
    texts = [e for e in by_layer["TEXT"] if e.dxftype() == "TEXT"]
    assert len(texts) == 2 * len(plan.rooms)

    # WALLS: closed LWPOLYLINEs + SOLID hatch (even-odd)
    wall_polys = [e for e in by_layer["WALLS"] if e.dxftype() == "LWPOLYLINE"]
    wall_hatches = [e for e in by_layer["WALLS"] if e.dxftype() == "HATCH"]
    assert len(wall_polys) >= 1
    assert all(e.closed for e in wall_polys)
    assert len(wall_hatches) == 1
    assert wall_hatches[0].dxf.solid_fill == 1
    assert wall_hatches[0].dxf.hatch_style == 0


def test_round_trip_layers_and_counts(tmp_path):
    hand = _hand_plan()
    assert len(hand.rooms) == 2
    assert _double_door_count(hand) == 1
    _check_layers_and_counts(hand, tmp_path / "hand.dxf")

    line_plan = convert(os.path.join(DATA, "line_apartment.png"))
    _check_layers_and_counts(line_plan, tmp_path / "line.dxf")

    render_plan = convert(os.path.join(DATA, "render_apartment.png"))
    _check_layers_and_counts(render_plan, tmp_path / "render.dxf")


@pytest.mark.parametrize("fixture", ["hand", "line_apartment.png", "render_apartment.png"])
def test_units_and_audit(tmp_path, fixture):
    plan = _hand_plan() if fixture == "hand" else convert(os.path.join(DATA, fixture))
    doc = plan_document(plan)
    assert doc.header["$INSUNITS"] == 6
    assert doc.header["$MEASUREMENT"] == 1
    assert doc.styles.get("Standard").dxf.font.lower() == "arial.ttf"

    aud = doc.audit()
    assert not aud.errors, [str(e) for e in aud.errors]

    out = write_dxf(plan, tmp_path / f"{fixture}.dxf")
    rec_doc, rec_aud = recover.readfile(str(out))
    assert not rec_aud.errors, [str(e) for e in rec_aud.errors]
    assert not rec_aud.fixes, [str(f) for f in rec_aud.fixes]
    assert rec_doc.header["$INSUNITS"] == 6
    assert rec_doc.header["$MEASUREMENT"] == 1

    vports = list(rec_doc.viewports.get_config("*Active"))
    assert len(vports) >= 1
    assert vports[0].dxf.height > 0


def test_room_area_text(tmp_path):
    for name, plan in [
        ("hand", _hand_plan()),
        ("line", convert(os.path.join(DATA, "line_apartment.png"))),
    ]:
        out = write_dxf(plan, tmp_path / f"{name}.dxf")
        doc = ezdxf.readfile(str(out))
        msp = doc.modelspace()

        room_polys = [
            Polygon([(p[0], p[1]) for p in e.get_points("xy")])
            for e in msp.query('LWPOLYLINE[layer=="ROOMS"]')
        ]
        texts = list(msp.query('TEXT[layer=="TEXT"]'))
        assert len(texts) == 2 * len(plan.rooms)

        name_texts = [t for t in texts if not t.dxf.text.endswith(" m²")]
        area_texts = [t for t in texts if t.dxf.text.endswith(" m²")]
        assert len(name_texts) == len(plan.rooms)
        assert len(area_texts) == len(plan.rooms)

        for t in area_texts:
            align, pt, _ = t.get_placement()
            assert align == TextEntityAlignment.MIDDLE_CENTER
            assert math.isclose(t.dxf.height, 0.18, abs_tol=1e-6)
            assert any(poly.covers(Point(pt.x, pt.y)) for poly in room_polys), (t.dxf.text, pt)

        for t in name_texts:
            align, pt, _ = t.get_placement()
            assert align == TextEntityAlignment.MIDDLE_CENTER
            assert math.isclose(t.dxf.height, 0.25, abs_tol=1e-6)

        # Every room's expected formatted area appears and lies strictly below its name text.
        expected_areas = sorted(f"{plan.room_area_m2(r):.2f} m²" for r in plan.rooms)
        actual_areas = sorted(t.dxf.text for t in area_texts)
        assert actual_areas == expected_areas

        for room in plan.rooms:
            nt = [t for t in name_texts if t.dxf.text == room.name]
            assert len(nt) == 1
            _, npt, _ = nt[0].get_placement()
            # Matching area text shares x and sits below name text (smaller y in DXF y-up).
            at = [t for t in area_texts if abs(t.get_placement()[1].x - npt.x) < 1e-6]
            assert len(at) >= 1
            assert any(t.get_placement()[1].y < npt.y and t.dxf.text == f"{plan.room_area_m2(room):.2f} m²" for t in at)


def test_non_ascii_room_names_round_trip(tmp_path):
    plan = _hand_plan()
    plan.rename(plan.rooms[0], "Bilik Tidur 1")
    plan.rename(plan.rooms[1], "客厅")

    out = write_dxf(plan, tmp_path / "unicode.dxf")
    doc = ezdxf.readfile(str(out))
    names = {t.dxf.text for t in doc.modelspace().query('TEXT[layer=="TEXT"]')}
    assert "Bilik Tidur 1" in names
    assert "客厅" in names


def test_app_reader_reads_it(tmp_path):
    for name, plan in [
        ("line", convert(os.path.join(DATA, "line_apartment.png"))),
        ("render", convert(os.path.join(DATA, "render_apartment.png"))),
    ]:
        out = write_dxf(plan, tmp_path / f"{name}.dxf")
        drawing = dxf_import.read_dxf(out)
        assert drawing.unit_scale == pytest.approx(1.0)
        for lay in ("WALLS", "WALL-AXES", "DOORS", "WINDOWS", "ROOMS"):
            assert lay in drawing.layers, f"Layer {lay} missing in dxf_import for {name}"
        assert drawing.layers["ROOMS"].shapes == len(plan.rooms)
        fps = dxf_import.footprints(drawing, layers=["ROOMS"], unit_scale=drawing.unit_scale, min_area=0.5)
        assert len(fps) == len(plan.rooms)


def test_door_swing_direction(tmp_path):
    plan = _hand_plan()
    doc = plan_document(plan)
    msp = doc.modelspace()

    left_room = min(plan.rooms, key=lambda r: plan.room_area_m2(r))
    right_room = max(plan.rooms, key=lambda r: plan.room_area_m2(r))
    left_poly = Polygon([plan.to_metres(x, y) for x, y in left_room.polygon.exterior.coords])
    right_poly = Polygon([plan.to_metres(x, y) for x, y in right_room.polygon.exterior.coords])

    door_lines = list(msp.query('LINE[layer=="DOORS"]'))
    door_arcs = list(msp.query('ARC[layer=="DOORS"]'))
    # 1 single exterior (left), 1 double exterior (right -> 2 leaves), 1 inner (partition -> into larger right room)
    assert len(door_lines) == 4
    assert len(door_arcs) == 4

    # Check every arc is a 90-degree sweep and every leaf swings into its target room.
    for arc in door_arcs:
        sweep = (arc.dxf.end_angle - arc.dxf.start_angle) % 360.0
        assert sweep == pytest.approx(90.0, abs=1e-6)
        mid_rad = math.radians(arc.dxf.start_angle + 45.0)
        cx, cy = arc.dxf.center.x, arc.dxf.center.y
        r = arc.dxf.radius
        mid_pt = Point(cx + 0.5 * r * math.cos(mid_rad), cy + 0.5 * r * math.sin(mid_rad))
        assert left_poly.covers(mid_pt) or right_poly.covers(mid_pt), (cx, cy, mid_pt)

    # Specifically verify the inner door (hinge near x_m of partition wall = (300 - 90) * 0.01 = 2.1)
    # swings right (+x) into the larger right room.
    part_x = plan.to_metres(300.0, 200.0)[0]
    inner_lines = [ln for ln in door_lines if abs(ln.dxf.start.x - part_x) < 0.25]
    assert len(inner_lines) == 1
    assert inner_lines[0].dxf.end.x > inner_lines[0].dxf.start.x
    assert right_poly.covers(Point(inner_lines[0].dxf.end.x, inner_lines[0].dxf.end.y))

    # Verify double door leaves have radius = 0.8 m (half of 1.6 m opening).
    double_arcs = [a for a in door_arcs if abs(a.dxf.radius - 0.8) < 1e-6]
    assert len(double_arcs) == 2


def test_door_swings_all_four_directions(tmp_path):
    """Doors on all four sides of a room swing inward (+y, -y, +x, -x) with valid 90-degree arcs."""
    scale = Scale(0.01, 0.01, guessed=False)
    t = 20.0
    walls = [
        # Top wall (door swings -y in DXF = +y in px)
        Wall(100.0, 100.0, 200.0, 100.0, t, exterior=True),
        Wall(290.0, 100.0, 500.0, 100.0, t, exterior=True),
        # Bottom wall (door swings +y in DXF = -y in px)
        Wall(100.0, 500.0, 200.0, 500.0, t, exterior=True),
        Wall(290.0, 500.0, 500.0, 500.0, t, exterior=True),
        # Left wall (door swings +x in DXF)
        Wall(100.0, 100.0, 100.0, 200.0, t, exterior=True),
        Wall(100.0, 290.0, 100.0, 500.0, t, exterior=True),
        # Right wall (door swings -x in DXF)
        Wall(500.0, 100.0, 500.0, 200.0, t, exterior=True),
        Wall(500.0, 290.0, 500.0, 500.0, t, exterior=True),
    ]
    openings = [
        Opening("door", 200.0, 100.0, 290.0, 100.0, t, exterior=True),
        Opening("door", 200.0, 500.0, 290.0, 500.0, t, exterior=True),
        Opening("door", 100.0, 200.0, 100.0, 290.0, t, exterior=True),
        Opening("door", 500.0, 200.0, 500.0, 290.0, t, exterior=True),
    ]
    outside = np.ones((600, 600), dtype=bool)
    outside[100:500, 100:500] = False
    rooms = rooms_from(walls, openings, outside, scale)
    plan = Plan(walls=walls, openings=openings, rooms=rooms, scale=scale, thickness=t, origin_px=(90.0, 510.0), outside=outside)

    out = write_dxf(plan, tmp_path / "four_doors.dxf")
    doc, aud = recover.readfile(str(out))
    assert not aud.errors
    assert not aud.fixes

    room_poly = Polygon([plan.to_metres(x, y) for x, y in rooms[0].polygon.exterior.coords])
    msp = doc.modelspace()
    lines = list(msp.query('LINE[layer=="DOORS"]'))
    arcs = list(msp.query('ARC[layer=="DOORS"]'))
    assert len(lines) == 4
    assert len(arcs) == 4

    dirs = set()
    for ln in lines:
        dx = round(ln.dxf.end.x - ln.dxf.start.x, 3)
        dy = round(ln.dxf.end.y - ln.dxf.start.y, 3)
        dirs.add((1 if dx > 0 else (-1 if dx < 0 else 0), 1 if dy > 0 else (-1 if dy < 0 else 0)))
        assert room_poly.covers(Point(ln.dxf.end.x, ln.dxf.end.y))
    assert dirs == {(1, 0), (-1, 0), (0, 1), (0, -1)}


def test_empty_plan_audits_clean(tmp_path):
    plan = Plan(walls=[], openings=[], rooms=[], scale=Scale(0.01, 0.01), thickness=20.0, origin_px=(0.0, 0.0))
    out = write_dxf(plan, tmp_path / "empty.dxf")
    doc, aud = recover.readfile(str(out))
    assert not aud.errors
    assert not aud.fixes
    for name in LAYERS:
        assert name in doc.layers


def test_wall_mass_with_hole_and_hatch(tmp_path):
    """A closed room with no openings produces a wall_mass polygon with a hole; both rings & hatch audit clean."""
    scale = Scale(0.01, 0.01, guessed=False)
    t = 20.0
    walls = [
        Wall(100.0, 100.0, 400.0, 100.0, t, exterior=True),
        Wall(100.0, 400.0, 400.0, 400.0, t, exterior=True),
        Wall(100.0, 100.0, 100.0, 400.0, t, exterior=True),
        Wall(400.0, 100.0, 400.0, 400.0, t, exterior=True),
    ]
    rooms = rooms_from(walls, [], None, scale)
    plan = Plan(walls=walls, openings=[], rooms=rooms, scale=scale, thickness=t, origin_px=(90.0, 410.0))

    out = write_dxf(plan, tmp_path / "hole.dxf")
    doc, aud = recover.readfile(str(out))
    assert not aud.errors
    assert not aud.fixes
    msp = doc.modelspace()
    wall_polys = list(msp.query('LWPOLYLINE[layer=="WALLS"]'))
    assert len(wall_polys) == 2
    hatches = list(msp.query('HATCH[layer=="WALLS"]'))
    assert len(hatches) == 1
    assert len(hatches[0].paths) == 2
    assert hatches[0].dxf.hatch_style == 0
