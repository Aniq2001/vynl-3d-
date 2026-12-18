"""☰ Tools › Measure and make: the report, measuring, round and angle dimensions, the cut list with its plan and the 3D
print check. Numbers are checked against sums done by hand."""
import csv
import io
import math
import zipfile

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import (cut_list as cl, dimensions as dims, model_report as mr, print_check as pc,
                                    round_dims as rd)
from postterra_sketchmapper.csg import box_mesh
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import OLD_COLORS, ModelObject, Project
from postterra_sketchmapper.roofs import RoofSpec

S2 = math.sqrt(2.0)


def _model(prj, size=(1, 1, 1), name="Box", at=(0, 0, 0), turn=None, scale=1.0, color=(200, 100, 50), flaw=None,
           pieces=((0, 0, 0),)):
    parts = []
    for k, o in enumerate(pieces):
        V, F = box_mesh(o, np.add(o, size))[:2]
        V, F = np.asarray(V, float), np.asarray(F, np.int64)
        if flaw == "open":
            F = F[2:]
        parts.append(MeshPart(vertices=V, faces=F, color=color, name=f"p{k}"))
    M = np.eye(4)
    M[:3, :3] = (np.eye(3) if turn is None else turn) * scale
    M[:3, 3] = at
    m = ModelObject(id=prj._next_model_id(), name=prj._unique_model_name(name), parts=parts, matrix=M)
    prj.models.append(m)
    return m


def _turned(seed=3):
    q, _r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q if np.linalg.det(q) > 0 else -q


def _court(prj):
    """10 x 8 x 3 m with a 2 x 2 m courtyard."""
    return prj.add_building(Polygon(box(0, 0, 10, 8).exterior, [box(3, 3, 5, 5).exterior]), 3)


# ================================================================== measuring
def test_a_flat_building_with_a_courtyard():
    prj = Project()
    m = mr.measure_building(prj, _court(prj))
    assert (m.floor, m.roof) == pytest.approx((76, 76))
    assert m.wall == pytest.approx(36 * 3 + 8 * 3)
    assert m.volume == pytest.approx(76 * 3) and m.closed
    assert m.surface == pytest.approx(76 * 2 + 132)
    assert m.size == pytest.approx((10, 8, 3))


def test_a_gable_roof_piece_counts_along_its_slope_and_not_the_walls_top_under_it():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 8), 3)
    prj.set_roof(b.id, RoofSpec("gable", pitch=30, overhang=0.4))
    m = mr.measure_building(prj, prj.building(b.id))
    assert m.floor == pytest.approx(80)
    assert m.roof == pytest.approx(10.8 * 8.8 / math.cos(math.radians(30)))  # the eaves too, once
    roof = prj.building(b.id).roof.solid.volume()
    assert m.volume == pytest.approx(240 + roof) and roof > 0
    assert m.wall > 108  # the gable triangles


def test_a_hip_roof_and_a_flat_roof_with_a_parapet():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 8), 3)
    prj.set_roof(b.id, RoofSpec("hip", pitch=45, overhang=0))
    c = prj.add_building(box(20, 0, 30, 8), 3)
    prj.set_roof(c.id, RoofSpec("flat", parapet=0.5))
    assert mr.measure_building(prj, prj.building(b.id)).roof == pytest.approx(80 * S2)
    assert mr.measure_building(prj, prj.building(c.id)).roof == pytest.approx(80)


def test_a_shaped_solid_with_a_window_pushed_in():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 8), 3)
    s0 = mr.measure_building(prj, b)
    from postterra_sketchmapper.roofs import whole

    s = whole(b)
    f = next(i for i in range(len(s.faces)) if s.normal(i)[1] < -0.9)
    s = s.draw_on_face(f, [(2, 0, 1), (4, 0, 1), (4, 0, 2), (2, 0, 2)])
    g = s.face_at((3, 0, 1.5), (0, -1, 0))
    b.solid = s.push_pull(g, -0.2)
    m = mr.measure_building(prj, b)
    assert m.volume == pytest.approx(240 - 2 * 1 * 0.2)
    assert m.roof == pytest.approx(80), "the window's sill is no roof"
    assert m.floor == s0.floor
    assert m.wall == pytest.approx(108 + 2 * 1 * 0.2)  # the back of the recess for the hole, and its two upright sides


def test_a_component_window_takes_its_hole_off_the_wall():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 8), 3)
    w = _model(prj, (2, 0.1, 1), "Window", at=(3, -0.05, 1))
    axes = np.eye(4)
    axes[:3, 3] = (3, 0, 1)
    prj.make_component((), [w.id], "Window", glue="vertical", cut_opening=True, axes=axes)
    openings = prj.component_openings()
    assert openings, "the component cuts no opening: the test is wrong"
    m = mr.measure_building(prj, b, openings)
    assert m.wall == pytest.approx(108 - 2)


def test_a_turned_and_scaled_model_keeps_its_own_size():
    prj = Project()
    m = _model(prj, (2, 1, 0.5), turn=_turned(), scale=2.0, at=(5, 6, 7))
    r = mr.measure_model(prj, m)
    assert r.size == pytest.approx((4, 2, 1))
    assert r.volume == pytest.approx(8) and r.surface == pytest.approx(2 * (8 + 4 + 2))
    assert (r.floor, r.wall, r.roof) == (None, None, None)
    mirrored = _model(prj, (2, 1, 0.5), turn=np.diag([-1.0, 1, 1]))
    assert mr.measure_model(prj, mirrored).volume == pytest.approx(1)


def test_an_open_model_has_no_volume():
    prj = Project()
    r = mr.measure_model(prj, _model(prj, flaw="open"))
    assert not r.closed and r.volume is None
    t = mr.add_up([r])
    assert t["volume"] is None and t["open"] == ["Box"]


def test_the_area_of_one_face():
    prj = Project()
    b = _court(prj)
    m = _model(prj, (2, 1, 0.5), at=(20, 0, 0))
    assert mr.face_area(prj, "building", b.id, (1, 1, 3), (0, 0, 1)) == pytest.approx(76)
    assert mr.face_area(prj, "building", b.id, (1, 0, 1), (0, -1, 0)) == pytest.approx(30)
    assert mr.face_area(prj, "model", m.id, (21, 0.2, 0.5), (0, 0, 1)) == pytest.approx(2)
    assert mr.face_area(prj, "model", m.id, (40, 0, 0), (0, 0, 1)) is None
    assert mr.face_area(prj, "model", 99, (0, 0, 0), (0, 0, 1)) is None


# ================================================================== the report
def _report_project():
    prj = Project()
    prj.add_layer("Homes")
    a = prj.add_building(box(0, 0, 10, 8), 3)
    a.name, a.layer = "House", "Homes"
    b = prj.add_building(box(20, 0, 30, 8), 3)
    b.name = "House"
    _model(prj, (2, 1, 0.5), "Bench", at=(40, 0, 0))
    d, g = prj.make_component((), [prj.models[0].id], "Bench")
    d.attributes = {"price": "RM 1,250.50"}
    M = np.array(g.matrix)
    M[:3, :3] = M[:3, :3] @ _turned()
    M[:3, 3] += (5, 0, 2)
    prj.place_component("Bench", M)
    return prj


def test_the_report_by_name_counts_component_copies_once_each():
    prj = _report_project()
    rows = {r.name: r for r in mr.build_report(prj, "name")}
    assert set(rows) == {"Bench", "House"}
    h, b = rows["House"], rows["Bench"]
    assert (h.count, h.floor, h.wall, h.roof, h.volume) == pytest.approx((2, 160, 216, 160, 480))
    assert b.count == 2 and b.volume == pytest.approx(2) and b.surface == pytest.approx(14)
    assert b.size == pytest.approx((2, 1, 0.5)), "the turned copy must have the same size"
    assert b.price == 1250.5 and b.floor is None
    assert mr.cost(b) == pytest.approx(2501)
    assert mr.cost(h) is None
    h.price = 10
    assert mr.cost(h, "floor") == pytest.approx(1600)
    assert mr.cost(b, "floor") is None  # a bench has no floor area: no cost, not 0


@pytest.mark.parametrize("by, names", [("tag", {"Homes", "Untagged"}), ("kind", {"Building", "Model"}),
                                       ("storey", {"No storey"})])
def test_the_report_by_other_groups_adds_up_the_same(by, names):
    rows = mr.build_report(_report_project(), by)
    assert {r.name for r in rows} == names
    assert sum(r.floor or 0 for r in rows) == pytest.approx(160)
    assert sum(r.volume for r in rows) == pytest.approx(482)
    assert sum(r.count for r in rows) == 4


def test_the_report_by_storey():
    prj = Project()
    g = prj.add_storey("Ground", 3.0)
    u = prj.add_storey("Upper", 3.0)
    prj.add_building(box(0, 0, 10, 8), 3, base_z=0, storey_id=g.id)
    prj.add_building(box(0, 0, 5, 8), 3, base_z=3, storey_id=u.id)
    _model(prj, at=(1, 1, 3.5), name="Table")
    rows = mr.build_report(prj, "storey")
    assert [(r.name, r.count) for r in rows] == [("Ground", 1), ("Upper", 2)]


def test_the_report_by_material_splits_walls_and_roof():
    prj = Project()
    prj.add_building(box(0, 0, 10, 8), 3)
    _model(prj, color=(1, 2, 3))
    rows = {r.name: r for r in mr.build_report(prj, "material")}
    from postterra_sketchmapper.outlines import ROOF, WALL

    assert rows[mr.colour_label(prj.colors[WALL])].wall == pytest.approx(108)
    assert rows[mr.colour_label(prj.colors[ROOF])].roof == pytest.approx(80)
    one = rows["Colour #010203"]
    assert one.surface == pytest.approx(6) and one.volume == pytest.approx(1) and one.floor is None


def test_copies_of_a_model_are_one_line():
    prj = Project()
    m = _model(prj, name="Chair")
    prj.copy_items((), [m.id], 5, 0)
    prj.copy_items((), [m.id], 10, 0)
    rows = mr.build_report(prj)
    assert [(r.name, r.count) for r in rows] == [("Chair", 3)]
    prj.scale_items((), [m.id], 2.0)
    assert mr.build_report(prj)[0].size is None  # different sizes


def test_numbered_models_go_with_the_first_only_at_the_same_size():
    prj = Project()
    for size in ((1, 2, 3), (1, 2, 3), (4, 2, 3)):
        _model(prj, size, "Shelf")
    _model(prj, name="Unit 7")
    assert [(r.name, r.count) for r in mr.build_report(prj)] == [("Shelf", 2), ("Shelf 3", 1), ("Unit 7", 1)]


def test_an_empty_project_and_hidden_things():
    prj = Project()
    for by, _label in mr.GROUPINGS:
        assert mr.build_report(prj, by) == []
    head, body, total = mr.report_table([])
    assert body == [] and len(total) == len(head)
    prj.add_layer("Off")
    prj.add_building(box(0, 0, 1, 1), 1).layer = "Off"
    next(lay for lay in prj.layers if lay.name == "Off").visible = False
    assert mr.build_report(prj) == []
    with pytest.raises(ValueError):
        mr.build_report(prj, "colour of the sky")


def test_the_csv_is_safe_and_reads_back():
    rows = [mr.Row("=HYPERLINK(\"x\")", 2, 1234.5), mr.Row(" +1", 1), mr.Row("-a, \"b\"", 1), mr.Row("@x", 1),
            mr.Row("Höuse 屋", 1)]
    head, body, total = mr.report_table(rows)
    data = mr.table_csv([head, *body, total])
    assert data.startswith(b"\xef\xbb\xbf")
    back = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    assert len(back) == 7 and all(len(r) == len(head) for r in back)
    assert [r[0] for r in back[1:6]] == ["'=HYPERLINK(\"x\")", "' +1", "'-a, \"b\"", "'@x", "Höuse 屋"]
    assert back[1][2] == "1234.500" and back[2][2] == ""
    assert not any(c.lstrip()[:1] in "=+-@" for r in back for c in r if c)
    assert "\t" not in mr.table_text([["a\tb\nc"]]) and mr.table_text([["=1", 2]]) == "'=1\t2"


def test_feet_and_prices():
    r = mr.Row("a", 2, floor=92.90304, volume=0.028316846592, price=3)
    assert mr.cost(r, "floor", "ft") == pytest.approx(3000)
    assert mr.cost(r, "volume", "ft_in") == pytest.approx(3)
    assert mr.cost(r, "floor", "mm") == pytest.approx(3 * 92.90304)
    assert [mr.parse_price(t) for t in ("12.50", "RM 1,000", "", "abc", None)] == [12.5, 1000, None, None, None]


# ================================================================== round and angle dimensions
def _ring(poly, z=0.0):
    c = np.asarray(poly.exterior.coords)[:-1]
    return np.column_stack([c, np.full(len(c), z)])


def test_round_edges_are_found_and_straight_ones_are_not():
    def radii(poly):
        return sorted(round(rd.fit_circle(P)[1], 6) for P, _w in rd.arcs_of_ring(_ring(poly)))

    assert radii(Point(2, 3).buffer(5)) == [5]
    assert radii(box(0, 0, 10, 6).buffer(-1).buffer(1, quad_segs=8)) == [1, 1, 1, 1]
    assert radii(Point(0, 0).buffer(5).intersection(box(0, -9, 9, 9))) == [5]
    assert radii(box(0, 0, 20, 20).difference(Point(0, 0).buffer(6))) == [6]  # a round bite
    for straight in (box(0, 0, 10, 6), box(0, 0, 10, 6).buffer(-1).buffer(1, quad_segs=1),
                     Polygon([(0, 0), (5, 0), (5, 2), (2, 2), (2, 5), (0, 5)]), Polygon([(0, 0), (5, 0), (2, 4)])):
        assert radii(straight) == []


def test_a_round_outline_from_a_scan_is_fitted():
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = 10 + np.random.default_rng(0).normal(0, 0.15, 24)
    c = rd.round_edge_at([np.column_stack([r * np.cos(a), r * np.sin(a), a * 0])], (10, 0, 0))
    assert c["radius"] == pytest.approx(10, abs=0.1) and c["whole"] and 0.01 < c["miss"] < 0.6


def test_far_from_the_origin_a_circle_is_still_exact():
    c = rd.round_edge_at([_ring(Point(5e5, 4e6).buffer(3), 12)], (5e5 + 3, 4e6, 12))
    assert c["radius"] == pytest.approx(3, abs=1e-6) and np.allclose(c["centre"], (5e5, 4e6, 12), atol=1e-6)


def _round_house():
    prj = Project()
    b = prj.add_building(Point(5, 5).buffer(3, quad_segs=8), 4, base_z=0)
    c = rd.round_edge_at(rd.rings_of(prj, "building", b.id), (8, 5, 4))
    rd.add(prj, rd.make_radius(c, (8, 5, 4), ["b", b.id]))
    rd.add(prj, rd.make_diameter(c, (5, 8, 4), ["b", b.id]))
    rd.add(prj, rd.make_angle((5, 5, 4), (8, 5, 4), (5, 8, 4), ["b", b.id]))
    return prj, b


def test_texts_and_how_they_are_drawn():
    prj, _b = _round_house()
    assert [dims.dimension_text(d) for d in prj.dimensions] == ["R 3.00 m", "Ø 6.00 m", "90.0°"]
    pts, segs = dims.dimension_geometry(prj.dimensions[2])
    assert segs.max() < len(pts) and np.isfinite(pts).all()
    assert np.allclose(dims.label_point(prj.dimensions[2]), np.array([5, 5, 4]) + 1.5 * np.array([S2 / 2, S2 / 2, 0]))
    prj.set_dimension_text(2, "about <>")
    assert dims.dimension_text(prj.dimensions[2]) == "about 90.0°"
    straight = dims.make_dimension((0, 0, 0), (2, 0, 0), (0, 1, 0))
    assert dims.copy_dimension(straight) == straight and dims.dimension_text(straight) == "2.00 m"


def test_undo_delete_and_the_project_file(tmp_path):
    prj, b = _round_house()
    prj.undo()
    assert len(prj.dimensions) == 2
    prj.redo()
    assert dims.dimension_text(prj.dimensions[2]) == "90.0°"
    prj.save(tmp_path / "round.ptsm")
    back = Project.open(tmp_path / "round.ptsm")
    assert back.dimensions == prj.dimensions
    prj.remove_dimension(2)
    assert len(prj.dimensions) == 2
    prj.undo()
    assert prj.dimensions[2]["kind"] == "angle"
    prj.remove_items([b.id], [])
    assert prj.dimensions == []


def test_they_go_with_the_building():
    prj, b = _round_house()
    prj.move_items([b.id], [], 10, 0, 1)
    assert np.allclose(prj.dimensions[0]["a"], (15, 5, 5)) and np.allclose(prj.dimensions[2]["c"], (15, 5, 5))
    prj.rotate_items([b.id], [], 90)
    assert [dims.dimension_text(d) for d in prj.dimensions] == ["R 3.00 m", "Ø 6.00 m", "90.0°"]
    assert np.allclose(np.subtract(prj.dimensions[0]["b"], prj.dimensions[0]["a"]), (0, 3, 0), atol=1e-6)
    prj.scale_items([b.id], [], 2.0)
    assert [dims.dimension_text(d) for d in prj.dimensions] == ["R 6.00 m", "Ø 12.00 m", "90.0°"]


def test_they_follow_a_new_height():
    prj, b = _round_house()
    prj.set_building_height(b.id, 7)
    r, o, _a = prj.dimensions
    assert r["a"][2] == pytest.approx(7) and r["b"][2] == pytest.approx(7) and o["a"][2] == pytest.approx(7)
    assert (r["kind"], o["kind"]) == ("radius", "diameter")
    assert [dims.dimension_text(d) for d in prj.dimensions[:2]] == ["R 3.00 m", "Ø 6.00 m"]
    prj.undo()
    assert prj.dimensions[0]["a"][2] == pytest.approx(4)


def test_an_angle_follows_a_wall_that_moves():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3, base_z=0)
    d = rd.make_angle((0, 0, 3), (4, 4, 3), (4, 0, 3), rd.angle_owner(prj, (0, 0, 3), (4, 4, 3), (4, 0, 3)))
    assert d["owner"] == ["b", b.id]
    rd.add(prj, d)
    assert dims.dimension_text(prj.dimensions[0]) == "45.0°"
    prj.push_pull_face(b.id, (4, 2, 1.5), (1, 0, 0), 4.0)
    assert dims.dimension_text(prj.dimensions[0]) == f"{math.degrees(math.atan2(4, 8)):.1f}°"


def test_angles_that_make_no_sense_are_refused():
    assert dims.dimension_text(rd.make_angle((0, 0, 0), (1, 0, 0), (-2, 0, 0))) == "180.0°"
    for p, q in (((1, 0, 0), (2, 0, 0)), ((0, 0, 0), (1, 0, 0))):
        with pytest.raises(ValueError):
            rd.make_angle((0, 0, 0), p, q)
    with pytest.raises(ValueError):
        rd.fit_circle([(0, 0, 0), (1, 0, 0), (2, 0, 0)])


def test_the_round_edge_of_a_model():
    import trimesh

    prj = Project()
    t = trimesh.creation.cylinder(radius=0.5, height=2, sections=24)
    m = ModelObject(1, "Post", [MeshPart(np.array(t.vertices), np.array(t.faces))], np.eye(4))
    m.matrix[:3, :3] = _turned()
    prj.models.append(m)
    top = m.matrix[:3, :3] @ np.array([0.5, 0, 1])
    c = rd.round_edge_at(rd.rings_of(prj, "model", 1), top)
    assert c["radius"] == pytest.approx(0.5) and np.allclose(c["centre"], m.matrix[:3, :3] @ np.array([0, 0, 1]))


# ================================================================== the cut list
def test_a_board_has_the_same_size_however_it_is_turned():
    V, F = box_mesh((0, 0, 0), (2.4, 0.09, 0.045))[:2]
    for seed in range(20):
        assert cl.box_size(np.asarray(V) @ _turned(seed).T + 1000, F) == pytest.approx((2.4, 0.09, 0.045), abs=1e-6)
    assert cl.box_size(np.zeros((0, 3))) == (0, 0, 0)


def test_equal_boards_are_counted_together_by_material():
    prj = Project()
    for k in range(3):
        _model(prj, (2.4, 0.09, 0.045), "Stud", at=(0, k, 0), turn=_turned(k))
    _model(prj, (1.2, 0.045, 0.045), "Stud", at=(0, 5, 0), scale=2.0)  # 2400 x 90 x 90
    _model(prj, (2.4, 0.09, 0.045), "Plate", color=(1, 1, 1))
    parts = cl.parts_of(prj, [], [m.id for m in prj.models])
    got = sorted((p.count, p.length, p.width, p.thickness) for p in parts)
    assert got == [(1, 2400, 90, 45), (1, 2400, 90, 90), (3, 2400, 90, 45)]


def test_a_frame_is_split_into_its_members_and_a_building_is_one_part():
    prj = Project()
    f = _model(prj, (0.6, 0.4, 0.018), "Shelf", pieces=[(0, 0, z) for z in (0, 0.5, 1.0)])
    assert [(p.count, p.length) for p in cl.parts_of(prj, [], [f.id])] == [(3, 600)]
    one = cl.parts_of(prj, [], [f.id], split=False)
    assert [(p.count, p.length, p.width, p.plain) for p in one] == [(1, 1018, 600, False)]
    b = prj.add_building(box(0, 0, 2, 1), 0.02, base_z=0)
    assert [(p.length, p.width, p.thickness) for p in cl.parts_of(prj, [b.id], [])] == [(2000, 1000, 20)]
    assert cl.parts_of(prj, [], []) == []


def _proven(plan, parts):
    """No part over another (the kerf kept between them), none off its sheet, none lost."""
    count = {}
    for s in plan.sheets:
        assert s.placed
        for p in s.placed:
            assert p.x >= 0 and p.y >= 0
            assert p.x + p.length <= s.length + 1e-6 and p.y + p.width <= s.width + 1e-6
            part = parts[p.part]
            assert (part.material, round(part.thickness, 1)) == (s.material, round(s.thickness, 1))
            size = (part.width, part.length) if p.turned else (part.length, part.width)
            assert (p.length, p.width) == pytest.approx(size, abs=0.006)
            assert not p.turned or plan.turn
            count[p.part] = count.get(p.part, 0) + 1
        for i, p in enumerate(s.placed):
            for q in s.placed[:i]:
                gap = max(p.x - q.x - q.length, q.x - p.x - p.length, p.y - q.y - q.width, q.y - p.y - p.width)
                assert gap >= plan.kerf - 1e-6, (p, q)
        assert -1e-9 <= s.waste < 1
    for i, n in plan.too_big:
        count[i] = count.get(i, 0) + n
    assert count == {i: p.count for i, p in enumerate(parts) if p.count}


def test_the_plan_never_overlaps_leaves_the_sheet_or_loses_a_part():
    rng = np.random.default_rng(7)
    for k in range(400):
        parts = []
        for _ in range(int(rng.integers(1, 14))):
            w, l = np.sort(rng.uniform(5, rng.choice([300, 1500, 2600]), 2))
            parts.append(cl.Part("p", float(l), float(w), float(rng.choice([12, 18])), str(rng.choice(["a", "b"])),
                                 int(rng.integers(0, 7))))
        L, W = float(rng.uniform(300, 3000)), float(rng.uniform(300, 1500))
        plan = cl.cutting_plan(parts, L, None if k % 5 == 0 else W, float(rng.choice([0, 1.6, 3, 3.175, 10])),
                               bool(k % 2))
        _proven(plan, parts)


def test_exact_fits_kerf_and_grain():
    twelve = [cl.Part("p", 610, 305, 18, "ply", 16)]
    assert len(cl.cutting_plan(twelve, 2440, 1220, 0).sheets) == 1  # 4 x 4, to the millimetre
    assert cl.cutting_plan(twelve, 2440, 1220, 0).waste == pytest.approx(0)
    assert len(cl.cutting_plan(twelve, 2440, 1220, 3).sheets) == 2  # the saw takes its share
    tall = [cl.Part("p", 1200, 300, 18, "ply", 1)]
    assert cl.cutting_plan(tall, 1000, 1220, 3, turn=True).sheets[0].placed[0].turned
    grain = cl.cutting_plan(tall, 1000, 1220, 3, turn=False)
    assert grain.sheets == [] and grain.too_big == [(0, 1)]
    posts = cl.cutting_plan([cl.Part("p", 2400, 90, 45, "pine", 5)], 6000, None, 3)
    assert [len(s.placed) for s in posts.sheets] == [2, 2, 1] and posts.sheets[0].width == 90
    for bad in ((0, 100, 3), (100, -1, 3), (100, 100, -1), (float("nan"), 100, 3)):
        with pytest.raises(ValueError):
            cl.cutting_plan(tall, *bad)
    with pytest.raises(ValueError):
        cl.cutting_plan([cl.Part("p", 10, 10, 1, "x", 10 ** 6)], 1000, 1000)


def test_letters_and_tables():
    assert [cl.part_label(i) for i in (0, 25, 26, 701, 702)] == ["A", "Z", "AA", "ZZ", "AAA"]
    parts = [cl.Part("a", 500, 400, 18, "ply", 3), cl.Part("b", 9000, 400, 18, "ply", 2, plain=False)]
    plan = cl.cutting_plan(parts, 2440, 1220)
    t = cl.plan_table(plan)
    assert len(t) == 1 + 3 + 1 and t[-1][0] == "too big" and len({len(r) for r in t}) == 1
    assert cl.list_table(parts)[2][-1].startswith("not a plain box")


# ================================================================== 3D printing
def _body(V, F):
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    return pc.Body("model", 1, "x", V, F, mr.mesh_closed(V, F))


def test_a_thin_wall_and_its_size():
    b = _body(*box_mesh((0, 0, 0), (10, 0.1, 3))[:2])
    c = pc.check_bodies([b], 100, (220, 220, 250), thin_mm=1.5)
    assert c.size == pytest.approx((100, 1, 30)) and c.fits and not c.ready
    assert c.thinnest == pytest.approx(1) and c.thin_area == pytest.approx(2 * 100 * 30)
    assert c.surface == pytest.approx(6260) and c.volume == pytest.approx(3000)
    c = pc.check_bodies([b], 100, (220, 220, 250), thin_mm=0.9)
    assert c.thinnest is None and c.ready and c.over_area == 0  # what lies on the bed needs no support


def test_a_hollow_box_and_a_sharp_edge():
    V, F = box_mesh((0, 0, 0), (5, 5, 5))[:2]
    W, G = box_mesh((0.1, 0.1, 0.1), (4.9, 4.9, 4.9))[:2]
    b = _body(np.vstack([V, W]), np.vstack([F, np.asarray(G)[:, ::-1] + len(V)]))
    c = pc.check_bodies([b], 100, (220, 220, 250), 1.5)
    assert b.closed and c.thin_area == pytest.approx(c.surface) and c.thinnest == pytest.approx(1)
    wedge = np.array([(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)], float)
    c = pc.check_bodies([_body(wedge, [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])], 100, (220, 220, 250), 1.0)
    assert c.thinnest is None


def test_steep_undersides_of_a_ball():
    import trimesh

    s = trimesh.creation.icosphere(4, radius=5)
    c = pc.check_bodies([_body(s.vertices, s.faces)], 100, (220, 220, 250), 1.0, 45)
    assert c.over_share == pytest.approx((1 - math.sin(math.pi / 4)) / 2, rel=0.03)  # the cap under 45 degrees
    V, F = box_mesh((0, 0, 0), (1, 1, 1))[:2]
    W, G = box_mesh((-1, -1, 1), (2, 2, 1.5))[:2]  # a mushroom: its cap's underside hangs over
    c = pc.check_bodies([_body(np.vstack([V, W]), np.vstack([F, np.asarray(G) + len(V)]))], 100, (220, 220, 250))
    assert c.over_area == pytest.approx(900)


@pytest.mark.parametrize("suffix", [".stl", ".3mf"])
def test_the_saved_file_is_in_millimetres_and_closed(tmp_path, suffix):
    import trimesh

    prj = Project()
    b = prj.add_building(box(100, 50, 110, 58), 3, base_z=7)
    prj.set_roof(b.id, RoofSpec("gable", pitch=30))
    bodies = pc.bodies_of(prj, [b.id], [])
    assert [x.closed for x in bodies] == [True]
    n = pc.scale_to_fit(bodies, (220, 220, 250))
    assert n == 50  # 10.8 m across its eaves is 216 mm
    path = pc.save_print(bodies, tmp_path / f"house{suffix}", n)
    m = trimesh.load(path, force="mesh")
    assert m.is_watertight and m.is_winding_consistent
    assert m.volume == pytest.approx(mr.building_volume(prj.building(b.id)) * 20 ** 3, rel=1e-4)
    assert np.allclose(m.bounds[0], (-108, -88, 0), atol=0.01) and m.bounds[1][0] == pytest.approx(108, abs=0.01)
    if suffix == ".3mf":
        with zipfile.ZipFile(path) as z:
            assert b'unit="millimeter"' in z.read("3D/3dmodel.model") and len(z.namelist()) == 3


def test_bad_print_input(tmp_path):
    prj = Project()
    with pytest.raises(ValueError):
        pc.check_bodies([], 100, (1, 1, 1))
    with pytest.raises(ValueError):
        pc.save_print([], tmp_path / "a.stl", 100)
    b = pc.bodies_of(prj, [prj.add_building(box(0, 0, 1, 1), 1).id], [])
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            pc.check_bodies(b, bad, (1, 1, 1))
    with pytest.raises(ValueError):
        pc.save_print(b, tmp_path / "a.obj", 100)
    assert pc.scale_to_fit(b, (5000, 5000, 5000)) == 1
    assert pc.fits_bed((300, 100, 10), (120, 310, 20)) and not pc.fits_bed((300, 130, 10), (120, 310, 20))


# ================================================================== the window
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.table = {name: run for word, (name, run) in w._more_runners.items() if word == name}
    yield w
    w._may_close = lambda *a: True
    w.close()


def _things(win):
    prj = win.project
    b = _court(prj)
    m = _model(prj, (2, 1, 0.5), "Bench", at=(20, 0, 0))
    win._after_model_change()
    return b, m


def test_the_menu_the_names_and_the_methods_are_free(win):
    from PySide6 import QtGui

    tools = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title().replace("&", "") == "Tools")
    sub = next(a.menu() for a in tools.actions() if a.menu() and a.menu().title() == "Measure and make")
    assert [a.text() for a in sub.actions() if not a.isSeparator()] == [
        "Generate Report…", "Measure Selection…", "Face Area", "Radius Dimension", "Diameter Dimension",
        "Angle Dimension", "Cut List…", "3D Print Check…"]
    assert [a.shortcut().toString() for a in sub.actions() if a.shortcuts()] == ["Shift+D"]  # IngeTrazo's key
    assert isinstance(win.tool_actions["mmradius"], QtGui.QAction)


def test_with_nothing_selected_it_says_so(win):
    for name in ("measureselection", "cutlist", "printcheck"):
        assert win.table[name]("") is None
        assert "Select a building or a model first" in win.statusBar().currentMessage()
    d = win.table["report"]()
    assert "nothing in the model" in d.said.text()


def test_the_measure_window(win):
    b, m = _things(win)
    win._set_selection({b.id}, set())
    d = win.mm_measure()
    got = dict(d.lines())
    assert got["Floor area"] == "76.00 m²" and got["Wall area"] == "132.00 m²" and got["Volume"] == "228.000 m³"
    m.parts[0].faces = m.parts[0].faces[2:]
    win._set_selection(set(), {m.id})
    got = dict(win.mm_measure().lines())
    assert "Volume" not in got and "Bench" in got["Closed"] and "Floor area" not in got


def test_the_report_window(win, tmp_path, qapp):
    b, m = _things(win)
    d = win.mm_report()
    assert d.table.rowCount() == 3 and d.table.item(2, 0).text() == "Total"
    d.table.item(0, 8).setText("100")  # Bench
    qapp.processEvents()
    assert d.table.item(0, 9).text() == "100.00" and d.table.item(2, 9).text() == "100.00"
    d.table.item(1, 8).setText("cheap")
    assert "isn't a price" in d.said.text()
    qapp.processEvents()
    d.refresh()
    assert d.table.item(0, 8).text() == "100.00", "the price must last"
    out = d.save_csv(tmp_path / "r.csv")
    back = list(csv.reader(io.StringIO(out.read_bytes().decode("utf-8-sig"), newline="")))
    assert back[1][0] == "Bench" and back[2][:4] == ["Building", "1", "76.000", "132.000"]
    assert d.save_csv(tmp_path / "no folder" / "r.csv") is None and "Could not write" in d.said.text()
    d.table.selectRow(1)
    d.show_rows()
    assert win._selection() == ([b.id], [])
    d.by.setCurrentIndex(d.by.findData("material"))
    assert d.table.rowCount() == 4, "white walls and a white roof are one row"
    win.project.colors = dict(OLD_COLORS)
    d.refresh()
    assert d.table.rowCount() == 5
    d.copy()


def test_the_radius_and_diameter_tools(win):
    b = win.project.add_building(Point(5, 5).buffer(3, quad_segs=8), 4, base_z=0)
    sq = win.project.add_building(box(20, 0, 25, 5), 4, base_z=0)
    win._after_model_change()
    win.table["radius"]()
    assert win.click_mode == "mmradius"
    assert win.mm_round_click("mmradius", (7.9, 5, 4.0), ("building", b.id), 0.5)
    assert win.mm_round_click("mmdiameter", (5, 8, 2.0), ("building", b.id), 0.5), "a click on the round wall counts"
    assert win.mm_round_click("mmradius", (8.1, 5, 0.0), None, 0.5), "no thing hit: the building beside it"
    assert [dims.dimension_text(d) for d in win.project.dimensions] == ["R 3.00 m", "Ø 6.00 m", "R 3.00 m"]
    assert all(d["owner"] == ["b", b.id] for d in win.project.dimensions)
    assert not win.mm_round_click("mmradius", (20, 2, 4.0), ("building", sq.id), 0.5)
    assert "isn't round" in win.statusBar().currentMessage()
    assert not win.mm_round_click("mmradius", (5, 5, 4.0), ("building", b.id), 0.5), "the middle of the roof"
    assert not win.mm_round_click("mmradius", None)
    assert "dimensions" in win.plotter.actors
    win.undo()
    assert len(win.project.dimensions) == 2


def test_the_angle_tool_by_clicks(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 4, 4), 3, base_z=0)
    win._after_model_change()
    spots = {(1, 1): (0, 0, 3), (2, 2): (4, 0, 3), (3, 3): (4, 4, 3), (9, 9): None}
    monkeypatch.setattr(win, "_mm_point", lambda x, y: spots[(x, y)] and np.array(spots[(x, y)], float))
    win.tool_actions["mmangle"].trigger()
    assert win.click_mode == "mmangle"
    assert not win.click_at(9, 9)
    assert win.click_at(1, 1)
    assert not win.click_at(1, 1), "the corner again"
    win._su_tools_move(2, 2)
    assert win.click_at(2, 2)
    win._su_tools_move(3, 3)
    assert "dimension_preview" in win.plotter.actors
    assert win.click_at(3, 3)  # the second side: then the arc is placed (ui/inge_angledim.py)
    assert "dimension_preview" in win.plotter.actors and not win.project.dimensions
    monkeypatch.setattr(win, "_ig_ang_place_point", lambda x, y, st: np.array([2.0, 0.5, 3.0]))  # inside the 45°
    assert win.click_at(4, 4)
    assert "dimension_preview" not in win.plotter.actors
    d = win.project.dimensions[0]
    assert dims.dimension_text(d) == "45.0°" and d["owner"] == ["b", b.id]
    win.click_at(1, 1)
    win.set_mode("select")  # another tool drops the half-made angle
    win.set_mode("mmangle")
    assert win._ext_state is None
    win.set_mode("select")
    assert win.click_at(0, 0) in (False, None, True) and len(win.project.dimensions) == 1


def test_real_clicks_in_the_view(win):
    from postterra_sketchmapper.gui import _world_to_display

    prj = win.project
    prj.add_building(box(0, 0, 10, 8), 3)
    prj.add_building(Point(20, 4).buffer(4, quad_segs=8), 5)
    win._after_model_change()
    win.plotter.render_window.SetSize(1000, 700)
    win.plotter.camera_position = [(12, -30, 35), (12, 4, 4), (0, 0, 1)]
    win.plotter.renderer.ResetCameraClippingRange()

    def click(mode, *points):
        win.tool_actions[mode].trigger()
        for p in points:
            x, y = _world_to_display(win.plotter, p)
            win._su_tools_move(x, y)
            done = win.click_at(x, y)
        return done

    assert click("mmradius", (23.95, 4, 5)) and click("mmdiameter", (20, 0.02, 5))
    assert not click("mmradius", (5, 0.02, 3)) and not click("mmradius", (20, 4, 5))
    assert click("mmface", (5, 4, 3)) and "80.00 m²" in win.statusBar().currentMessage()
    assert click("mmangle", (0, 0, 3), (10, 0, 3), (10, 8, 3), (5, 1, 3))  # the last click places the arc
    assert [dims.dimension_text(d) for d in prj.dimensions] == ["R 4.00 m", "Ø 8.00 m", "38.7°"]


def test_the_face_tool(win):
    b, _m = _things(win)
    hit = {"bid": b.id, "mid": None, "pos": np.array([1.0, 1, 3]), "normal": np.array([0.0, 0, 1])}
    assert win.mm_face_at(hit) and "76.00 m²" in win.statusBar().currentMessage()
    win.project.display_unit = "ft"
    win.mm_face_at(hit)
    assert "818.1 sq ft" in win.statusBar().currentMessage()
    assert not win.mm_face_at(None)


def test_the_cut_list_window(win, tmp_path):
    pypdf = pytest.importorskip("pypdf")  # only reads the PDF back: the app does not need it

    prj = win.project
    boards = [_model(prj, (0.6, 0.4, 0.018), "Shelf", at=(0, k, 0)) for k in range(30)]
    big = _model(prj, (4.0, 0.4, 0.018), "=Top", at=(0, 40, 0))
    win._after_model_change()
    win._set_selection(set(), {m.id for m in [*boards, big]})
    d = win.mm_cut_list()
    assert [(p.name, p.count) for p in d.parts] == [("=Top", 1), ("Shelf", 30)]
    assert "Too big, not in the plan: A (1)" in d.outcome.text() and len(d.plan.sheets) == 3
    _proven(d.plan, d.parts)
    assert d.view.boxes(600) and not d.view.grab().isNull()
    d.sheet_l.setValue(4100)
    assert d.sheet_size.currentData() is None and not d.plan.too_big
    assert d.save_pdf(tmp_path / "cut.pdf") is not None
    words = " ".join(" ".join(p.extract_text() for p in pypdf.PdfReader(tmp_path / "cut.pdf").pages).split())
    assert "Shelf" in words and "Sheet 1 of" in words
    rows = list(csv.reader(io.StringIO(d.save_list(tmp_path / "l.csv").read_bytes().decode("utf-8-sig"), newline="")))
    assert rows[1][1] == "'=Top" and rows[2][2] == "30"
    plan = list(csv.reader(io.StringIO(d.save_plan(tmp_path / "p.csv").read_bytes().decode("utf-8-sig"), newline="")))
    assert len(plan) == 1 + 31
    d.stock.setCurrentIndex(1)
    assert d.sheet_l.value() == 6000 and {s.width for s in d.plan.sheets} == {400.0}
    d.copy()


def test_many_sheets_make_many_pages(qapp, tmp_path):
    pypdf = pytest.importorskip("pypdf")  # only reads the PDF back: the app does not need it

    from postterra_sketchmapper.ui.measure_make_dialogs import write_cut_pdf

    parts = [cl.Part(f"Panel {i}", 2000 - i, 1000, 18, "ply", 1) for i in range(70)]
    plan = cl.cutting_plan(parts, 2440, 1220)
    n = write_cut_pdf(tmp_path / "many.pdf", parts, plan)
    assert n == len(pypdf.PdfReader(tmp_path / "many.pdf").pages) > 20


def test_the_print_window(win, tmp_path):
    prj = win.project
    open_box = _model(prj, (1, 1, 1), "Crate", flaw="open")
    thin = _model(prj, (10, 0.05, 3), "Fence", at=(5, 5, 1))
    win._after_model_change()
    win._set_selection(set(), {open_box.id, thin.id})
    d = win.mm_print_check()
    assert d.found.open == ["Crate"] and "Crate" in d.rows["closed"].text()
    assert "mm_print_thin" in win.plotter.actors and "mm_print_over" in win.plotter.actors
    steps = len(prj._undo)
    d.mend()
    assert d.found.open == [] and d.rows["closed"].text() == "Yes" and len(prj._undo) == steps + 1
    assert "Mended" in d.said.text()
    d.bed.setCurrentIndex(d.bed.findText("120 × 68 × 155 mm (resin)"))
    assert d.found is None and "mm_print_thin" not in win.plotter.actors, "a new bed: the old answer goes"
    d.scale.setValue(10)
    d.check()
    assert not d.found.fits
    n = d.scale_to_fit()
    assert d.found.fits and d.scale.value() == n
    out = d.save(tmp_path / "print.stl")
    assert out.exists() and "in millimetres" in d.said.text()
    assert d.save(tmp_path / "print", ".3mf").name == "print.3mf"
    prj.move_items([], [thin.id], 1, 0)
    d._still_the_same()
    assert d.found is None and "changed" in d.said.text()
    d.check()
    d.close()
    assert not {"mm_print_thin", "mm_print_over"} & set(win.plotter.actors)


def test_the_print_window_when_the_things_are_gone(win):
    b, _m = _things(win)
    win._set_selection({b.id}, set())
    d = win.mm_print_check()
    assert d.found.ready and d.said.text() == "Ready to print"
    win.project.remove_items([b.id], [])
    win._after_model_change()
    d.check()
    assert d.found is None and "gone" in d.said.text()
    assert d.scale_to_fit() is None


def test_no_window_hides_one_of_qts_own_methods(win):
    """A widget kept as self.size breaks every size() the app and Qt call on the window."""
    from PySide6 import QtWidgets

    b, m = _things(win)
    win._set_selection({b.id}, {m.id})
    for d in (win.mm_measure(), win.mm_report(), win.mm_cut_list(), win.mm_print_check()):
        assert not [n for n, v in vars(d).items() if callable(getattr(QtWidgets.QDialog, n, None))
                    and isinstance(v, (QtWidgets.QWidget, list, dict))]
