"""Solid Tools on buildings and models (solid_ops.py): union, subtract, intersect, trim, split and outer shell, each one
undo step; the result keeps the first one's id, name, tag and paint; open models and locked things are refused."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import solid_ops as so
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.project import Project, _solid_of


def _vol(b) -> float:
    return _solid_of(b).volume()


def _cube_part(lo, size, colour=(200, 30, 30)):
    v = np.array([[x, y, z] for z in (0, size) for y in (0, size) for x in (0, size)], float) + lo
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    return MeshPart(vertices=v, faces=f, color=colour, name="cube")


def test_union_of_two_blocks_is_one_editable_building():
    prj = Project()
    a = prj.add_building(box(0, 0, 1, 1), 1.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 2, 1), 1.0, base_z=0.0)
    out = so.solid_op(prj, "union", ("b", a.id), ("b", b.id))
    assert out["buildings"] == [a.id] and [x.id for x in prj.buildings] == [a.id]
    r = prj.building(a.id)
    assert r.solid is not None and r.solid.is_closed() and len(r.solid.faces) == 6
    assert _vol(r) == pytest.approx(2.0)


def test_subtract_cuts_a_notch():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(3, 3, 5, 5), 4.0, base_z=0.0)
    so.solid_op(prj, "subtract", ("b", c.id), ("b", a.id))  # the first is the cutter
    assert [x.id for x in prj.buildings] == [a.id]
    assert _vol(prj.building(a.id)) == pytest.approx(45.0)


def test_trim_keeps_the_cutter():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(3, 3, 5, 5), 4.0, base_z=0.0)
    so.solid_op(prj, "trim", ("b", c.id), ("b", a.id))
    assert sorted(x.id for x in prj.buildings) == sorted([a.id, c.id])
    assert _vol(prj.building(a.id)) == pytest.approx(45.0) and _vol(prj.building(c.id)) == pytest.approx(16.0)


def test_split_gives_three_pieces():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(3, 0, 6, 4), 3.0, base_z=0.0)
    out = so.solid_op(prj, "split", ("b", a.id), ("b", c.id))
    assert len(prj.buildings) == 3 and len(out["buildings"]) == 3
    assert sorted(round(_vol(x), 6) for x in prj.buildings) == [12.0, 24.0, 36.0]
    assert _vol(prj.building(a.id)) == pytest.approx(36.0) and _vol(prj.building(c.id)) == pytest.approx(24.0)


def test_intersect():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(3, 0, 6, 4), 3.0, base_z=0.0)
    so.solid_op(prj, "intersect", ("b", a.id), ("b", c.id))
    assert [x.id for x in prj.buildings] == [a.id] and _vol(prj.building(a.id)) == pytest.approx(12.0)


def test_outer_shell_of_three():
    prj = Project()
    ids = [prj.add_building(box(x, 0, x + 2, 2), 2.0, base_z=0.0).id for x in (0, 1, 2)]
    out = so.outer_shell(prj, [("b", i) for i in ids])
    assert [x.id for x in prj.buildings] == [ids[0]] and out["buildings"] == [ids[0]]
    r = prj.building(ids[0])
    assert _vol(r) == pytest.approx(16.0) and r.solid.is_closed() and len(r.solid.faces) == 6


def test_subtract_without_overlap_changes_nothing():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(10, 10, 12, 12), 3.0, base_z=0.0)
    undo = len(prj._undo)
    with pytest.raises(ValueError, match="don't overlap"):
        so.solid_op(prj, "subtract", ("b", c.id), ("b", a.id))
    assert len(prj._undo) == undo and len(prj.buildings) == 2 and prj.building(a.id).solid is None


def test_open_model_is_refused():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    quad = MeshPart(vertices=np.array([[1, 1, 1], [3, 1, 1], [3, 3, 1], [1, 3, 1]], float),
                    faces=np.array([[0, 1, 2], [0, 2, 3]]), name="sheet")
    m = prj._add_geo_model("Sheet", [quad], "test")
    with pytest.raises(ValueError, match="isn't a closed solid"):
        so.solid_op(prj, "union", ("b", a.id), ("m", m.id))


def test_building_and_model_make_a_model_with_colours():
    prj = Project()
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    m = prj._add_geo_model("Box", [_cube_part((1.5, 0.5, 0.5), 1.0)], "test")
    out = so.solid_op(prj, "union", ("b", a.id), ("m", m.id))
    assert prj.buildings == [] and len(prj.models) == 1 and out["models"] == [prj.models[0].id]
    colours = {tuple(p.color) for p in prj.models[0].parts}
    assert tuple(prj.colors[WALL]) in colours and tuple(prj.colors[ROOF]) in colours and (200, 30, 30) in colours
    V, F = prj.models[0].world_mesh()
    from postterra_sketchmapper import csg
    assert csg.mesh_volume(V, F) == pytest.approx(8.0 + 0.5)


def test_result_keeps_the_first_ones_name_tag_paint():
    prj = Project()
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    prj.rename_building(a.id, "Hall")
    prj.add_layer("Shops")
    prj.move_to_layer([a.id], [], "Shops")
    prj.set_surface_texture("walls", np.full((4, 4, 3), 150, np.uint8), 1.0, name="Brick", building_ids=[a.id])
    so.solid_op(prj, "union", ("b", a.id), ("b", b.id))
    r = prj.building(a.id)
    assert r.name == "Hall" and r.layer == "Shops" and prj.building_textures[a.id]["walls"].name == "Brick"


def test_component_copy_is_made_unique_first():
    prj = Project()
    k = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    d, g = prj.make_component([k.id], [], name="Kiosk", replace_selection=True)
    m = np.eye(4)
    m[0, 3] = 10.0
    g2 = prj.place_component("Kiosk", matrix=m)
    other = prj.add_building(box(11, 0, 13, 2), 2.0, base_z=0.0)
    undo = len(prj._undo)
    so.solid_op(prj, "union", ("g", g2.id), ("b", other.id))
    assert len(prj._undo) == undo + 1
    kept_b, _ = prj.group_items(g.id)
    assert len(kept_b) == 1 and _vol(prj.building(next(iter(kept_b)))) == pytest.approx(8.0)
    assert prj.definition("Kiosk") is not None and len(prj.instances("Kiosk")) == 1


def test_locked_items_are_left_alone():
    prj = Project()
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    prj.add_layer("Locked")
    prj.move_to_layer([b.id], [], "Locked")
    prj.set_layer_locked("Locked", True)
    with pytest.raises(ValueError, match="locked"):
        so.solid_op(prj, "union", ("b", a.id), ("b", b.id))
    assert len(prj.buildings) == 2


def test_solid_op_is_one_undo_step():
    prj = Project()
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    undo = len(prj._undo)
    so.solid_op(prj, "union", ("b", a.id), ("b", b.id))
    assert len(prj._undo) == undo + 1
    prj.undo()
    assert len(prj.buildings) == 2 and prj.building(a.id).solid is None


def test_attached_models_go_to_the_result():
    prj = Project()
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    m = prj._add_geo_model("Pipe", [_cube_part((2.5, -0.5, 0), 0.2)], "pipe")
    prj.attach_model(m.id, b.id)
    so.solid_op(prj, "union", ("b", a.id), ("b", b.id))
    assert prj.model(m.id) is not None and prj.attached == {m.id: a.id}


# ---------------------------------------------------------------------------------------------- Check solid, Fix solid
def _unit_cube():
    from postterra_sketchmapper import csg

    V, F, _uv, _t = csg.box_mesh((0, 0, 0), (1, 1, 1))
    return V, F


def test_cube_is_closed():
    V, F = _unit_cube()
    r = so.check_mesh(V, F)
    assert r["closed"] and len(r["open_edges"]) == 0 and len(r["many_edges"]) == 0
    assert r["flipped"] == 0 and r["tiny"] == 0


def test_cube_with_a_missing_face_has_four_open_edges():
    V, F = _unit_cube()
    r = so.check_mesh(V, F[2:])
    assert not r["closed"] and np.asarray(r["open_edges"]).shape == (4, 2)


def test_fix_fills_the_hole_and_closes_it():
    from postterra_sketchmapper import csg

    V, F = _unit_cube()
    V2, F2, info = so.fix_mesh(V, F[2:])
    assert info["filled"] == 1 and info["left"]["closed"]
    assert csg.mesh_volume(V2, F2) == pytest.approx(1.0)


def test_fix_turns_a_flipped_face():
    from postterra_sketchmapper import csg

    V, F = _unit_cube()
    F = F.copy()
    F[5] = F[5][::-1]
    assert so.check_mesh(V, F)["flipped"] == 1
    V2, F2, info = so.fix_mesh(V, F)
    assert info["turned"] == 1 and info["left"]["closed"] and csg.mesh_volume(V2, F2) == pytest.approx(1.0)


def test_fix_turns_an_inside_out_mesh_outward():
    from postterra_sketchmapper import csg

    V, F = _unit_cube()
    V2, F2, info = so.fix_mesh(V, F[:, ::-1])
    assert csg.mesh_volume(V2, F2) == pytest.approx(1.0) and info["left"]["closed"]


def test_fix_drops_tiny_and_duplicates():
    V, F = _unit_cube()
    V = np.vstack([V, [[5, 5, 5], [5 + 1e-7, 5, 5], [5, 5 + 1e-7, 5]]])
    F = np.vstack([F, F[:1], [[8, 9, 10]]])
    r = so.check_mesh(V, F)
    assert r["tiny"] >= 1 and not r["closed"]
    V2, F2, info = so.fix_mesh(V, F)
    assert info["dropped"] == 2 and len(F2) == 12 and info["left"]["closed"]


def test_two_cubes_sharing_an_edge_report_many_edges():
    from postterra_sketchmapper import csg

    V1, F1, _uv, _t = csg.box_mesh((0, 0, 0), (1, 1, 1))
    V2, F2, _uv, _t = csg.box_mesh((1, 1, 0), (2, 2, 1))
    r = so.check_mesh(np.vstack([V1, V2]), np.vstack([F1, F2 + 8]))
    assert len(r["many_edges"]) == 1 and not r["closed"]


def test_fix_model_is_one_undo_step():
    prj = Project()
    p = _cube_part((0, 0, 0), 1.0)
    m = prj._add_geo_model("Open box", [MeshPart(vertices=p.vertices, faces=p.faces[2:], color=p.color, name="c")],
                           "test")
    assert not so.check_item(prj, "m", m.id)["closed"]
    undo = len(prj._undo)
    info = so.fix_model(prj, m.id)
    assert info["left"]["closed"] and len(prj._undo) == undo + 1
    assert so.check_item(prj, "m", m.id)["closed"]
    assert prj.model(m.id).parts[0].color == (200, 30, 30)


def test_buildings_are_always_closed():
    prj = Project()
    b = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    r = so.check_item(prj, "b", b.id)
    assert r["closed"] and "closed solid" in r["message"]


# ---------------------------------------------------------------------------------------------- review fixes 12-10
def test_union_keeps_the_second_ones_stickers_and_dimensions_that_sit_on_the_result():
    from postterra_sketchmapper.project import Sticker

    prj = Project()
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    img = np.zeros((4, 4, 4), np.uint8)
    prj.stickers += [Sticker(name="sign", image=img, center=np.array([3.0, 1.0, 1.0]),
                             normal=np.array([1.0, 0, 0]), width=0.5, height=0.5, building_id=b.id),
                     Sticker(name="inside", image=img, center=np.array([1.0, 1.0, 1.0]),
                             normal=np.array([-1.0, 0, 0]), width=0.5, height=0.5, building_id=b.id)]
    prj.add_dimension((3, 0, 0), (3, 2, 0), (1, 0, 0), owner=["b", b.id])
    so.solid_op(prj, "union", ("b", a.id), ("b", b.id))
    assert [st.name for st in prj.stickers] == ["sign"] and prj.stickers[0].building_id == a.id
    assert len(prj.dimensions) == 1 and prj.dimensions[0]["owner"] == ["b", a.id]


def test_subtract_takes_the_cutters_attached_models_away_with_it():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = prj.add_building(box(3, 3, 5, 5), 4.0, base_z=0.0)
    m = prj._add_geo_model("Pipe", [_cube_part((4.5, 4.5, 0), 0.2)], "pipe")
    prj.attach_model(m.id, c.id)
    so.solid_op(prj, "subtract", ("b", c.id), ("b", a.id))
    assert prj.model(m.id) is None and prj.attached == {}


def test_subtract_that_cuts_a_building_in_two_makes_two_buildings():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    prj.rename_building(a.id, "Hall")
    slot = prj.add_building(box(1.5, -1, 2.5, 5), 4.0, base_z=0.0)
    out = so.solid_op(prj, "subtract", ("b", slot.id), ("b", a.id))
    assert len(out["buildings"]) == 2 and out["buildings"][0] == a.id
    pieces = [prj.building(i) for i in out["buildings"]]
    assert sorted(round(p.polygon.area, 6) for p in pieces) == [6.0, 6.0]
    assert sorted(round(_vol(p), 6) for p in pieces) == [18.0, 18.0]
    assert all(p.solid.is_closed() for p in pieces) and {p.name for p in pieces} == {"Hall"}


def test_an_open_result_is_refused_and_nothing_changes(monkeypatch):
    prj = Project()
    a = prj._add_geo_model("A", [_cube_part((0, 0, 0), 2.0)], "solid")
    b = prj._add_geo_model("B", [_cube_part((1, 0, 0), 2.0)], "solid")
    real = so._joined

    def leaky(*args):
        (V, F, UV, tag), pal = real(*args)
        return (V, F[1:], UV, tag[1:]), pal  # the engine left a gap

    monkeypatch.setattr(so, "_joined", leaky)
    undo = len(prj._undo)
    with pytest.raises(ValueError, match="closed"):
        so.solid_op(prj, "union", ("m", a.id), ("m", b.id))
    assert len(prj.models) == 2 and len(prj._undo) == undo


def test_fix_model_in_a_component_copy_makes_it_unique_first():
    prj = Project()
    v = _unit_cube()[0]
    f = _unit_cube()[1][1:]  # a hole
    m = prj._add_geo_model("Kiosk", [MeshPart(vertices=v, faces=f, name="box")], "solid")
    d, g = prj.make_component([], [m.id], name="Kiosk", replace_selection=True)
    mm = np.eye(4)
    mm[0, 3] = 10.0
    g2 = prj.place_component("Kiosk", matrix=mm)
    m2 = next(iter(prj.group_items(g2.id)[1]))
    undo = len(prj._undo)
    so.fix_model(prj, m2)
    assert len(prj._undo) == undo + 1
    assert prj.group(g2.id).definition != "Kiosk" and len(prj.instances("Kiosk")) == 1


def test_a_result_with_a_zero_length_sliver_is_still_closed(monkeypatch):
    prj = Project()
    a = prj._add_geo_model("A", [_cube_part((0, 0, 0), 2.0)], "solid")
    b = prj._add_geo_model("B", [_cube_part((1, 0, 0), 2.0)], "solid")
    real = so._joined

    def with_sliver(*args):
        (V, F, UV, tag), pal = real(*args)
        n = len(V)  # a copy of corner 0: welded, the extra triangle has two corners on one point
        V = np.vstack([V, V[:1]])
        UV = None if UV is None else np.vstack([UV, UV[:1]])
        return (V, np.vstack([F, [[F[0, 0], n, F[0, 1]]]]), UV, np.append(tag, tag[0])), pal

    monkeypatch.setattr(so, "_joined", with_sliver)
    out = so.solid_op(prj, "union", ("m", a.id), ("m", b.id))
    assert out["models"] == [a.id] and len(prj.models) == 1
