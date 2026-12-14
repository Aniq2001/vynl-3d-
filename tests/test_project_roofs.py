"""A building's roof as a piece of its own in the project: drawn, saved, undone, moved and fitted to its walls again
when they change (roofs.py, Project)."""
from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import roofs
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.project import Project, _building_from_row, _building_row
from postterra_sketchmapper.roofs import RoofSpec


def _house(spec=RoofSpec("gable")):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    piece = roofs.build(spec, *roofs.walls_top(None, b.polygon, b.roof_z))
    prj.buildings[0] = replace(b, roof=piece, top_z=piece.top())
    prj._rebuild()
    return prj, prj.buildings[0]


def _edge_at_x(poly, x):
    c = np.asarray(poly.exterior.coords)
    return next(i for i in range(len(c) - 1) if abs(c[i, 0] - x) < 1e-9 and abs(c[i + 1, 0] - x) < 1e-9)


# =========================================================================== drawn
def test_mesh_carries_the_roof_as_part_one():
    prj, b = _house()
    bm = prj.building_mesh
    assert bm.parts is not None and (bm.parts == 1).any() and (bm.parts == 0).any()
    assert set(bm.kinds[bm.parts == 1].tolist()) >= {ROOF, WALL}  # slopes, and gable ends in the walls' colour
    objs = prj.model_objects()
    assert objs and all(len(o.roof_part) == len(o.building_ids) for o in objs if hasattr(o, "building_ids"))
    assert any(o.roof_part.any() for o in objs if hasattr(o, "roof_part"))


def test_top_includes_the_roof():
    prj, b = _house()
    assert b.top_z == pytest.approx(b.roof.top()) and b.roof_z == pytest.approx(6.0)


# =========================================================================== saved, opened, undone
def test_save_open_round_trip(tmp_path):
    prj, b = _house(RoofSpec("hip", shift=0.5))
    prj.save(tmp_path / "h.ptsm")
    q = Project.open(tmp_path / "h.ptsm").buildings[0]
    assert q.roof.spec == b.roof.spec and np.allclose(q.roof.solid.vertices, b.roof.solid.vertices)
    assert q.roof.eave == pytest.approx(b.roof.eave)


def test_old_rows_open_without_roof():  # Review Focus 5: projects saved before roof pieces
    row = _building_row(_house()[1])
    row.pop("roof")
    assert _building_from_row(row).roof is None


def test_undo_brings_the_roof_back():
    prj, b = _house()
    prj.checkpoint()
    prj.buildings[0] = replace(b, roof=None)
    prj._rebuild()
    assert prj.undo() and prj.buildings[0].roof is not None


# =========================================================================== moved with the walls
def test_move_and_rotate_carry_the_roof():
    prj, b = _house()
    prj.move_buildings([b.id], 5.0, 2.0)
    moved = prj.buildings[0].roof
    assert np.allclose(moved.solid.vertices[:, :2].min(0), b.roof.solid.vertices[:, :2].min(0) + (5, 2))
    prj.rotate_buildings([b.id], 90.0)
    nb = prj.buildings[0]
    assert nb.roof.fits(*roofs.walls_top(nb.solid, nb.polygon, nb.roof_z))


def test_a_hand_made_roof_moves_with_its_walls():
    prj, b = _house()
    prj.buildings[0] = replace(b, roof=b.roof.with_solid(b.roof.solid))
    prj._rebuild()
    prj.move_buildings([b.id], 3.0, -1.0)
    r = prj.buildings[0].roof
    assert r.spec.kind == "custom"
    assert np.allclose(r.solid.vertices, b.roof.solid.vertices + (3.0, -1.0, 0.0))


# =========================================================================== fitted again when the walls change
def test_wall_height_change_refits_a_locked_parametric_roof():  # free roofs stay: tests/test_free_roof.py
    prj, b = _house()
    prj.set_roof_locked(b.id, True)
    prj.set_building_height(b.id, 8.0)
    nb = prj.buildings[0]
    assert nb.roof.eave == pytest.approx(8.0) and nb.roof.spec.kind == "gable"
    assert nb.roof.spec.rise == pytest.approx(b.roof.spec.rise)
    assert nb.top_z == pytest.approx(nb.roof.top())


def test_a_wall_pushed_out_refits_a_locked_roof():
    prj, b = _house()
    prj.set_roof_locked(b.id, True)
    prj.push_pull_wall(b.id, 0, _edge_at_x(b.polygon, 10.0), 2.0)
    r = prj.buildings[0].roof
    assert r.spec.kind == "gable" and r.solid.vertices[:, 0].max() == pytest.approx(12.0 + 0.4)


def test_a_locked_roof_that_no_longer_fits_stays_and_says_so():
    prj, b = _house(RoofSpec("drawn", ridge=((2, 3, 8.0), (8, 3, 8.0))))
    prj.set_roof_locked(b.id, True)
    prj.push_pull_wall(b.id, 0, _edge_at_x(b.polygon, 10.0), -7.0)  # the east wall in past the ridge's end
    r = prj.buildings[0].roof
    assert r.spec.kind == "custom" and r.spec.from_kind == "drawn"
    assert "no longer fits the walls" in prj.last_roof_note
    assert np.allclose(r.solid.vertices, b.roof.solid.vertices)  # it stays as it was
    prj._rebuild()  # and says so once, not on every later change
    assert prj.last_roof_note == ""


# =========================================================================== set, change, delete, hand edits
from postterra_sketchmapper import designs as ds  # noqa: E402
from postterra_sketchmapper import wallcut as wc  # noqa: E402
from postterra_sketchmapper.project import SurfaceTexture  # noqa: E402
from postterra_sketchmapper.solid import FaceError, Solid  # noqa: E402

SOUTH = (0.0, -1.0, 0.0)


def _ring(centre, r):
    c = wc.circle_outline(centre, r)
    return np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])


def _block():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    return prj, b


def test_set_change_delete_are_one_undo_step_each():
    prj, b = _block()
    n = len(prj._undo)
    prj.set_roof(b.id, RoofSpec("gable"))
    assert len(prj._undo) == n + 1
    prj.change_roof(b.id, rise=2.5)
    assert len(prj._undo) == n + 2 and prj.buildings[0].roof.spec.rise == pytest.approx(2.5)
    prj.delete_roof(b.id)
    assert len(prj._undo) == n + 3 and prj.buildings[0].roof is None
    assert prj.buildings[0].top_z in (None, pytest.approx(6.0))
    prj.undo()
    assert prj.buildings[0].roof.spec.rise == pytest.approx(2.5)
    prj.redo()
    assert prj.buildings[0].roof is None


def test_change_pitch_sets_the_rise_from_it():
    prj, b = _block()
    prj.set_roof(b.id, RoofSpec("gable", rise=1.0))
    prj.change_roof(b.id, pitch=45)
    assert prj.buildings[0].roof.spec.rise == pytest.approx(3.0) and prj.buildings[0].roof.pitch_deg() == \
        pytest.approx(45.0)


def test_walls_colours_textures_and_cuts_stay():
    prj, b = _block()
    prj.cut_shape(b.id, (5, 0, 3), SOUTH, _ring((5, 3), 1), -0.3)
    brick = SurfaceTexture(np.zeros((4, 4, 3), np.uint8), 1.0, 1.0, "Brick")
    prj.building_textures[b.id] = {"walls": brick}
    prj.colors[WALL] = (200, 10, 10)
    walls = prj.buildings[0].solid
    prj.set_roof(b.id, RoofSpec("hip"))
    prj.change_roof(b.id, overhang=0.8)
    prj.set_roof(b.id, RoofSpec("shed"))
    after = prj.buildings[0]
    assert after.solid is walls and len(after.solid.zones) == 1 and after.id == b.id
    assert prj.building_textures[b.id]["walls"] is brick and prj.colors[WALL] == (200, 10, 10)


def test_an_old_joined_roof_is_lifted_off_in_the_same_step():
    prj, b = _block()
    prj._face_edit(b.id, lambda s: ds.roof_solid(b.polygon, "roof_gable", {"pitch": 30}, 0.0, 6.0))  # the old way
    n = len(prj._undo)
    prj.set_roof(b.id, RoofSpec("hip"))
    nb = prj.buildings[0]
    assert len(prj._undo) == n + 1 and nb.roof.spec.kind == "hip"
    assert nb.solid.volume() == pytest.approx(360.0, abs=1e-6) and nb.roof_z == pytest.approx(6.0)


def test_delete_lifts_an_old_roof_off_and_leaves_the_walls():
    prj, b = _block()
    prj._face_edit(b.id, lambda s: ds.roof_solid(b.polygon, "roof_gable", {"pitch": 30}, 0.0, 6.0))
    prj.delete_roof(b.id)
    nb = prj.buildings[0]
    assert nb.roof is None and nb.solid.volume() == pytest.approx(360.0, abs=1e-6)
    with pytest.raises(ValueError, match="has no roof piece"):
        prj.delete_roof(b.id)


def _two_eaves(prj, b):
    def clipped(poly, eave):
        return [(p.intersection(poly), abc) for p, abc in ds.roof_facets(poly, "roof_gable", {"pitch": 30}, eave)]
    old = Solid.from_facets(box(0, 0, 20, 10), 0.0, clipped(box(0, 0, 10, 10), 5.0) + clipped(box(10, 0, 20, 10), 8.0))
    prj._face_edit(b.id, lambda s: old)


def test_an_old_roof_that_cant_be_lifted_falls_back_to_a_block_with_its_openings():
    prj = Project()
    b = prj.add_building(box(0, 0, 20, 10), 5.0, base_z=0.0)
    _two_eaves(prj, b)
    prj.cut_shape(b.id, (5, 0, 2), SOUTH, _ring((5, 2), 1), -0.3)
    n = len(prj._undo)
    prj.set_roof(b.id, RoofSpec("gable"))
    nb = prj.buildings[0]
    assert len(prj._undo) == n + 1 and nb.roof.spec.kind == "gable"
    assert nb.roof_z == pytest.approx(5.0) and len(nb.solid.zones) == 1
    assert nb.solid.volume() == pytest.approx(20 * 10 * 5.0 - np.pi * 0.3, rel=1e-2)  # the cut is back
    assert "other wall edits were lost" in prj.last_roof_note


def test_hand_edits_on_an_old_roof_that_cant_be_lifted_are_refused():
    prj = Project()
    b = prj.add_building(box(0, 0, 20, 10), 5.0, base_z=0.0)
    _two_eaves(prj, b)
    with pytest.raises(FaceError, match="walls above its lowest roof"):
        prj.roof_face_edit(b.id, lambda s: s)


def test_hand_edit_makes_it_custom_then_a_type_starts_again():
    prj, b = _block()
    prj.set_roof(b.id, RoofSpec("gable"))
    n = len(prj._undo)
    prj.roof_face_edit(b.id, lambda s: s.move_vertices([int(np.argmax(s.vertices[:, 2]))], (0, 0, 1.0)))
    r = prj.buildings[0].roof
    assert len(prj._undo) == n + 1 and r.spec.kind == "custom" and r.spec.from_kind == "gable"
    with pytest.raises(FaceError, match="Hand-made roof"):
        prj.change_roof(b.id, rise=2.0)
    prj.set_roof(b.id, RoofSpec("gable"))
    assert prj.buildings[0].roof.parametric


def test_locked_layer_refuses_roof_changes():  # Review Focus 4
    prj, b = _block()
    prj.set_roof(b.id, RoofSpec("gable"))
    prj.set_layer_locked(b.layer, True)
    for act in (lambda: prj.set_roof(b.id, RoofSpec("hip")), lambda: prj.change_roof(b.id, rise=1.0),
                lambda: prj.delete_roof(b.id), lambda: prj.roof_face_edit(b.id, lambda s: s)):
        with pytest.raises(ValueError, match="locked layer"):
            act()
    assert prj.buildings[0].roof.spec.kind == "gable"


def test_a_refused_roof_changes_nothing():
    prj, b = _block()
    prj.set_roof(b.id, RoofSpec("gable"))
    n, before = len(prj._undo), prj.buildings[0]
    with pytest.raises(FaceError, match="ridge can't go past the walls"):
        prj.change_roof(b.id, shift=5.0)
    assert len(prj._undo) == n and prj.buildings[0] is before


def test_a_cut_in_a_flat_top_is_not_a_roof_to_lift():
    from postterra_sketchmapper import wallcut as wc

    prj = Project()
    b = prj.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    c = wc.circle_outline((5, 4), 1.0)
    prj.cut_shape(b.id, (5, 4, 6), (0, 0, 1), np.column_stack([c, np.full(len(c), 6.0)]), -0.3)
    cut = prj.building(b.id).solid
    walls, lid, z = roofs.split_at(cut)  # the hole's straight sides take the roof's colour, but don't slope
    assert lid is None and walls is cut and z == pytest.approx(6.0)
    nb = prj.set_roof(b.id, RoofSpec("hip"))
    assert nb.roof.eave == pytest.approx(6.0) and nb.solid is cut  # the walls and their cut stay, under the roof
    assert prj.last_recut == (0, 0)
    gone = prj.delete_roof(b.id)
    assert gone.solid is cut and len(gone.solid.zones) == 1  # and show again when the roof comes off


def test_a_round_window_recess_is_not_a_roof_to_lift():
    from postterra_sketchmapper import designs as ds

    prj = Project()
    b = prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    ds.place_in_wall(prj, "window_round", b.id, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0),
                     {"width": 2.5, "height": 2.5, "depth": 0.5})
    s = prj.building(b.id).solid
    walls, lid, z = roofs.split_at(s)  # the recess floor faces up, under the wall above it: no roof
    assert lid is None and walls is s and z == pytest.approx(9.0)
    nb = prj.set_roof(b.id, RoofSpec("gable"))
    assert nb.solid is s and nb.roof.eave == pytest.approx(9.0)


def test_roof_preview_changes_nothing():
    prj, b = _house()
    steps, mesh = len(prj._undo), prj.building_mesh
    nb = prj.roof_preview(b.id, rise=2.5)
    assert nb.roof.spec.rise == pytest.approx(2.5) and nb.roof.top() > b.roof.top()
    assert prj.building(b.id) is b and len(prj._undo) == steps and prj.building_mesh is mesh
    assert prj.roof_preview(b.id, pitch=40.0).roof.pitch_deg() == pytest.approx(40.0)  # a pitch clears the rise
    with pytest.raises(roofs.FaceError):
        prj.roof_face_edit(b.id, lambda s: s)
        prj.roof_preview(b.id, rise=2.0)  # a hand-made roof has no settings to change


# =========================================================================== final review: transforms keep the roof
def _rebuilt(prj, bid):
    """The roof built again from its settings (what any later wall or bar change does)."""
    prj.change_roof(bid, thickness=prj.building(bid).roof.spec.thickness)
    return prj.building(bid)


def test_scale_keeps_the_roofs_settings_true_to_its_shape():
    prj, b = _house()
    top0 = b.roof.top()
    prj.scale_items([b.id], [], 2.0, origin=(0.0, 0.0))
    s = prj.building(b.id)
    assert abs(s.roof.pitch_deg() - 30.0) < 1e-6 and abs(s.roof.spec.rise - 2 * b.roof.spec.rise) < 1e-9
    assert abs(s.roof.spec.overhang - 2 * b.roof.spec.overhang) < 1e-9
    top = s.roof.top()
    assert abs(top - 2 * top0) < 1e-6
    r = _rebuilt(prj, b.id)
    assert abs(r.roof.top() - top) < 1e-6 and abs(r.roof.pitch_deg() - 30.0) < 1e-6
    assert abs(r.roof.solid.volume() - s.roof.solid.volume()) < 1e-6


@pytest.mark.parametrize("spec", [RoofSpec("shed"), RoofSpec("gable", shift=1.5), RoofSpec("sawtooth")],
                         ids=["shed", "shifted gable", "sawtooth"])
@pytest.mark.parametrize("op", ["rotate 180", "rotate 90", "rotate 270", "mirror"])
def test_rotate_or_mirror_then_rebuild_keeps_the_roof_where_it_was(spec, op):
    prj, b = _house(spec)
    if op == "mirror":
        prj.mirror_items([b.id], [], (-1.0, 2.0), (11.0, 2.0), keep_original=False)  # across the ridge
    else:
        prj.rotate_items([b.id], [], float(op.split()[1]))
    moved = prj.building(b.id)
    r = _rebuilt(prj, b.id)
    assert np.allclose(sorted(map(tuple, np.round(r.roof.solid.vertices, 6))),
                       sorted(map(tuple, np.round(moved.roof.solid.vertices, 6))), atol=1e-5), op


@pytest.mark.parametrize("kind", ["gable", "hip", "flat"])
def test_a_type_roof_on_an_old_parapet_roof_covers_the_whole_building(kind):  # final review 5
    prj, b = _block()
    prj._face_edit(b.id, lambda s: ds.roof_solid(b.polygon, "roof_parapet", {"parapet": 1.0, "thick": 0.25}, 0.0, 6.0))
    nb = prj.set_roof(b.id, RoofSpec(kind))
    assert not nb.roof.outline.interiors and nb.roof.outline.area == pytest.approx(60.0, abs=1e-6)
    assert nb.roof.solid.is_closed()


def test_a_courtyard_keeps_its_hole_under_a_type_roof():
    prj = Project()
    ring = box(0, 0, 20, 20).difference(box(6, 6, 14, 14))
    b = prj.add_building(ring, 6.0, base_z=0.0)
    nb = prj.set_roof(b.id, RoofSpec("flat"))
    assert len(nb.roof.outline.interiors) == 1


def test_a_hand_made_roof_that_still_fits_after_a_height_change_says_nothing():  # final review 8
    prj, b = _house()
    prj.set_roof_locked(b.id, True)  # locked: it goes up with the eaves
    prj.roof_face_edit(b.id, lambda s: s)
    prj.set_building_height(b.id, 8.0)  # the eaves go up; the roof goes up with them and still fits
    nb = prj.building(b.id)
    assert nb.roof.spec.kind == "custom" and nb.roof.eave == pytest.approx(8.0)
    assert prj.last_roof_note == ""
