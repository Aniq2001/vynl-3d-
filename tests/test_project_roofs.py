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
def test_wall_height_change_refits_a_parametric_roof():
    prj, b = _house()
    prj.set_building_height(b.id, 8.0)
    nb = prj.buildings[0]
    assert nb.roof.eave == pytest.approx(8.0) and nb.roof.spec.kind == "gable"
    assert nb.roof.spec.rise == pytest.approx(b.roof.spec.rise)
    assert nb.top_z == pytest.approx(nb.roof.top())


def test_a_wall_pushed_out_refits_the_roof():
    prj, b = _house()
    prj.push_pull_wall(b.id, 0, _edge_at_x(b.polygon, 10.0), 2.0)
    r = prj.buildings[0].roof
    assert r.spec.kind == "gable" and r.solid.vertices[:, 0].max() == pytest.approx(12.0 + 0.4)


def test_a_roof_that_no_longer_fits_stays_and_says_so():
    prj, b = _house(RoofSpec("drawn", ridge=((2, 3, 8.0), (8, 3, 8.0))))
    prj.push_pull_wall(b.id, 0, _edge_at_x(b.polygon, 10.0), -7.0)  # the east wall in past the ridge's end
    r = prj.buildings[0].roof
    assert r.spec.kind == "custom" and r.spec.from_kind == "drawn"
    assert "no longer fits the walls" in prj.last_roof_note
    assert np.allclose(r.solid.vertices, b.roof.solid.vertices)  # it stays as it was
    prj._rebuild()  # and says so once, not on every later change
    assert prj.last_roof_note == ""
