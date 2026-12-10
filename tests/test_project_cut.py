"""Project.cut_shape: a Cut in one Undo step, saved with the building, keeping the building's own textures."""
import time

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import roofs
from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import Solid

SOUTH = (0.0, -1.0, 0.0)


def ring(centre, r):
    c = wc.circle_outline(centre, r)
    return np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    return p


def brick():
    img = np.zeros((8, 8, 3), np.uint8)
    img[::2] = (180, 60, 40)
    return img


def test_project_cut_is_one_undo_step_keeps_textures_and_saves(prj, tmp_path):
    prj.set_surface_texture("walls", brick(), 2.0, 2.0, "Brick", building_ids=[1])
    n = len(prj._undo)
    b = prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    assert b.id == 1 and len(prj._undo) == n + 1 and b.roof_z == pytest.approx(6.0)
    bricks = [o for o in prj.model_objects() if "Brick" in o.name]
    assert bricks
    def low_sides(o):  # triangles from the front (y 0) to the bottom (y 0.3) in the lower half of the hole
        T = o.vertices[o.faces]
        return np.any((T[..., 1].min(1) < 0.01) & (T[..., 1].max(1) > 0.29) & (T[..., 2].max(1) < 2.5))

    assert any(low_sides(o) for o in bricks)  # the hole's sides that face up are brick, not roof
    prj.save(tmp_path / "c.ptsm")
    assert len(Project.open(tmp_path / "c.ptsm").building(1).solid.zones) == 1
    prj.undo()
    assert prj.building(1).solid is None
    prj.redo()
    assert len(prj.building(1).solid.zones) == 1


def test_depth_zero_keeps_the_shape_as_its_own_face(prj):
    b = prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), 0.0)
    assert len(b.solid.faces) == 7 and [z.depth for z in b.solid.zones] == [0.0]  # Push/Pull takes it along later
    assert Polygon(b.polygon).area == pytest.approx(80.0)


def test_a_through_cut_from_the_project(prj):
    b = prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), 0.0, through=True)
    assert b.solid.is_closed() and b.solid.zones[0].through and b.roof_z == pytest.approx(6.0)


# =========================================================================== cuts come back after a roof change
from postterra_sketchmapper import designs as ds  # noqa: E402


def rect3d(a, b):
    c = wc.square_outline(a, b)
    return np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])


def roof_ring(centre, r):
    c = wc.circle_outline(centre, r)
    return np.column_stack([c, np.full(len(c), 6.0)])


def hip_volume_without_cuts():
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    return roofs.whole(ds.apply_roof(p, "roof_hip", 1)).volume()


def test_a_designs_roof_keeps_the_cuts(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    prj.cut_shape(1, (2, 0, 1), SOUTH, rect3d((1.5, 0), (2.5, 2.1)), -0.3)
    s = prj.building(1).solid
    v = s.volume()
    b = ds.apply_roof(prj, "roof_hip", 1)
    # the roof is a piece of its own on the walls (roofs.py): the walls keep their cuts as they are, nothing is re-cut
    assert prj.last_recut == (0, 0) and b.solid is s and len(b.solid.zones) == 2 and roofs.whole(b).is_closed()
    assert hip_volume_without_cuts() - roofs.whole(b).volume() == pytest.approx(480 - v, rel=1e-3)


def test_a_roof_with_no_cuts_says_none(prj):
    b = ds.apply_roof(prj, "roof_hip", 1)
    assert prj.last_recut == (0, 0) and not (b.solid is not None and b.solid.zones)


def test_a_cut_on_the_old_flat_top_stays_under_the_new_roof(prj):
    prj.cut_shape(1, (5, 4, 6), (0, 0, 1), roof_ring((5, 4), 1), -0.3)
    s = prj.building(1).solid
    b = ds.apply_roof(prj, "roof_hip", 1)
    assert prj.last_recut == (0, 0) and b.solid is s and len(b.solid.zones) == 1
    assert b.roof.eave == pytest.approx(6.0)  # the roof sits on the walls' top, over the cut


def test_undo_after_a_roof_brings_back_the_old_roof_and_cuts(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    ds.apply_roof(prj, "roof_hip", 1)
    prj.undo()
    assert prj.building(1).solid.zones and prj.building(1).top_z == pytest.approx(6.0)


def test_make_block_drops_the_cuts(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    assert prj.make_block(1).solid is None


def test_cuts_follow_a_move_and_a_mirror_then_come_back_after_a_roof(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    prj.move_buildings([1], 5.0, 1.0)
    new, _ = prj.mirror_items([1], [], (0, -100), (0, 100))
    b = ds.apply_roof(prj, "roof_hip", new[0])
    assert prj.last_recut == (0, 0) and roofs.whole(b).is_closed()  # the walls keep the cut, as it was
    mid = b.solid.zones[0].outline.mean(axis=0)
    assert mid[0] == pytest.approx(-10.0, abs=0.01) and mid[1] == pytest.approx(1.0, abs=0.01)


def roof_in_the_hole(prj, centre=(5, 3), r=1.0):
    """Faces of the hole's lower half that face up and count as roof (the roof's colour) in building 1."""
    s = prj.building(1).solid
    roof = s.roof_faces()
    hit = 0
    for f in range(len(s.faces)):
        c, n = s.centroid(f), s.normal(f)
        if roof[f] and n[2] > 0.2 and abs(c[0] - centre[0]) < r and c[2] < centre[1] and c[1] > 1e-6:
            hit += 1
    return hit


def test_a_cut_pushed_deeper_later_keeps_its_sides_as_wall(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    assert roof_in_the_hole(prj) == 0
    prj.push_pull_face(1, (5, 0.3, 3), SOUTH, -0.4)  # its back, 0.4 m deeper
    (z,) = prj.building(1).solid.zones
    assert z.depth == pytest.approx(-0.7) and roof_in_the_hole(prj) == 0


def test_a_shape_kept_as_a_face_then_pushed_keeps_its_sides_as_wall(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), 0.0)  # a click without moving: a face of its own
    prj.push_pull_face(1, (5, 0, 3), SOUTH, -0.3)  # as the Cut's message says: Push/Pull it in later
    (z,) = prj.building(1).solid.zones
    assert z.depth == pytest.approx(-0.3) and roof_in_the_hole(prj) == 0


def test_a_bump_pulled_further_keeps_its_top_and_sides_as_wall(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), 0.2)
    prj.push_pull_face(1, (5, -0.2, 3), SOUTH, 0.3)
    (z,) = prj.building(1).solid.zones
    assert z.depth == pytest.approx(0.5)
    s = prj.building(1).solid
    roof = s.roof_faces()
    ups = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.2 and s.centroid(f)[1] < -1e-6]
    assert ups and not roof[ups].any()


def test_pushing_another_face_leaves_the_cuts_alone(prj):
    prj.cut_shape(1, (5, 0, 3), SOUTH, ring((5, 3), 1), -0.3)
    prj.push_pull_face(1, (5, 8, 3), (0.0, 1.0, 0.0), 0.5)  # the north wall
    (z,) = prj.building(1).solid.zones
    assert z.depth == pytest.approx(-0.3) and roof_in_the_hole(prj) == 0


@pytest.fixture(scope="module")
def many_round_cuts():
    """A 40 m wall with 12 round windows (a cut solid of some 1 300 faces and 12 cut zones)."""
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 40, 8), 9.0, base_z=0.0)
    for k in range(12):
        cx = 1.5 + k * 3.0
        p.cut_shape(1, (cx, 0, 3.0), SOUTH, ring((cx, 3.0), 0.6), -0.3)
    return p.building(1).solid


def test_the_look_of_many_round_cuts_is_worked_out_quickly(many_round_cuts):
    s = many_round_cuts

    def best(zones):
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            Solid(s.vertices, s.faces, zones).roof_faces()
            times.append(time.perf_counter() - t0)
        return min(times)

    plain, zoned = best(None), best(s.zones)
    assert zoned < 1.4 * plain + 0.01, f"{zoned:.3f} s with the 12 cuts' look against {plain:.3f} s without"
    roof = Solid(s.vertices, s.faces, s.zones).roof_faces()
    ups = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.2 and s.centroid(f)[1] > 1e-6
           and s.centroid(f)[2] < 8.9]
    assert len(ups) > 100 and not roof[ups].any()  # every hole's lower sides still look like the wall
