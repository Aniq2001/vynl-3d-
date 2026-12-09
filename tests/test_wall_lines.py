"""Lines drawn on walls, then the parts pushed in or pulled out (SketchUp's Line + Push/Pull on a wall): bent lines
from edge to edge, a level line round every wall, and a band of many facets moved as one ring with mitred corners.
Every result stays closed with its faces facing out (no reversed faces)."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper.modeling import regular_polygon
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import FaceError, Solid

SOUTH = (0, -1, 0)


def sound(s: Solid) -> bool:
    """Closed, every edge used once each way, and the faces face outwards."""
    return s.is_closed() and s.volume() > 0 and all(s._planar(f) for f in range(len(s.faces)))


@pytest.fixture
def block():
    return Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)


@pytest.fixture
def round16():
    return Solid.from_prism(regular_polygon((0, 0), 8.0, sides=16), 0.0, 10.0)


def walls_between(s, z0, z1):
    out = []
    for f in range(len(s.faces)):
        z = s.vertices[s.faces[f][0], 2]
        if abs(s.normal(f)[2]) < 0.1 and abs(z.min() - z0) < 1e-6 and abs(z.max() - z1) < 1e-6:
            out.append(f)
    return out


# ---------------------------------------------------------------- bent lines
def test_a_bent_line_from_the_floor_edge_and_back_cuts_out_a_door_that_pushes_in(block):
    wall = block.face_at((5, 0, 2), SOUTH)
    s = block.split_face(wall, (3, 0, 0), (3, 0, 2.2), (4, 0, 2.2), (4, 0, 0))
    assert sound(s) and len(s.faces) == 7
    door = s.face_at((3.5, 0, 1), SOUTH)
    assert s.area(door) == pytest.approx(2.2)
    t = s.push_pull(door, -0.3)
    assert sound(t) and t.volume() == pytest.approx(240 - 2.2 * 0.3)


def test_a_bent_line_across_a_wall_makes_a_stepped_band(block):
    wall = block.face_at((5, 0, 2), SOUTH)
    s = block.split_face(wall, (0, 0, 3), (5, 0, 3), (5, 0, 3.5), (10, 0, 3.5))
    assert sound(s) and len(s.faces) == 7
    top = s.face_at((2, 0, 3.6), SOUTH)
    assert s.area(top) == pytest.approx(5 * 1 + 5 * 0.5)


def test_a_line_that_stays_inside_the_face_does_not_split_it(block):
    wall = block.face_at((5, 0, 2), SOUTH)
    with pytest.raises(FaceError):
        block.split_face(wall, (3, 0, 1), (4, 0, 2))


# ---------------------------------------------------------------- a line round the walls
def test_a_line_round_a_many_sided_building_splits_every_facet(round16):
    s = round16.cut_walls(9.4)
    assert sound(s) and len(s.faces) == 2 + 32
    assert s.volume() == pytest.approx(round16.volume())
    assert len(walls_between(s, 9.4, 10.0)) == 16 and len(walls_between(s, 0.0, 9.4)) == 16


def test_a_line_round_at_a_height_no_wall_reaches_says_so(block):
    with pytest.raises(FaceError):
        block.cut_walls(7.0)


def test_a_line_round_only_some_faces(block):
    south = block.face_at((5, 0, 2), SOUTH)
    s = block.cut_walls(3.0, faces=[south])
    assert sound(s) and len(s.faces) == 7


# ---------------------------------------------------------------- the band moves as one ring
def test_the_band_of_a_many_sided_wall_is_one_soft_run(round16):
    s = round16.cut_walls(9.4)
    band = walls_between(s, 9.4, 10.0)
    assert sorted(s.wall_run(band[0], 25.0)) == sorted(band)
    assert s.wall_run(band[0], 20.0) == [band[0]]  # 16 sides fold 22.5°: hard under the default 20° Soften angle
    r24 = Solid.from_prism(regular_polygon((0, 0), 8.0, sides=24), 0.0, 10.0).cut_walls(9.4)
    band24 = walls_between(r24, 9.4, 10.0)
    assert sorted(r24.wall_run(band24[0], 20.0)) == sorted(band24)  # a Circle's 24 sides fold 15°: one surface
    lower = walls_between(s, 0.0, 9.4)
    assert sorted(s.wall_run(lower[3], 30.0)) == sorted(lower)


@pytest.mark.parametrize("d", [0.3, -0.3])
def test_pulling_the_top_band_out_or_in_moves_the_ring_with_mitred_corners(round16, d):
    s = round16.cut_walls(9.4)
    band = walls_between(s, 9.4, 10.0)
    t = s.push_pull(band, d)
    assert sound(t)
    a0 = regular_polygon((0, 0), 8.0, sides=16).area
    a1 = regular_polygon((0, 0), 8.0, sides=16).buffer(d, join_style="mitre", mitre_limit=10).area
    assert t.volume() == pytest.approx(a0 * 9.4 + a1 * 0.6, rel=1e-9)
    moved = walls_between(t, 9.4, 10.0)
    assert len(moved) == 16 and all(abs(t.normal(f)[2]) < 1e-9 for f in moved)  # still upright
    roof = t.face_at((0, 0, 10), (0, 0, 1))
    assert t.area(roof) == pytest.approx(a1)  # the roof grows (or shrinks) with the band: one flush top
    base, eaves, top = t.heights()
    assert (base, top) == (0.0, 10.0)
    assert t.footprint().area == pytest.approx(a0)  # the ground floor stays as it was


def test_a_middle_band_sticks_out_with_a_ledge_above_and_below(round16):
    s = round16.cut_walls(4.0).cut_walls(3.0)
    band = walls_between(s, 3.0, 4.0)
    assert len(band) == 16
    t = s.push_pull(band, 0.25)
    assert sound(t)
    a0 = regular_polygon((0, 0), 8.0, sides=16).area
    a1 = regular_polygon((0, 0), 8.0, sides=16).buffer(0.25, join_style="mitre", mitre_limit=10).area
    assert t.volume() == pytest.approx(a0 * 10 + (a1 - a0) * 1.0, rel=1e-9)
    assert sum(1 for f in range(len(t.faces)) if t.normal(f)[2] > 0.99) == 2  # the roof and the ledge
    assert sum(1 for f in range(len(t.faces)) if t.normal(f)[2] < -0.99) == 2  # the floor and the soffit


def test_a_box_band_all_round_meets_at_mitred_corners(block):
    s = block.cut_walls(3.5)
    band = s.band_faces(3.5, above=True)
    assert len(band) == 4
    t = s.push_pull(band, 0.25)
    assert sound(t) and t.volume() == pytest.approx(240 + (10.5 * 6.5 - 60) * 0.5)
    plinth = block.cut_walls(0.6)
    low = plinth.band_faces(0.6, above=False)
    p = plinth.push_pull(low, 0.1)
    assert sound(p) and p.footprint().area == pytest.approx(10.2 * 6.2)


def test_one_band_face_of_a_box_moves_alone_and_its_neighbours_stretch(block):
    s = block.cut_walls(3.5)
    front = s.face_at((5, 0, 3.8), SOUTH)
    assert s.wall_run(front, 20.0) == [front]  # the corners are 90°: hard
    t = s.push_pull(front, 0.4)
    assert sound(t) and t.volume() == pytest.approx(240 + 10 * 0.5 * 0.4)


def test_pushing_one_facet_that_a_line_split_leaves_its_neighbours(round16):
    wall = next(f for f in range(len(round16.faces)) if abs(round16.normal(f)[2]) < 0.1)
    c = round16.centroid(wall)
    s = round16.cut_walls(9.0, faces=[wall])
    top = s.face_at((c[0], c[1], 9.5), round16.normal(wall))
    assert s.wall_run(top, 25.0) == [top]  # the full-height facets beside it are not part of its band
    full = [f for f in walls_between(s, 0.0, 10.0)]
    assert len(full) == 15 and sorted(s.wall_run(full[5], 25.0)) == sorted(full)
    t = s.push_pull(top, -0.2)
    assert sound(t) and t.volume() < s.volume()


def test_pushing_the_band_too_far_in_is_refused(round16):
    s = round16.cut_walls(9.4)
    with pytest.raises(FaceError):
        s.push_pull(walls_between(s, 9.4, 10.0), -9.0)


def test_one_face_given_as_a_list_pushes_exactly_as_before(block):
    wall = block.face_at((5, 0, 2), SOUTH)
    a, b = block.push_pull(wall, 0.7), block.push_pull([wall], 0.7)
    assert np.allclose(a.vertices, b.vertices) and a.faces == b.faces


# ---------------------------------------------------------------- in the project: undo, redo, save and open
@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    p.add_building(regular_polygon((0, 0), 8.0, sides=16), 10.0, base_z=0.0)
    return p


def test_line_round_and_band_push_undo_redo_save_and_open(prj, tmp_path):
    b0 = prj.building(1)
    b = prj.line_round(1, 9.4)
    assert b.id == 1 and b.solid is not None and len(b.solid.faces) == 34
    b = prj.push_pull_band(1, 9.4, 0.3)
    assert sound(b.solid) and b.top_z == pytest.approx(10.0) and b.polygon.area == pytest.approx(b0.polygon.area)
    v = b.solid.volume()
    prj.save(tmp_path / "band.ptsm")
    back = Project.open(tmp_path / "band.ptsm").building(1)
    assert sound(back.solid) and back.solid.volume() == pytest.approx(v)
    assert len(back.solid.faces) == len(b.solid.faces)
    prj.undo()
    assert len(prj.building(1).solid.faces) == 34 and prj.building(1).solid.volume() == pytest.approx(
        b0.polygon.area * 10.0)
    prj.undo()
    assert prj.building(1).solid is None
    prj.redo()
    prj.redo()
    assert prj.building(1).solid.volume() == pytest.approx(v)


def test_push_pull_face_with_the_soften_angle_takes_the_whole_band(prj):
    prj.line_round(1, 9.4)
    s = prj.building(1).solid
    band = walls_between(s, 9.4, 10.0)
    c = s.centroid(band[0])
    one = prj.push_pull_face(1, c, s.normal(band[0]), 0.3, checkpoint=False, base=prj.building_pose([1]))
    prj.undo()
    prj.line_round(1, 9.4)
    ring = prj.push_pull_face(1, c, s.normal(band[0]), 0.3, soft=25.0)  # 16 sides fold 22.5°
    assert sound(one.solid) and sound(ring.solid) and ring.solid.volume() > one.solid.volume()
    assert len(walls_between(ring.solid, 9.4, 10.0)) == 16


def test_a_bent_line_on_a_wall_through_the_project(prj):
    s0 = Solid.from_prism(prj.building(1).polygon, 0.0, 10.0)
    wall = next(f for f in range(len(s0.faces)) if abs(s0.normal(f)[2]) < 0.1)
    P = s0.vertices[s0.faces[wall][0]]
    lo = P[P[:, 2] < 1].copy()
    a, d = lo[0], lo[1] - lo[0]
    path = [a + 0.3 * d, a + 0.3 * d + (0, 0, 2.1), a + 0.7 * d + (0, 0, 2.1), a + 0.7 * d]
    b = prj.split_face(1, s0.centroid(wall), s0.normal(wall), *path)
    assert sound(b.solid) and len(b.solid.faces) == 19
    door = b.solid.face_at((a + 0.5 * d + (0, 0, 1.0)), s0.normal(wall))
    b = prj.push_pull_face(1, b.solid.centroid(door), s0.normal(wall), -0.25)
    assert sound(b.solid) and b.solid.volume() < s0.volume()


def test_the_soffit_under_a_pulled_band_is_wall_not_floor(prj):
    from postterra_sketchmapper.outlines import FLOOR, WALL

    prj.line_round(1, 9.4)
    prj.push_pull_band(1, 9.4, 0.3)
    m = prj.building_mesh
    v, f = m.vertices, m.faces
    mid = v[f].mean(axis=1)
    soffit = (np.abs(mid[:, 2] - 9.4) < 1e-6) & (m.kinds != 1)
    assert soffit.any() and np.all(m.kinds[soffit] == WALL)
    assert np.all(m.kinds[mid[:, 2] < 1e-6] == FLOOR)


# ---------------------------------------------------------------- the Line tool's clicks and the lines drawn
def test_line_clicks_snap_to_edges_lock_level_and_stay_on_the_face():
    from postterra_sketchmapper.ui.facetools import line_point_on_face

    wall = box(0, 0, 10, 4)  # a wall in its own axes: u along it, v up
    assert line_point_on_face(wall, None, (0.2, 3.0), 0.4) == ((0.0, 3.0), "edge")
    assert line_point_on_face(wall, None, (5.0, 2.0), 0.4) == ((5.0, 2.0), "inside")
    assert line_point_on_face(wall, None, (12.0, 2.0), 0.4) == (None, None)
    # nearly level from the start: exactly level, ending where that level line meets the far edge
    assert line_point_on_face(wall, (0.0, 3.0), (9.8, 2.85), 0.4) == ((10.0, 3.0), "edge")
    # nearly upright: exactly upright, a corner inside the face
    assert line_point_on_face(wall, (3.0, 0.0), (3.08, 2.2), 0.4) == ((3.0, 2.2), "inside")
    # a whole number of snap steps from the last point
    assert line_point_on_face(wall, (3.0, 0.0), (4.3, 2.2), 0.4, step=0.5) == ((4.5, 2.0), "inside")
    # near a corner: on the corner
    assert line_point_on_face(wall, (5.0, 2.0), (9.85, 3.6), 0.4) == ((10.0, 4.0), "edge")


def test_a_hand_drawn_upright_or_level_line_comes_out_exact_with_the_snap_step_on():
    from postterra_sketchmapper.ui.facetools import LINE_LOCK_DEG, line_point_on_face

    wall = box(0, 0, 12, 6)
    assert LINE_LOCK_DEG == 10.0
    # up a door side, the mouse 0.3 m off upright (8°): exactly upright. The 0.5 m snap step made it 0.5 m off (14°)
    assert line_point_on_face(wall, (3.0, 0.0), (3.3, 2.2), 0.4, step=0.5) == ((3.0, 2.0), "inside")
    assert line_point_on_face(wall, (3.0, 0.0), (3.3, 2.2), 0.4) == ((3.0, 2.2), "inside")
    # across, 0.35 m off level (4.5°): exactly level
    assert line_point_on_face(wall, (0.0, 3.0), (4.4, 3.35), 0.4, step=0.5) == ((4.5, 3.0), "inside")
    # a line leaning more than that is drawn as it leans
    assert line_point_on_face(wall, (3.0, 0.0), (4.0, 2.2), 0.4) == ((4.0, 2.2), "inside")


def test_the_lines_of_a_shaped_building_hide_soft_folds_and_show_drawn_lines():
    from postterra_sketchmapper.ui.facetools import solid_edge_lines

    def count(lines):
        return sum(len(pl) - 1 for pl in lines)

    block = Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)
    assert count(solid_edge_lines(block)) == 12  # a box: its 12 edges
    cut = block.cut_walls(3.0)
    assert count(solid_edge_lines(cut)) == 12 + 4 + 4  # the line round (4) splits the 4 corner lines in two
    r24 = Solid.from_prism(regular_polygon((0, 0), 8.0, sides=24), 0.0, 10.0)
    lines = solid_edge_lines(r24)
    assert count(lines) == 48 and len(lines) == 2  # a round wall: the roof and floor rings, no fold lines
    assert count(solid_edge_lines(r24, soft_deg=10.0)) == 72  # under a smaller Soften angle the folds show
    z = np.vstack(lines)[:, 2]
    assert z.min() >= 0.0 and np.all(np.abs(np.vstack(lines) - 0) < 20)  # lifted off the faces, never underground


def test_the_around_command_is_listed():
    from postterra_sketchmapper import cad

    spec = cad.resolve_command("band")
    assert spec is not None and spec.name == "around" and cad.resolve_command("around") is spec
