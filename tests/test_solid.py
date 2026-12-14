"""Buildings made of faces, like SketchUp: every operation keeps the model closed and gives the expected volume."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper.solid import FaceError, Solid, envelope_facets


def volume(s: Solid) -> float:
    return s.volume()


def closed(s: Solid) -> bool:
    return s.is_closed()


def roof(s: Solid) -> int:
    return s.face_at((5, 3, s.bounds[1][2]), (0, 0, 1))


@pytest.fixture
def block():
    return Solid.from_prism(box(0, 0, 10, 6), 0.0, 4.0)


def test_a_block_is_a_closed_box_with_six_faces(block):
    assert len(block.faces) == 6 and closed(block)
    assert volume(block) == pytest.approx(240.0)
    assert block.heights() == (0.0, 4.0, 4.0) and block.footprint().area == pytest.approx(60.0)


def test_a_courtyard_block_has_walls_facing_the_courtyard():
    s = Solid.from_prism(box(0, 0, 20, 20).difference(box(5, 5, 15, 15)), 0.0, 3.0)
    assert closed(s) and volume(s) == pytest.approx(300 * 3.0)
    assert s.footprint().area == pytest.approx(300.0)


def test_pulling_the_roof_stretches_the_walls(block):
    s = block.push_pull(roof(block), 2.0)
    assert len(s.faces) == 6 and closed(s) and volume(s) == pytest.approx(360.0)
    s = block.push_pull(block.face_at((5, 0, 2), (0, -1, 0)), 3.0)  # the south wall out
    assert len(s.faces) == 6 and closed(s) and volume(s) == pytest.approx(10 * 9 * 4)


def test_a_rectangle_drawn_on_the_roof_pulls_up_into_a_tower(block):
    s = block.draw_on_face(roof(block), [(2, 2, 4), (5, 2, 4), (5, 4, 4), (2, 4, 4)])
    assert len(s.faces) == 7 and closed(s)
    tower = s.face_at((3.5, 3, 4), (0, 0, 1))
    t = s.push_pull(tower, 3.0)
    assert closed(t) and len(t.faces) == 11 and volume(t) == pytest.approx(240 + 6 * 3)
    assert t.heights() == (0.0, 4.0, 7.0)


def test_a_rectangle_on_a_wall_pushes_in_as_a_recess(block):
    s = block.draw_on_face(block.face_at((5, 0, 2), (0, -1, 0)), [(3, 0, 1), (6, 0, 1), (6, 0, 3), (3, 0, 3)])
    s = s.push_pull(s.face_at((4, 0, 2), (0, -1, 0)), -0.5)
    assert closed(s) and volume(s) == pytest.approx(240 - 3 * 2 * 0.5)


def test_a_line_across_the_roof_then_lifting_it_makes_a_gable(block):
    s = block.split_face(roof(block), (0, 3, 4), (10, 3, 4))
    assert len(s.faces) == 7 and closed(s)
    a, b, dist = s.nearest_edge((5, 3, 4))
    assert dist == pytest.approx(0.0, abs=1e-9)
    g = s.move_vertices([a, b], (0, 0, 2))
    assert closed(g) and volume(g) == pytest.approx(240 + 6 * 2 / 2 * 10)
    assert g.heights() == (0.0, 4.0, 6.0) and all(g._planar(f) for f in range(len(g.faces)))


def test_pushing_half_the_roof_down_lowers_its_walls_and_leaves_a_step(block):
    s = block.split_face(roof(block), (5, 0, 4), (5, 6, 4))
    half = s.face_at((2, 3, 4), (0, 0, 1))
    t = s.push_pull(half, -1.5)
    assert closed(t) and volume(t) == pytest.approx(240 - 5 * 6 * 1.5)


def test_offset_makes_a_ring_and_an_inner_face(block):
    s = block.offset_face(roof(block), 1.0)
    inner = s.face_at((5, 3, 4), (0, 0, 1))
    assert closed(s) and s.area(inner) == pytest.approx(8 * 4)
    t = s.push_pull(inner, -0.5)  # a parapet all round
    assert closed(t) and volume(t) == pytest.approx(240 - 32 * 0.5)


def test_a_roof_from_two_planes_is_a_gable_on_walls_that_follow_it():
    facets = [(box(0, 0, 10, 3), (0.0, 2 / 3, 4.0)), (box(0, 3, 10, 6), (0.0, -2 / 3, 8.0))]
    s = Solid.from_roof(box(0, 0, 10, 6), 0.0, facets)
    assert closed(s) and volume(s) == pytest.approx(300.0)
    assert s.heights() == pytest.approx((0.0, 4.0, 6.0)) and s.footprint().area == pytest.approx(60.0)


def test_the_lowest_of_the_roof_planes_makes_hip_roofs_that_stay_closed():
    planes = [(0, 0.5, 3.0), (0, -0.5, 6.0), (0.5, 0, 3.0), (-0.5, 0, 8.0)]  # up from S, N, W and E
    facets = envelope_facets(box(0, 0, 10, 6), planes)
    assert len(facets) == 4 and sum(p.area for p, _ in facets) == pytest.approx(60.0)
    s = Solid.from_roof(box(0, 0, 10, 6), 0.0, facets)
    assert closed(s) and s.heights() == pytest.approx((0.0, 3.0, 4.5))
    ell = Polygon([(0, 0), (12, 0), (12, 5), (5, 5), (5, 10), (0, 10)])
    s = Solid.from_roof(ell, 0.0, envelope_facets(ell, planes))
    assert closed(s) and volume(s) > 0
    valley = envelope_facets(box(0, 0, 10, 6), [(0, -0.3, 5.0), (0, 0.3, 3.2)], upper=True)
    assert closed(Solid.from_roof(box(0, 0, 10, 6), 0.0, valley))


def test_mirroring_keeps_the_faces_facing_out_and_saving_keeps_it_all(block):
    m = block.transformed(np.diag([-1.0, 1.0, 1.0, 1.0]))
    assert closed(m) and volume(m) == pytest.approx(240.0)
    back = Solid.from_dict(block.to_dict())
    assert back.faces == block.faces and np.allclose(back.vertices, block.vertices)


def test_impossible_edits_say_why(block):
    with pytest.raises(FaceError, match="whole building"):  # pushed past its own floor: nothing left
        block.push_pull(roof(block), -5.0)
    with pytest.raises(FaceError, match="edge"):
        block.split_face(roof(block), (3, 2, 4), (6, 2, 4))
    with pytest.raises(FaceError, match="too small"):
        block.offset_face(roof(block), 4.0)


def test_every_triangle_belongs_to_a_face(block):
    s = block.draw_on_face(roof(block), [(2, 2, 4), (5, 2, 4), (5, 4, 4), (2, 4, 4)])
    v, f, owner = s.triangles()
    assert set(owner) == set(range(len(s.faces))) and len(v) == len(s.vertices)


def test_roof_pieces_at_different_heights_are_joined_by_walls():
    fp = box(10, 50, 40, 70)
    tower = box(28, 58, 40, 70)
    s = Solid.from_facets(fp, 0.0, [(fp.difference(tower), (0, 0, 8.0)), (tower, (0, 0, 24.0))])
    assert closed(s) and volume(s) == pytest.approx(30 * 20 * 8 + 12 * 12 * 16)
    assert s.heights() == (0.0, 8.0, 24.0) and s.footprint().area == pytest.approx(600.0)
    # a sloping piece next to a flat one that it crosses halfway along their shared edge
    left, right = box(0, 0, 5, 10), box(5, 0, 10, 10)
    s = Solid.from_facets(box(0, 0, 10, 10), 0.0, [(left, (0, 0, 5.0)), (right, (0, 0.4, 3.0))])
    assert closed(s) and volume(s) == pytest.approx(50 * 5 + 50 * (3 + 2))
    # pieces that overlap a little or leave a sliver still give a closed building
    s = Solid.from_facets(box(0, 0, 10, 10), 0.0, [(box(0, 0, 5.2, 10), (0, 0, 6.0)), (box(5, 0, 9.9, 10), (0, 0, 4.0))])
    assert closed(s) and s.footprint().area == pytest.approx(100.0)
