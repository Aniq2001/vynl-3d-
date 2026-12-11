"""rectpoly: rectilinear polygons and their booleans (ported from SketchCraft core/src/rectpoly.rs tests and the pure
polygon cases of core/tests/room_boolean.rs)."""
import pytest

from postterra_sketchmapper.rectpoly import (
    Op,
    RectPolyError,
    area,
    bbox,
    boolean,
    boolean_single,
    contains,
    edges,
    is_rectilinear,
    label_point,
    offset,
    overlap_area,
    rect_poly,
    signed_area,
    simplify,
)


def sq(x0, y0, x1, y1):
    return rect_poly((x0, y0, x1, y1))


# --- rectpoly.rs in-file tests -------------------------------------------------------------------------------------


def test_union_of_overlapping_squares_is_an_l():
    r = boolean_single(sq(0, 0, 4, 4), sq(2, 2, 6, 6), Op.UNION)
    assert len(r) == 8
    assert abs(area(r) - 28.0) < 1e-9
    assert signed_area(r) > 0.0


def test_union_with_a_box_off_one_side_is_an_l():
    r = boolean_single(sq(0, 0, 4, 4), sq(2, 3, 4, 6), Op.UNION)
    assert len(r) == 6
    assert abs(area(r) - (16.0 + 2.0 * 2.0)) < 1e-9


def test_subtract_a_corner_leaves_an_l_and_an_edge_bite_a_notch():
    l_shape = boolean_single(sq(0, 0, 4, 4), sq(2, 2, 6, 6), Op.SUBTRACT)
    assert len(l_shape) == 6
    assert abs(area(l_shape) - 12.0) < 1e-9
    notch = boolean_single(sq(0, 0, 4, 4), sq(3, 1, 6, 3), Op.SUBTRACT)
    assert len(notch) == 8
    assert abs(area(notch) - 14.0) < 1e-9


def test_two_overlaps_make_a_t():
    bar = boolean_single(sq(0, 0, 6, 2), sq(2, 1, 4, 5), Op.UNION)
    assert len(bar) == 8
    assert abs(area(bar) - (12.0 + 2.0 * 3.0)) < 1e-9
    assert contains(bar, (3.0, 4.0)) and not contains(bar, (1.0, 4.0))


def test_a_box_covering_everything():
    r = boolean_single(sq(1, 1, 3, 3), sq(0, 0, 4, 4), Op.UNION)
    assert r == sq(0, 0, 4, 4)
    with pytest.raises(RectPolyError):
        boolean_single(sq(1, 1, 3, 3), sq(0, 0, 4, 4), Op.SUBTRACT)
    inner = boolean_single(sq(1, 1, 3, 3), sq(0, 0, 4, 4), Op.INTERSECT)
    assert abs(area(inner) - 4.0) < 1e-9


def test_disjoint_shapes_and_touching_edges():
    far = boolean(sq(0, 0, 2, 2), sq(5, 5, 7, 7), Op.UNION)
    assert len(far) == 2
    with pytest.raises(RectPolyError, match="split"):
        boolean_single(sq(0, 0, 2, 2), sq(5, 5, 7, 7), Op.UNION)
    # sharing a whole edge: one rectangle
    assert boolean_single(sq(0, 0, 2, 2), sq(2, 0, 5, 2), Op.UNION) == sq(0, 0, 5, 2)
    # sharing part of an edge: a step
    assert len(boolean_single(sq(0, 0, 2, 2), sq(2, 1, 5, 4), Op.UNION)) == 8
    # touching edges subtract nothing
    assert boolean_single(sq(0, 0, 2, 2), sq(2, 0, 5, 2), Op.SUBTRACT) == sq(0, 0, 2, 2)
    # only at a corner: refused
    with pytest.raises(RectPolyError, match="corner"):
        boolean(sq(0, 0, 2, 2), sq(2, 2, 4, 4), Op.UNION)


def test_through_the_middle_is_refused():
    with pytest.raises(RectPolyError, match="hole"):
        boolean_single(sq(0, 0, 6, 6), sq(2, 2, 4, 4), Op.SUBTRACT)
    with pytest.raises(RectPolyError, match="two"):
        boolean_single(sq(0, 0, 6, 4), sq(2, -1, 3, 5), Op.SUBTRACT)


def test_offset_simplify_and_labels():
    l_shape = boolean_single(sq(0, 0, 4, 4), sq(2, 2, 6, 6), Op.UNION)
    inner = offset(l_shape, -0.1)
    assert len(inner) == 8
    # inward by d: area - perimeter * d + d^2 * (convex corners - reflex corners) = 28 - 2.4 + 0.01 * 4
    assert abs(area(inner) - (28.0 - 2.4 + 0.04)) < 1e-9
    assert simplify([(0, 0), (2, 0), (4, 0), (4, 4), (0, 4)]) == sq(0, 0, 4, 4)
    assert label_point(sq(0, 0, 4, 2)) == (2.0, 1.0)
    # a U: the centroid is in the gap, the label is not
    u = boolean_single(sq(0, 0, 9, 6), sq(3, 2, 6, 7), Op.SUBTRACT)
    assert contains(u, label_point(u))


# --- the small helpers ---------------------------------------------------------------------------------------------


def test_helpers():
    assert bbox([(1, 2), (5, -1), (3, 7)]) == (1, -1, 5, 7)
    assert is_rectilinear(sq(0, 0, 2, 3)) and not is_rectilinear([(0, 0), (2, 0), (1, 2)])
    assert not is_rectilinear([(0, 0), (2, 0), (3, 3), (0, 2)])
    # clockwise in, counter-clockwise out; a repeated closing corner dropped
    assert simplify([(0, 0), (0, 4), (4, 4), (4, 0), (0, 0)]) == [(4, 0), (4, 4), (0, 4), (0, 0)]
    sides = [e.side() for e in edges(sq(0, 0, 4, 3))]
    assert sides == ["south", "east", "north", "west"]
    e = edges(sq(0, 0, 4, 3))[2]
    assert e.horizontal and e.v == 3 and (e.lo, e.hi) == (0, 4) and not e.fwd
    assert abs(overlap_area(sq(0, 0, 4, 4), sq(2, 1, 6, 3)) - 4.0) < 1e-12
    assert overlap_area(sq(0, 0, 2, 2), sq(2, 0, 4, 2)) == 0.0


# --- room_boolean.rs: the pure polygon parts (centre-line outlines) ---------------------------------------------------


def test_combining_overlapping_rooms_gives_an_eight_corner_outline():
    centre = boolean_single(sq(0, 0, 4, 4), sq(2, 2, 6, 6), Op.UNION)
    assert len(centre) == 8
    # walls 0.2 thick: the inside is 0.1 in all round
    inside = offset(centre, -0.1)
    assert abs(area(inside) - (28.0 - 0.1 * 24.0 + 0.01 * 4.0)) < 1e-9
    # the label sits inside the L, not in the notch
    cx, cy = label_point(inside)
    assert not (cx > 4.1 and cy < 1.9) and not (cx < 1.9 and cy > 4.1)


def test_subtracting_a_notch():
    centre = boolean_single(sq(0, 0, 4, 4), sq(3, 1, 6, 3), Op.SUBTRACT)
    assert len(centre) == 8
    assert abs(area(offset(centre, -0.1)) - (14.0 - 0.1 * 18.0 + 0.01 * 4.0)) < 1e-9
    # the notch has a wall line along x = 3
    assert any(not e.horizontal and abs(e.v - 3.0) < 1e-12 and (e.lo, e.hi) == (1, 3) for e in edges(centre))


def test_a_subtract_that_trims_a_corner_leaves_an_l():
    centre = boolean_single(sq(0, 0, 6, 6), sq(3, 3, 9, 9), Op.SUBTRACT)
    assert len(centre) == 6
    assert abs(signed_area(centre) - 27.0) < 1e-9


def test_boolean_refusals_say_why():
    room = sq(0, 0, 6, 6)
    with pytest.raises(RectPolyError, match="hole"):
        boolean_single(room, sq(2, 2, 4, 4), Op.SUBTRACT)
    with pytest.raises(RectPolyError, match="two"):
        boolean_single(room, sq(2, -2, 3, 8), Op.SUBTRACT)
    with pytest.raises(RectPolyError, match="nothing"):
        boolean_single(room, sq(-1, -1, 7, 7), Op.SUBTRACT)


def test_a_combined_outline_can_be_combined_again_and_cut():
    a = boolean_single(sq(0, 0, 4, 4), sq(2, 3, 4, 7), Op.UNION)  # a bay to the north on the east half
    b = boolean_single(a, sq(-2, 1, 1, 3), Op.UNION)  # and a bay to the west
    assert len(b) == 10
    assert abs(signed_area(b) - 26.0) < 1e-9
    c = boolean_single(b, sq(3, 5, 6, 8), Op.SUBTRACT)
    assert is_rectilinear(c) and abs(area(c) - (26.0 - 1.0 * 2.0)) < 1e-9


# Skipped from room_boolean.rs (the cases that are not pure polygon cases are ported, adapted, in test_rooms.py):
# - the Undo / redo snapshot parts: rectpoly is pure functions with nothing to undo.
# - wall-face, vertex and floor-face checks ("no wall left inside the overlap", "all faces flat", face counts):
#   SketchCraft builds meshes; here an outline is all there is, and the corner count and area cover the same ground.
