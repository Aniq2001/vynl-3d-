"""Faces from free lines, and surfaces given a thickness (face_make.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import csg
from postterra_sketchmapper import face_make as fm
from postterra_sketchmapper import lines3d as ln
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project

SQ = np.array([[0.0, 0, 2], [6, 0, 2], [6, 4, 2], [0, 4, 2]])
UP = np.array([[0.0, 0, 0], [3, 3, 0], [3, 3, 5], [0, 0, 5]])  # an upright one, across both axes


def draw(prj, points, closed=False):
    prj.checkpoint()
    got = fm.auto_face(prj, points, closed)
    return got if got is not None else ln.add_lines(prj, [(points, closed)])


def area(m):
    return fm.face_of(m)[1].area


def closed_volume(m):
    from postterra_sketchmapper.solid_ops import _closed

    V, F = m.world_mesh()
    assert _closed(V, F)
    return csg.mesh_volume(V, F)


@pytest.mark.parametrize("loop, size", [(SQ, 24), (UP, 5 * 18 ** 0.5)])
def test_a_closed_flat_loop_is_a_face_and_a_crooked_one_stays_lines(loop, size):
    prj = Project()
    got = draw(prj, loop, True)
    m = prj.model(got["faces"][0])
    assert got["what"] == "face" and len(prj.models) == 1 and area(m) == pytest.approx(size)
    assert np.allclose(sorted(map(tuple, m.world_mesh()[0])), sorted(map(tuple, loop)))
    bent = loop.copy()
    bent[2] += [0.3, -0.5, 0.4]
    assert ln.is_lines(draw(prj, bent, True)) and len(prj.models) == 2


def test_lines_drawn_one_by_one_close_into_a_face():
    prj = Project()
    for i in range(3):
        assert ln.is_lines(draw(prj, SQ[[i, i + 1]]))
    got = draw(prj, SQ[[3, 0]])
    assert got["what"] == "face" and [m.id for m in prj.models] == got["faces"] and area(prj.models[0]) == 24
    # three more lines on one of its sides: the next face, and the first one stays
    got = draw(prj, np.array([[6.0, 0, 2], [9, 0, 2], [9, 4, 2], [6, 4, 2]]))
    assert got["what"] == "face" and len(prj.models) == 2 and area(prj.model(got["faces"][0])) == 12
    # and one standing on the middle of that side
    got = draw(prj, np.array([[9.0, 1, 2], [9, 1, 4], [9, 3, 4], [9, 3, 2]]))
    assert area(prj.model(got["faces"][0])) == pytest.approx(4)
    assert ln.is_lines(draw(prj, [[20, 0, 0], [21, 0, 0]]))


def test_a_loop_inside_a_face_is_cut_out_of_it_and_one_round_it_gets_a_hole():
    prj = Project()
    a = prj.model(draw(prj, SQ, True)["faces"][0])
    got = draw(prj, [[1, 1, 2], [2, 1, 2], [2, 2, 2], [1, 2, 2]], True)
    assert got["what"] == "cut" and area(prj.model(a.id)) == pytest.approx(23)
    assert len(fm.face_of(prj.model(a.id))[1].interiors) == 1
    got = draw(prj, [[-1, -1, 2], [8, -1, 2], [8, 5, 2], [-1, 5, 2]], True)
    assert area(prj.model(got["faces"][0])) == pytest.approx(54 - 24)
    assert draw(prj, SQ + [0, 0, 1], True)["what"] == "face"  # another height: on its own
    assert draw(prj, SQ + [0, 0, 1], True) == {"faces": [], "what": "there"}


def test_a_line_across_a_face_splits_it_and_keeps_its_paint():
    prj = Project()
    a = prj.model(draw(prj, SQ, True)["faces"][0])
    prj.set_model_color(a.id, (9, 8, 7))
    got = draw(prj, [[2, 0, 2], [2, 4, 2]])
    assert got["what"] == "split" and got["faces"][0] == a.id
    sizes = [area(prj.model(i)) for i in got["faces"]]
    assert sizes == pytest.approx([16, 8]) and all(prj.model(i).color == (9, 8, 7) for i in got["faces"])
    V = np.vstack([prj.model(i).world_mesh()[0] for i in got["faces"]])
    assert np.allclose(np.unique(np.round(V[:, 0], 12)), [0, 2, 6], atol=1e-9)
    prj.undo()
    assert len(prj.models) == 1 and area(prj.models[0]) == 24


def test_make_face_from_selected_lines():
    prj = Project()
    ids = [ln.add_lines(prj, [(SQ[[i, (i + 1) % 4]], False)]).id for i in range(4)]
    hole = ln.add_lines(prj, [([[1, 1, 2], [2, 1, 2], [2, 2, 2], [1, 2, 2]], True)]).id
    spare = ln.add_lines(prj, [([[0, 0, 2], [0, 0, 9]], False)]).id
    undo = len(prj._undo)
    got = fm.make_faces(prj, [*ids, hole, spare])
    assert len(got["faces"]) == 1 and got["lines_left"] == 1 and len(prj._undo) == undo + 1
    assert area(prj.model(got["faces"][0])) == pytest.approx(23) and prj.model(spare) is not None
    assert prj.model(hole) is None
    with pytest.raises(ValueError, match="do not close"):
        fm.make_faces(prj, [spare])
    with pytest.raises(ValueError, match="Select 3D lines"):
        fm.make_faces(prj, got["faces"])
    bent = ln.add_lines(prj, [([[0, 0, 0], [5, 0, 0], [5, 5, 3], [0, 5, 0]], True)])
    with pytest.raises(ValueError, match="not flat"):
        fm.make_faces(prj, [bent.id])


def test_a_wire_box_makes_six_faces_and_a_grid_its_cells():
    prj = Project()
    prj.add_building(box(0, 0, 3, 2), 4.0)
    runs = fm.edges_of(prj, "b", prj.buildings[0].id)
    assert sum(len(ln.segments([r])[0]) for r in runs) == 12
    m = ln.add_lines(prj, runs)
    got = fm.make_faces(prj, [m.id])
    assert sorted(round(area(prj.model(i)), 6) for i in got["faces"]) == [6, 6, 8, 8, 12, 12]
    grid = [([[x, 0, 1], [x, 3, 1]], False) for x in range(4)] + [([[0, y, 1], [3, y, 1]], False) for y in range(4)]
    m = ln.add_lines(prj, grid)  # crossing lines, no corner where they cross
    got = fm.make_faces(prj, [m.id])
    assert len(got["faces"]) == 9 and all(area(prj.model(i)) == pytest.approx(1) for i in got["faces"])


def test_thickness_makes_a_closed_solid_either_way():
    prj = Project()
    a = prj.model(draw(prj, SQ, True)["faces"][0])
    draw(prj, [[1, 1, 2], [2, 1, 2], [2, 2, 2], [1, 2, 2]], True)
    assert closed_volume(prj.model(fm.thicken(prj, [a.id], 0.5)["ids"][0])) == pytest.approx(23 * 0.5)
    assert prj.model(a.id).bounds()[1][2] == pytest.approx(2.5)
    with pytest.raises(ValueError, match="closed solid already"):
        fm.thicken(prj, [a.id], 0.5)
    prj.undo()
    fm.thicken(prj, [a.id], -0.5)
    assert closed_volume(prj.model(a.id)) == pytest.approx(11.5) and prj.model(a.id).bounds()[0][2] == pytest.approx(1.5)
    for bad in (0, float("nan")):
        with pytest.raises(ValueError):
            fm.thicken(prj, [prj.models[1].id], bad)


def test_a_bent_surface_gets_the_same_thickness_everywhere_and_keeps_its_picture():
    prj = Project()
    V = np.array([[0.0, 0, 0], [4, 0, 0], [4, 5, 0], [0, 5, 0], [0, 0, 3], [0, 5, 3]])  # a floor and a wall
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 0, 3], [3, 5, 4]])  # the wall's second one is turned round on purpose
    img = np.full((4, 4, 3), 90, np.uint8)
    uv = V[:, :2] / 4 + V[:, 2:] / 3
    m = prj._add_geo_model("L", [MeshPart(vertices=V, faces=F, uv=uv, image=img, color=(200, 200, 200), name="x")], "")
    fm.thicken(prj, [m.id], 0.2)
    m = prj.model(m.id)
    assert closed_volume(m) == pytest.approx(0.2 * 5 * (4 + 3 - 0.2))  # mitred at the fold
    assert [p.image is not None for p in m.parts] == [True, False] and m.parts[1].color == (90, 90, 90)
    top = m.parts[0]
    W = m._to_world(top.vertices)
    low = np.abs(W[:, 2]) < 1e-9
    assert np.allclose(top.uv[low], (W[:, :2] / 4 + W[:, 2:] / 3)[low])


def test_a_painted_face_keeps_its_picture_in_place_when_cut():
    from postterra_sketchmapper.design_materials import painted

    prj = Project()
    m = prj.model(draw(prj, SQ, True)["faces"][0])
    rng = np.random.default_rng(1).integers(0, 255, (8, 8, 3)).astype(np.uint8)
    m.parts = [painted(m.parts[0], image=rng, tile=(2.0, 2.0))]
    P, uv = m._to_world(m.parts[0].vertices), m.parts[0].uv
    k = np.linalg.lstsq(np.column_stack([P[:, :2], np.ones(len(P))]), uv, rcond=None)[0]
    draw(prj, [[2, 0, 2], [3, 4, 2]])
    for m in prj.models:
        P = m._to_world(m.parts[0].vertices)
        assert np.allclose(np.column_stack([P[:, :2], np.ones(len(P))]) @ k, m.parts[0].uv, atol=1e-6)


def test_locked_and_hidden_faces_are_left_alone():
    prj = Project()
    prj.add_layer("L")
    m = prj.model(draw(prj, SQ, True)["faces"][0])
    prj.move_to_layer([], [m.id], "L")
    prj.set_layer_locked("L", True)
    draw(prj, [[1, 1, 2], [2, 1, 2], [2, 2, 2], [1, 2, 2]], True)
    assert area(prj.model(m.id)) == 24
    with pytest.raises(ValueError, match="locked"):
        fm.thicken(prj, [m.id], 1)
