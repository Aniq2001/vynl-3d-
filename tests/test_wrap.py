"""Stickers that wrap round a building's corners and over its roof edge, like vinyl."""
import numpy as np
import pytest
import trimesh
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.wrap import wrap_decal

BLOCK = box(0, 0, 10, 6)  # a 10 x 6 m building, 0 to 8 m high; its south wall faces -Y


def area(d):
    return trimesh.Trimesh(d.vertices, d.faces, process=False).area


def on_south(d):
    return np.isclose(d.vertices[:, 1], -0.01)


def on_east(d):
    return np.isclose(d.vertices[:, 0], 10.01)


def test_a_sticker_by_a_corner_wraps_round_it_and_keeps_its_size():
    # 4 x 2 m, centred 1 m before the south-east corner: 3 m (x 7..10) stay on the south wall, 1 m goes round
    d = wrap_decal(BLOCK, 0, 8, center=(9, 0, 4), normal=(0, -1, 0), width=4, height=2, offset=0.01)

    assert area(d) == pytest.approx(8.0, rel=1e-6)
    south, east = on_south(d), on_east(d)
    assert (south | east).all()
    assert d.vertices[south, 0].min() == pytest.approx(7.0) and d.vertices[east, 1].max() == pytest.approx(1.0)
    # the picture runs on across the corner: u is 3/4 of the way at the corner, 1 at the far end
    corner = south & np.isclose(d.vertices[:, 0], 10.0, atol=0.02)
    assert np.allclose(d.uv[corner, 0], 0.75) and d.uv[east, 0].max() == pytest.approx(1.0)


def test_a_sticker_in_the_middle_of_a_wall_is_like_before():
    d = wrap_decal(BLOCK, 0, 8, center=(5, 0, 4), normal=(0, -1, 0), width=4, height=2)
    assert area(d) == pytest.approx(8.0) and on_south(d).all()
    assert d.uv.min(0) == pytest.approx([0, 0]) and d.uv.max(0) == pytest.approx([1, 1])
    # the picture's right is the viewer's right (+x on a south wall) and its top is up, as with flat stickers
    assert np.allclose(d.uv[np.isclose(d.vertices[:, 0], 7.0), 0], 1.0)
    assert np.allclose(d.uv[np.isclose(d.vertices[:, 2], 5.0), 1], 1.0)


def test_it_wraps_round_an_inside_corner_too():
    l_shape = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    # on the wall x 4..10 at y = 4 (faces +Y), 1 m from the inside corner at (4, 4): seen from outside its right
    # runs towards that corner, so the last 1 m turns up the wall x = 4
    d = wrap_decal(l_shape, 0, 6, center=(5, 4, 3), normal=(0, 1, 0), width=4, height=2, offset=0.0)
    assert area(d) == pytest.approx(8.0, rel=1e-6)
    up_the_other_wall = np.isclose(d.vertices[:, 0], 4.0)
    assert up_the_other_wall.any() and d.vertices[up_the_other_wall, 1].max() == pytest.approx(5.0)


def test_it_wraps_past_the_point_where_the_ring_starts():
    # the footprint ring starts at (0, 0): a sticker over that corner still wraps
    d = wrap_decal(BLOCK, 0, 8, center=(0.5, 0, 4), normal=(0, -1, 0), width=3, height=2)
    assert area(d) == pytest.approx(6.0, rel=1e-6)
    west = np.isclose(d.vertices[:, 0], -0.01)
    assert west.any() and d.vertices[west, 1].max() == pytest.approx(1.0)


def test_the_top_folds_over_the_roof_edge():
    d = wrap_decal(BLOCK, 0, 8, center=(5, 0, 7.5), normal=(0, -1, 0), width=4, height=2, offset=0.01)
    assert area(d) == pytest.approx(8.0, rel=1e-6)
    roof = np.isclose(d.vertices[:, 2], 8.01)
    assert roof.any() and d.vertices[roof, 1].max() == pytest.approx(0.5)  # 0.5 m in from the edge
    assert all(BLOCK.buffer(1e-6).contains(Point(*v[:2])) for v in d.vertices[roof])


def test_below_the_ground_is_cut_off():
    d = wrap_decal(BLOCK, 0, 8, center=(5, 0, 0.5), normal=(0, -1, 0), width=4, height=2)
    assert area(d) == pytest.approx(6.0, rel=1e-6) and d.vertices[:, 2].min() == pytest.approx(0.0)


def test_a_turned_sticker_wraps_too():
    d = wrap_decal(BLOCK, 0, 8, center=(9.5, 0, 4), normal=(0, -1, 0), width=3, height=1, rotation_deg=30)
    assert area(d) == pytest.approx(3.0, rel=1e-6) and on_east(d).any()


def test_not_on_a_wall_means_not_wrapped():
    assert wrap_decal(BLOCK, 0, 8, center=(5, 3, 8), normal=(0, 0, 1), width=2, height=2) is None
    assert wrap_decal(BLOCK, 0, 8, center=(5, -3, 4), normal=(0, -1, 0), width=2, height=2) is None


def img(w=40, h=20):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = 255
    return a


def test_project_stickers_wrap_by_default_and_follow_the_building():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(BLOCK, height=8)
    st = prj.add_sticker(img(), center=(9, 0, 4), normal=(0, -1, 0), width=4)
    assert st.wrap and np.isclose(st.decal.vertices[:, 0], 10.01).any()  # round the corner

    prj.move_items([b.id], [], 100, 0)
    assert np.isclose(st.decal.vertices[:, 0], 110.01).any()  # still wrapped after the move

    prj.update_sticker(st, wrap=False)  # flat, as before: stops at the corner
    assert not np.isclose(st.decal.vertices[:, 0], 110.01).any()
    prj.undo()
    assert prj.stickers[0].wrap


def test_the_wrap_setting_is_saved(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(BLOCK, height=8)
    st = prj.add_sticker(img(), center=(9, 0, 4), normal=(0, -1, 0), width=4)
    prj.update_sticker(st, wrap=False)
    prj.save(tmp_path / "w.ptsm")
    again = Project.open(tmp_path / "w.ptsm")
    assert again.stickers[0].wrap is False
