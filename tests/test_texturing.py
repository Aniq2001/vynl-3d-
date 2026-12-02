import numpy as np
import pytest
import trimesh

from vynl3d import texturing
from vynl3d.outlines import WALL, ROOF, FLOOR

# a 10 m x 6 m wall in the XZ plane, facing -Y, made of just two big triangles
WALL_V = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 6], [0, 0, 6]], float)
WALL_F = np.array([[0, 1, 2], [0, 2, 3]])


def mesh_area(v, f):
    return trimesh.Trimesh(v, f, process=False).area


def test_decal_on_large_wall_has_exact_sticker_area_and_full_uv_range():
    d = texturing.make_decal(WALL_V, WALL_F, center=(5, 0, 3), normal=(0, -1, 0), width=2, height=1)

    assert mesh_area(d.vertices, d.faces) == pytest.approx(2.0, rel=1e-6)
    assert d.uv.min(0) == pytest.approx([0, 0], abs=1e-9)
    assert d.uv.max(0) == pytest.approx([1, 1], abs=1e-9)
    assert d.vertices[:, 0].min() == pytest.approx(4) and d.vertices[:, 0].max() == pytest.approx(6)
    assert d.vertices[:, 2].min() == pytest.approx(2.5) and d.vertices[:, 2].max() == pytest.approx(3.5)


def test_decal_sits_slightly_in_front_of_the_surface():
    d = texturing.make_decal(WALL_V, WALL_F, center=(5, 0, 3), normal=(0, -1, 0), width=2, height=1, offset=0.01)

    assert np.allclose(d.vertices[:, 1], -0.01)


def test_decal_u_runs_to_the_viewers_right_and_v_runs_up():
    d = texturing.make_decal(WALL_V, WALL_F, center=(5, 0, 3), normal=(0, -1, 0), width=2, height=1)

    right = d.vertices[:, 0] > 5.9
    top = d.vertices[:, 2] > 3.4
    assert np.allclose(d.uv[right, 0], 1)
    assert np.allclose(d.uv[top, 1], 1)


def test_decal_is_clipped_at_the_edge_of_the_wall():
    d = texturing.make_decal(WALL_V, WALL_F, center=(9.5, 0, 3), normal=(0, -1, 0), width=2, height=1)

    assert mesh_area(d.vertices, d.faces) == pytest.approx(1.5, rel=1e-6)
    assert d.uv[:, 0].max() == pytest.approx(0.75)


def test_decal_does_not_go_through_to_the_back_of_a_thin_wall():
    slab = trimesh.creation.box(extents=[10, 0.3, 6])
    d = texturing.make_decal(slab.vertices, slab.faces, center=(0, -0.15, 0), normal=(0, -1, 0), width=2, height=1)

    assert mesh_area(d.vertices, d.faces) == pytest.approx(2.0, rel=1e-6)
    assert np.all(d.vertices[:, 1] < -0.15)


def test_decal_rotation_swaps_extents_at_90_degrees():
    d = texturing.make_decal(WALL_V, WALL_F, center=(5, 0, 3), normal=(0, -1, 0), width=2, height=1,
                             rotation_deg=90)

    ext = d.vertices.max(0) - d.vertices.min(0)
    assert ext[0] == pytest.approx(1) and ext[2] == pytest.approx(2)


def test_decal_on_dense_mesh_matches_area():
    grid = trimesh.creation.box(extents=[10, 0.2, 6]).subdivide().subdivide().subdivide()
    d = texturing.make_decal(grid.vertices, grid.faces, center=(1.3, -0.1, 0.7), normal=(0, -1, 0),
                             width=3, height=2, rotation_deg=20)

    assert mesh_area(d.vertices, d.faces) == pytest.approx(6.0, rel=1e-6)


def test_decal_with_nothing_underneath_is_empty():
    d = texturing.make_decal(WALL_V, WALL_F, center=(50, 0, 3), normal=(0, -1, 0), width=2, height=1)

    assert len(d.faces) == 0


def test_two_sided_decal_works_on_inside_out_faces():
    flipped = WALL_F[:, ::-1]  # normals now point +Y, away from a viewer at -Y

    one = texturing.make_decal(WALL_V, flipped, center=(5, 0, 3), normal=(0, -1, 0), width=2, height=1)
    two = texturing.make_decal(WALL_V, flipped, center=(5, 0, 3), normal=(0, -1, 0), width=2, height=1,
                               two_sided=True, offset=0.01)

    assert len(one.faces) == 0
    assert mesh_area(two.vertices, two.faces) == pytest.approx(2.0, rel=1e-6)
    assert np.allclose(two.vertices[:, 1], -0.01)  # still pushed towards the viewer


def test_box_uv_tiles_walls_by_metres():
    v, f, uv = texturing.box_uv(WALL_V, WALL_F, tile_w=2.0, tile_h=3.0)

    assert uv[:, 0].max() - uv[:, 0].min() == pytest.approx(5.0)  # 10 m / 2 m
    assert uv[:, 1].max() - uv[:, 1].min() == pytest.approx(2.0)  # 6 m / 3 m
    assert len(v) == len(uv) == 3 * len(f)


def test_box_uv_uses_plan_coordinates_on_roofs():
    roof_v = np.array([[0, 0, 5], [4, 0, 5], [4, 8, 5]], float)
    v, f, uv = texturing.box_uv(roof_v, np.array([[0, 1, 2]]), tile_w=2.0)

    assert uv[:, 0].max() == pytest.approx(2.0)
    assert uv[:, 1].max() == pytest.approx(4.0)


def test_box_uv_starts_wall_texture_at_the_given_base_height():
    high_wall = WALL_V + [0, 0, 100]
    v, f, uv = texturing.box_uv(high_wall, WALL_F, tile_w=2.0, tile_h=3.0, z_ref=np.array([100.0, 100.0]))

    assert uv[:, 1].min() == pytest.approx(0.0)
    assert uv[:, 1].max() == pytest.approx(2.0)


@pytest.mark.parametrize("name", texturing.PRESETS)
def test_presets_are_images_with_real_world_tile_sizes(name):
    img, tile_w, tile_h = texturing.preset_texture(name)

    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] in (3, 4)
    assert img.shape[0] >= 64 and img.shape[1] >= 64
    assert tile_w > 0 and tile_h > 0


def test_surface_kinds_from_normals():
    m = trimesh.creation.box(extents=[2, 2, 2])
    kinds = texturing.surface_kinds(m.vertices, m.faces)

    assert np.count_nonzero(kinds == WALL) == 8
    assert np.count_nonzero(kinds == ROOF) == 2
    assert np.count_nonzero(kinds == FLOOR) == 2


def test_text_sticker_has_transparent_background_and_opaque_text():
    img = texturing.text_image("OPEN", color=(255, 0, 0), font_size=64)

    assert img.ndim == 3 and img.shape[2] == 4
    assert img[0, 0, 3] == 0
    assert img[..., 3].max() == 255
