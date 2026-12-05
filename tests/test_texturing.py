import numpy as np
import pytest
import trimesh

from postterra_sketchmapper import texturing
from postterra_sketchmapper.outlines import WALL, ROOF, FLOOR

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


def porch_in_front(x0=4, x1=6, depth=3, height=2):
    """A small block standing against WALL (y = 0), its front face *depth* metres closer to the viewer."""
    box = trimesh.creation.box(extents=[x1 - x0, depth, height])
    box.apply_translation([(x0 + x1) / 2, -depth / 2, height / 2])
    return box


def test_decal_stays_on_the_clicked_wall_not_on_a_building_in_front():
    # like St Peter: a big sticker on the church wall must not also print on the porch standing in front of it
    porch = porch_in_front()
    v = np.vstack([WALL_V, porch.vertices])
    f = np.vstack([WALL_F, porch.faces + len(WALL_V)])

    d = texturing.make_decal(v, f, center=(5, 0, 3), normal=(0, -1, 0), width=8, height=4, offset=0.01)

    assert np.allclose(d.vertices[:, 1], -0.01)  # all of it on the wall plane
    assert mesh_area(d.vertices, d.faces) == pytest.approx(32.0, rel=1e-6)


def test_decal_clicked_on_the_porch_stays_on_the_porch():
    porch = porch_in_front()
    v = np.vstack([WALL_V, porch.vertices])
    f = np.vstack([WALL_F, porch.faces + len(WALL_V)])

    d = texturing.make_decal(v, f, center=(5, -3, 1), normal=(0, -1, 0), width=1.5, height=1, offset=0.01)

    assert np.allclose(d.vertices[:, 1], -3.01)
    assert mesh_area(d.vertices, d.faces) == pytest.approx(1.5, rel=1e-6)


def test_decal_still_covers_small_bumps_near_the_wall():
    # a sign board 0.2 m in front of the wall, not joined to it: the sticker goes over it, as before
    sign_v = np.array([[4, -0.2, 2], [6, -0.2, 2], [6, -0.2, 4], [4, -0.2, 4]], float)
    v = np.vstack([WALL_V, sign_v])
    f = np.vstack([WALL_F, WALL_F + 4])

    d = texturing.make_decal(v, f, center=(5, 0, 3), normal=(0, -1, 0), width=8, height=4, offset=0.0)

    assert np.isclose(d.vertices[:, 1], -0.2).any() and np.isclose(d.vertices[:, 1], 0.0).any()


def test_decal_still_wraps_round_a_curved_tower():
    tower = trimesh.creation.cylinder(radius=3, height=10, sections=96)  # axis along Z, centred on 0
    d = texturing.make_decal(tower.vertices, tower.faces, center=(0, -3, 0), normal=(0, -1, 0), width=4, height=2)

    # the edges of a 4 m sticker sit ~0.76 m behind the front of the tower, joined to where it was clicked
    assert d.uv[:, 0].min() == pytest.approx(0, abs=1e-6) and d.uv[:, 0].max() == pytest.approx(1, abs=1e-6)
    assert d.vertices[:, 1].max() > -2.4


def test_decal_on_extruded_buildings_skips_the_annex_in_front():
    from shapely.geometry import box

    from postterra_sketchmapper.project import Project

    prj = Project()
    prj.new_scene()
    church = prj.add_building(box(0, 0, 20, 10), height=10)
    prj.add_building(box(8, -3, 12, 0), height=4)  # an annex against the south wall
    img = np.zeros((20, 40, 4), np.uint8)
    img[..., 3] = 255
    st = prj.add_sticker(img, center=(10, 0, 6), normal=(0, -1, 0), width=12)  # 12 x 6 m, down to z = 3

    assert st.building_id == church.id
    assert np.abs(st.decal.vertices[:, 1]).max() < 0.05  # nothing out on the annex front at y = -3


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


def test_concrete_has_soft_blotches_over_its_grain():
    img = texturing.preset_texture("Concrete")[0].astype(float)
    assert img.shape == (256, 256, 3)
    # the blotches: 16 px squares differ from each other far more than the grain alone would make them
    blocks = img[..., 0].reshape(16, 16, 16, 16).mean(axis=(1, 3))
    assert blocks.std() > 2.0
    # and they are soft: neighbouring rows barely differ once the grain is averaged out
    rows = img[..., 0].mean(axis=1)
    assert np.abs(np.diff(rows)).mean() < 2.5
    assert 140 < img.mean() < 200
