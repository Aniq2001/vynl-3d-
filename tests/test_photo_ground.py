"""Your own aerial photo under the design: world files, its corners, and the photo as a model on the ground."""
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper.photo_ground import WORLD_EXTS, ground_part, read_world_file, world_corners
from postterra_sketchmapper.project import PROJECT_EXT, Project

WF = (0.5, 0.0, 0.0, -0.5, 1000.25, 1999.75)  # 0.5 m pixels, upper-left pixel centre at (1000.25, 1999.75)


def _photo(path, w=100, h=50):
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2, : w // 2] = (255, 0, 0)  # the upper-left quarter is red
    Image.fromarray(img).save(path)
    return path


def _world_file(path, numbers=WF):
    path.write_text("\n".join(f"{v}" for v in numbers) + "\n")
    return path


def test_the_world_file_kinds():
    assert WORLD_EXTS == {".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw", ".tif": ".tfw", ".tiff": ".tfw"}


@pytest.mark.parametrize("img,side", [("a.jpg", "a.jgw"), ("a.png", "a.pgw"), ("a.tif", "a.tfw"),
                                      ("a.jpg", "a.wld")])
def test_a_world_file_next_to_the_photo_is_found(tmp_path, img, side):
    _photo(tmp_path / img)
    _world_file(tmp_path / side)
    assert read_world_file(tmp_path / img) == pytest.approx(WF)


def test_a_photo_without_a_world_file_has_none(tmp_path):
    assert read_world_file(_photo(tmp_path / "a.jpg")) is None


def test_a_broken_world_file_is_ignored(tmp_path):
    _photo(tmp_path / "a.png")
    (tmp_path / "a.pgw").write_text("not\na\nworld file\n")
    assert read_world_file(tmp_path / "a.png") is None


def test_world_corners_use_pixel_edges_not_centres():
    assert np.allclose(world_corners(WF, 100, 50), [[1000, 2000], [1050, 2000], [1050, 1975], [1000, 1975]])


def test_the_ground_part_maps_the_photo_the_right_way_up():
    img = np.zeros((50, 100, 3), np.uint8)
    corners = np.array([[0, 25], [50, 25], [50, 0], [0, 0]], float)  # UL, UR, LR, LL
    part = ground_part(img, corners)
    assert part.vertices.shape == (4, 3) and part.faces.shape == (2, 3) and part.image is img
    uv = {tuple(v[:2]): tuple(t) for v, t in zip(part.vertices, part.uv)}
    assert uv == {(0, 25): (0, 1), (50, 25): (1, 1), (50, 0): (1, 0), (0, 0): (0, 0)}
    normals = np.cross(part.vertices[part.faces[:, 1]] - part.vertices[part.faces[:, 0]],
                       part.vertices[part.faces[:, 2]] - part.vertices[part.faces[:, 0]])
    assert (normals[:, 2] > 0).all()  # facing up


def _scene():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), height=5.0)
    return prj


def test_a_photo_with_a_world_file_lands_at_its_place_minus_the_offset(tmp_path):
    photo = _photo(tmp_path / "site.jpg")
    _world_file(tmp_path / "site.jgw")
    prj = Project()
    prj.offset = np.array([1000.0, 1900.0, 0.0])
    m = prj.add_photo_ground(photo, corners=world_corners(WF, 100, 50))
    lo, hi = m.bounds()
    assert np.allclose(lo[:2], (0, 75)) and np.allclose(hi[:2], (50, 100))
    assert lo[2] == pytest.approx(prj.ground_z() + 0.005) and hi[2] == pytest.approx(lo[2])
    assert m.name == "site" and m in prj.models


def test_a_plain_photo_lies_under_the_design_centre_sized_to_the_design(tmp_path):
    prj = _scene()
    x0, y0, x1, y1 = 0, 0, 10, 6
    m = prj.add_photo_ground(_photo(tmp_path / "plain.png"))
    lo, hi = m.bounds()
    assert np.allclose((lo[:2] + hi[:2]) / 2, ((x0 + x1) / 2, (y0 + y1) / 2))
    assert hi[0] - lo[0] == pytest.approx(1.3 * 10)  # the longest side: 1.3 x the design's longest side
    assert hi[1] - lo[1] == pytest.approx(1.3 * 10 / 2)  # and the photo's own shape (100 x 50)


def test_a_photo_in_an_empty_scene_is_20_m_long(tmp_path):
    m = Project().add_photo_ground(_photo(tmp_path / "a.jpg"))
    lo, hi = m.bounds()
    assert hi[0] - lo[0] == pytest.approx(20.0) and np.allclose((lo[:2] + hi[:2]) / 2, (0, 0))


def test_a_photo_lies_on_the_ground_even_with_an_upper_level_chosen(tmp_path):
    """A user's picture of 18 December: with Level 2 (3 m) chosen the photo went in 3 m up and cut through a
    block standing on the ground. A photo of the ground lies on the ground, whatever level is drawn on."""
    prj = _scene()
    prj.init_default_storeys()
    prj.set_active_storey(prj.add_storey("Level 2").id)
    assert prj.ground_z() == pytest.approx(3.0)
    m = prj.add_photo_ground(_photo(tmp_path / "ortho.png"))
    lo, hi = m.bounds()
    assert lo[2] == pytest.approx(prj.base_ground_z(), abs=0.01) and hi[2] < 0.01


def test_adding_a_photo_is_one_undo_step(tmp_path):
    prj = _scene()
    prj.add_photo_ground(_photo(tmp_path / "a.jpg"))
    assert len(prj.models) == 1
    prj.undo()
    assert prj.models == []


def test_the_photo_ground_survives_save_and_open(tmp_path):
    prj = _scene()
    m = prj.add_photo_ground(_photo(tmp_path / "a.jpg"))
    lo, hi = m.bounds()
    path = tmp_path / ("site" + PROJECT_EXT)
    prj.save(path)
    again = Project.open(path)
    m2 = again.models[0]
    a, b = m2.bounds()
    assert np.allclose(a, lo) and np.allclose(b, hi)
    assert m2.parts[0].image.shape[:2] == (50, 100)
