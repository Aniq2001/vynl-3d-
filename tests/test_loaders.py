import numpy as np
import laspy
import pytest
import trimesh

from postterra_sketchmapper import loaders


def write_las(path, xyz, classification=None, rgb=None):
    header = laspy.LasHeader(point_format=3 if rgb is not None else 1, version="1.2")
    header.offsets = xyz.min(axis=0)
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if classification is not None:
        las.classification = classification
    if rgb is not None:
        rgb16 = rgb.astype(np.uint16) * 257
        las.red, las.green, las.blue = rgb16[:, 0], rgb16[:, 1], rgb16[:, 2]
    las.write(str(path))


def test_las_with_projected_coordinates_is_recentred_and_offset_kept(tmp_path):
    xyz = np.array([[500000.0, 4000000.0, 10.0], [500010.0, 4000020.0, 15.0]])
    write_las(tmp_path / "a.las", xyz, classification=np.array([2, 6], dtype=np.uint8))

    pc = loaders.load_file(tmp_path / "a.las")

    assert isinstance(pc, loaders.PointCloud)
    np.testing.assert_allclose(pc.points + pc.offset, xyz, atol=1e-3)
    assert np.abs(pc.points[:, :2]).max() < 100
    assert list(pc.classification) == [2, 6]


def test_las_rgb_is_returned_as_8bit(tmp_path):
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    rgb = np.array([[255, 0, 10], [0, 128, 255]])
    write_las(tmp_path / "c.las", xyz, rgb=rgb)

    pc = loaders.load_file(tmp_path / "c.las")

    assert pc.colors.dtype == np.uint8
    np.testing.assert_array_equal(pc.colors, rgb)


def test_bin_kitti_xyzi_float32_is_auto_detected(tmp_path):
    rng = np.random.default_rng(1)
    xyzi = (rng.random((300, 4)) * [80, 80, 10, 1] - [40, 40, 2, 0]).astype(np.float32)
    path = tmp_path / "scan.bin"
    xyzi.tofile(path)

    pc = loaders.load_file(path)

    assert len(pc.points) == 300
    np.testing.assert_allclose(pc.points + pc.offset, xyzi[:, :3], atol=1e-4)


def test_bin_xyz_float32_with_negative_values_is_not_mistaken_for_xyzi(tmp_path):
    rng = np.random.default_rng(2)
    xyz = (rng.random((400, 3)) * 50 - 25).astype(np.float32)  # 1200 floats: divisible by 3 and 4
    path = tmp_path / "xyz.bin"
    xyz.tofile(path)

    pc = loaders.load_file(path)

    assert len(pc.points) == 400
    np.testing.assert_allclose(pc.points + pc.offset, xyz, atol=1e-4)


def test_bin_explicit_float64_layout(tmp_path):
    xyz = np.random.default_rng(3).random((50, 3)) * 10
    path = tmp_path / "d.bin"
    xyz.tofile(path)

    pc = loaders.load_file(path, bin_layout="xyz_f8")

    np.testing.assert_allclose(pc.points + pc.offset, xyz)


def test_obj_y_up_is_converted_to_z_up(tmp_path):
    box = trimesh.creation.box(extents=[2, 10, 4])  # tallest along Y (Y-up building)
    box.export(tmp_path / "b.obj")

    model = loaders.load_file(tmp_path / "b.obj", up_axis="y")

    assert isinstance(model, loaders.MeshModel)
    verts, _ = model.combined()
    np.testing.assert_allclose(verts.max(0) - verts.min(0), [2, 4, 10], atol=1e-6)


def test_obj_z_up_keeps_axes_and_small_coordinates_are_not_offset(tmp_path):
    box = trimesh.creation.box(extents=[2, 10, 4])
    box.apply_translation([3, 4, 2])
    box.export(tmp_path / "z.obj")

    model = loaders.load_file(tmp_path / "z.obj", up_axis="z")

    verts, faces = model.combined()
    np.testing.assert_allclose(verts.min(0), [2, -1, 0], atol=1e-6)
    np.testing.assert_allclose(model.offset, 0)
    assert faces.shape[1] == 3


def test_unsupported_extension_raises(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("nope")
    with pytest.raises(ValueError):
        loaders.load_file(p)
