import numpy as np
import pytest

from postterra_sketchmapper.handles import resize_from_point, rotation_from_point, sticker_handles
from postterra_sketchmapper.texturing import decal_frame


def test_corners_of_an_upright_sticker_on_a_south_wall():
    corners, rot = sticker_handles((0, 0, 0), (0, -1, 0), 4, 2, 0)
    assert np.allclose(sorted(set(np.round(corners[:, 0], 6))), [-2, 2]) and np.allclose(corners[:, 1], 0)
    assert np.allclose(sorted(set(np.round(corners[:, 2], 6))), [-1, 1]) and np.allclose(rot, (0, 0, 1.5))


def test_corners_go_bottom_left_bottom_right_top_right_top_left():
    corners, _ = sticker_handles((0, 0, 0), (0, -1, 0), 4, 2, 0)  # seen from the south: right is +x, up is +z
    assert np.allclose(corners, [(-2, 0, -1), (2, 0, -1), (2, 0, 1), (-2, 0, 1)])
    _, rot = sticker_handles((0, 0, 0), (0, -1, 0), 4, 0.4, 0)
    assert np.allclose(rot, (0, 0, 0.5))  # a thin sticker still gets its rotate handle clear of the edge


def test_resize_from_a_dragged_corner():
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (3, 0, 0.5), None), (6, 1))
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (3, 0, 0.5), 0.5), (6, 3))
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (0, 0, 0), None), (0.05, 0.05))


def test_with_kept_proportions_a_mostly_upward_drag_sets_the_height():
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (0.5, 0, 2), 0.5), (8, 4))
    w, h = resize_from_point((0, 0, 0), (0, -1, 0), 30, decal_frame((0, -1, 0), 30)[0] * 1.5, None)
    assert (w, h) == pytest.approx((3, 0.05))  # measured along the rotated sticker's own axes


@pytest.mark.parametrize("r", [-90, 0, 30, 135, 180])
def test_rotation_follows_the_handle(r):
    up = decal_frame((0, -1, 0), r)[1]
    assert rotation_from_point((0, 0, 0), (0, -1, 0), up * 2) == pytest.approx(r, abs=1e-6)


def test_rotation_ignores_how_far_the_point_is_off_the_wall():
    up = decal_frame((0, -1, 0), 45)[1]
    assert rotation_from_point((0, 0, 0), (0, -1, 0), up * 2 + np.array([0, -3, 0])) == pytest.approx(45)
