"""Stickers on a real photo (no Qt): a wall's stickers as a flat picture, and that picture laid onto a photo of the
building between four corners."""
import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper.photo_wrap import (
    perspective_coeffs, place_on_photo, wall_frame, wall_sticker_image, wall_stickers)
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.walls import building_walls


def _image(colours, w=40, h=20):
    """A solid picture, or four quarters (top-left, top-right, bottom-left, bottom-right)."""
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 3] = 255
    if len(colours) == 3:
        img[..., :3] = colours
    else:
        tl, tr, bl, br = colours
        img[: h // 2, : w // 2, :3] = tl
        img[: h // 2, w // 2:, :3] = tr
        img[h // 2:, : w // 2, :3] = bl
        img[h // 2:, w // 2:, :3] = br
    return img


def _house():
    """A 10 x 6 m building, 5 m tall, standing on 0."""
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 6), 5.0, base_z=0.0)
    return prj, b


def _wall(b, name):
    return next(w.index for w in building_walls(b.polygon) if w.name == name)


# ---------------------------------------------------------------- the warp
def test_perspective_coeffs_map_the_corners():
    src = [(0, 100), (200, 100), (200, 0), (0, 0)]
    dst = [(50, 280), (350, 260), (330, 40), (70, 60)]
    a, b, c, d, e, f, g, h = perspective_coeffs(src, dst)
    for (x, y), (sx, sy) in zip(dst, src):
        w = g * x + h * y + 1
        assert ((a * x + b * y + c) / w, (d * x + e * y + f) / w) == pytest.approx((sx, sy), abs=1e-6)


def test_a_red_wall_picture_lands_inside_the_four_corners():
    photo = Image.new("RGB", (400, 300), (128, 128, 128))
    red = Image.new("RGBA", (200, 100), (255, 0, 0, 255))
    out = place_on_photo(photo, red, [(50, 280), (350, 260), (330, 40), (70, 60)])
    assert out.size == photo.size and out.mode == "RGB"
    assert out.getpixel((200, 160))[0] > 200 and out.getpixel((10, 10)) == (128, 128, 128)


def test_the_picture_keeps_its_way_up_and_round():
    # BL, BR, TR, TL: the top-left quarter of the picture lands by the TL corner
    photo = Image.new("RGB", (200, 200), (0, 0, 0))
    pic = Image.fromarray(_image([(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0)], 40, 40))
    out = place_on_photo(photo, pic, [(0, 200), (200, 200), (200, 0), (0, 0)], blend=0.0)
    assert out.getpixel((50, 50)) == pytest.approx((255, 0, 0), abs=4)  # top-left: red
    assert out.getpixel((150, 50)) == pytest.approx((0, 0, 255), abs=4)  # top-right: blue
    assert out.getpixel((50, 150)) == pytest.approx((0, 255, 0), abs=4)  # bottom-left: green
    assert out.getpixel((150, 150)) == pytest.approx((255, 255, 0), abs=4)  # bottom-right: yellow


def test_the_photo_light_shows_through_slightly():
    photo = Image.new("RGB", (100, 100), (0, 0, 0))
    red = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
    out = place_on_photo(photo, red, [(0, 100), (100, 100), (100, 0), (0, 0)])
    assert out.getpixel((50, 50))[0] == pytest.approx(217, abs=3)


def test_clear_parts_of_the_sticker_picture_leave_the_photo_alone():
    photo = Image.new("RGB", (120, 90), (40, 90, 160))
    clear = Image.new("RGBA", (30, 20), (255, 0, 0, 0))
    out = place_on_photo(photo, clear, [(10, 80), (110, 80), (110, 10), (10, 10)])
    assert np.array_equal(np.asarray(out), np.asarray(photo))


def test_corners_off_the_photo_are_cut_at_its_edge():
    photo = Image.new("RGB", (100, 100), (0, 0, 0))
    red = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
    out = place_on_photo(photo, red, [(-50, 150), (150, 150), (150, -50), (-50, -50)], blend=0.0)
    assert out.size == (100, 100) and out.getpixel((0, 0))[0] > 240 and out.getpixel((99, 99))[0] > 240


# ---------------------------------------------------------------- the wall and its picture
def test_the_wall_frame_runs_along_the_wall_and_faces_out():
    _prj, b = _house()
    f = wall_frame(b, _wall(b, "South wall"))
    assert f.origin == pytest.approx((0.0, 0.0)) and f.u == pytest.approx((1.0, 0.0))
    assert f.n == pytest.approx((0.0, -1.0)) and f.length == pytest.approx(10.0)
    assert (f.base_z, f.top_z) == pytest.approx((0.0, 5.0))


def test_the_wall_frame_reaches_up_to_the_ridge():
    _prj, b = _house()
    b.top_z = 7.5  # a pitched roof: the gable's stickers are in the picture too
    assert wall_frame(b, _wall(b, "South wall")).top_z == pytest.approx(7.5)


def test_the_courtyard_has_no_wall_picture():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 20, 20).difference(box(5, 5, 15, 15)), 6.0, base_z=0.0)
    with pytest.raises(ValueError):
        wall_frame(b, _wall(b, "Courtyard"))


def test_the_wall_picture_shows_the_wall_stickers_from_base_to_roof():
    prj, b = _house()
    prj.add_sticker(_image((255, 0, 0)), (5.0, 0.0, 2.5), (0.0, -1.0, 0.0), width=4.0)  # 4 x 2 m
    k = _wall(b, "South wall")
    assert len(wall_stickers(prj, b.id, k)) == 1
    img = wall_sticker_image(prj, b.id, k, px_per_m=20)
    assert img.mode == "RGBA" and img.size == (200, 100)
    r, g, _b, a = img.getpixel((100, 50))
    assert a > 200 and r > 200 and g < 60
    assert img.getpixel((5, 5))[3] == 0


def test_the_wall_picture_is_not_mirrored_or_upside_down():
    prj, b = _house()
    quarters = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0)]
    prj.add_sticker(_image(quarters, 40, 40), (5.0, 0.0, 2.5), (0.0, -1.0, 0.0), width=4.0)  # u 3..7, z 0.5..4.5
    img = wall_sticker_image(prj, b.id, _wall(b, "South wall"), px_per_m=20)
    at = lambda u, z: img.getpixel((int(u * 20), int((5.0 - z) * 20)))[:3]  # noqa: E731
    assert at(4.0, 3.5) == pytest.approx((255, 0, 0), abs=30)  # top-left
    assert at(6.0, 3.5) == pytest.approx((0, 0, 255), abs=30)  # top-right
    assert at(4.0, 1.5) == pytest.approx((0, 255, 0), abs=30)  # bottom-left
    assert at(6.0, 1.5) == pytest.approx((255, 255, 0), abs=30)  # bottom-right


def test_stickers_on_other_walls_stay_out_of_the_picture():
    prj, b = _house()
    prj.add_sticker(_image((0, 0, 255)), (5.0, 6.0, 2.5), (0.0, 1.0, 0.0), width=4.0)  # on the north wall
    k = _wall(b, "South wall")
    assert wall_stickers(prj, b.id, k) == []
    img = wall_sticker_image(prj, b.id, k, px_per_m=20)
    assert np.asarray(img)[..., 3].max() == 0


def test_a_sticker_round_the_corner_is_cut_at_the_wall_edge():
    prj, b = _house()
    prj.add_sticker(_image((255, 0, 0)), (10.0, 0.0, 2.5), (0.0, -1.0, 0.0), width=4.0)  # half round the corner
    south = wall_sticker_image(prj, b.id, _wall(b, "South wall"), px_per_m=20)
    east = wall_sticker_image(prj, b.id, _wall(b, "East wall"), px_per_m=20)
    assert south.size == (200, 100) and east.size == (120, 100)
    assert south.getpixel((180, 50))[3] > 200 and south.getpixel((150, 50))[3] == 0  # u 9 yes, u 7.5 no
    assert east.getpixel((20, 50))[3] > 200 and east.getpixel((50, 50))[3] == 0  # the rest goes round the corner


def test_a_big_wall_picture_is_scaled_down_to_fit():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 100, 6), 20.0, base_z=0.0)
    prj.add_sticker(_image((255, 0, 0)), (50.0, 0.0, 10.0), (0.0, -1.0, 0.0), width=8.0)
    img = wall_sticker_image(prj, b.id, _wall(b, "South wall"), px_per_m=100, max_px=1000)
    assert img.size == (1000, 200)
