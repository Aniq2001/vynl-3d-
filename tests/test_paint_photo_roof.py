"""Paint puts a photo's roof on a building's roof (a user's video of 18 December). Their building stood 30 m from the
photo's own building and half past the photo's edge: Paint put the car park on the roof, smeared the photo's last row
over the rest, at half the photo's sharpness, and a click on the photo did nothing."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from test_map_texture_copy import BLUE, GREEN, _add_geotiff_ground_model, _assert_close_rgb

from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper.project import NAME_KINDS, Project


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.synchronous = True
    qapp.processEvents()
    yield w
    w._may_close = lambda *a: True
    w.close()


def _hit_photo(gm, x, y):
    return {"bid": None, "mid": gm.id, "pos": np.array([x, y, 0.005]), "normal": np.array([0.0, 0.0, 1.0]),
            "part": 0, "roof": False}


def _hit_roof(b):
    c = b.polygon.centroid
    return {"bid": b.id, "mid": None, "pos": np.array([c.x, c.y, 6.0]), "normal": np.array([0.0, 0.0, 1.0]),
            "roof": True}


def _roof_rgb(prj, bid):
    return np.asarray(prj.building_textures[bid]["roof"].image)[..., :3].reshape(-1, 3).mean(axis=0)


def test_a_click_on_the_photo_after_painting_a_roof_puts_the_part_clicked_on_that_roof(win, tmp_path):
    """The building stands on the photo's green quarter; the roof wanted is the blue one. Copy the photo, paint the
    roof (green: what is under it), click the blue roof in the photo: the roof shows blue, and keeps it."""
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, lock_group=True)
    b = prj.add_building(box(6, 6, 14, 14), height=6.0, base_z=0.0)
    prj.build_3d()
    win._after_model_change()
    win.set_mode("paint")
    assert win.sample_material(_hit_photo(gm, 0, 0))
    assert win._paint_map_click(_hit_roof(b))
    _assert_close_rgb(_roof_rgb(prj, b.id), GREEN, label="what is under the roof")
    assert "click that roof in the photo" in win.statusBar().currentMessage()

    assert win._paint_map_click(_hit_photo(gm, -10, -10)) is True
    _assert_close_rgb(_roof_rgb(prj, b.id), BLUE, label="the part clicked")
    assert "around the spot you clicked" in win.statusBar().currentMessage()
    assert "roof" not in prj.geotiff_follow_surfaces.get(b.id, set())
    mtc.refresh_geotiff_textures(prj, force=True)
    _assert_close_rgb(_roof_rgb(prj, b.id), BLUE, label="after the photo is followed again")

    win.undo()
    _assert_close_rgb(_roof_rgb(prj, b.id), GREEN, label="Ctrl+Z")


def test_a_click_on_the_photo_with_no_roof_painted_yet_takes_the_photo(win, tmp_path):
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, lock_group=True)
    b = prj.add_building(box(6, 6, 14, 14), height=6.0, base_z=0.0)
    prj.build_3d()
    win._after_model_change()
    win.set_mode("paint")
    win.set_sample_pick_mode(False, quiet=True)
    win.t_source.setCurrentText("Brick")
    before = np.asarray(gm.parts[0].image).copy()
    assert win._paint_part_click(_hit_photo(gm, 0, 0)) is True  # a plain click with a material: not nothing
    assert np.array_equal(np.asarray(gm.parts[0].image), before)  # the picture is not painted
    assert win.is_projected_map_paint_active()
    assert "click any building roof" in win.statusBar().currentMessage()
    assert win._paint_map_click(_hit_photo(gm, 5, 5)) is True  # again, the copy still on: still not nothing
    assert "click any building roof" in win.statusBar().currentMessage()
    assert "roof" not in prj.building_textures.get(b.id, {})


def test_the_roof_copy_is_as_sharp_as_the_photo(tmp_path):
    """The roof copy was cut down to 1024 pixels: a 76 m roof got half the photo's 25 pixels a metre."""
    prj = Project()
    img = np.random.default_rng(1).integers(0, 255, (2000, 2000, 3), dtype=np.uint8)
    gm = _add_geotiff_ground_model(prj, tmp_path, img=img)  # 40 m across: 50 pixels a metre
    b = prj.add_building(box(-15, -15, 15, 15), height=6.0, base_z=0.0)
    assert mtc.apply_sample_to_building(prj, b.id, mtc.sample_from_ground_model(gm))
    tex = prj.building_textures[b.id]["roof"]
    assert np.asarray(tex.image).shape[1] / tex.tile_w == pytest.approx(50, rel=0.05)


def test_past_the_photo_edge_the_roof_keeps_its_own_colour_not_a_smear(tmp_path):
    prj = Project()
    prj.colors[NAME_KINDS["roof"]] = (90, 100, 120)
    gm = _add_geotiff_ground_model(prj, tmp_path)  # the photo ends at x = 20
    b = prj.add_building(box(10, 10, 30, 14), height=6.0, base_z=0.0)  # half past the east edge, on green
    assert mtc.apply_sample_to_building(prj, b.id, mtc.sample_from_ground_model(gm))
    tex = prj.building_textures[b.id]["roof"]
    crop = mtc.project_crop_for_bounds(mtc.sample_from_ground_model(gm), (10, 10, 30, 14),
                                       outside=prj.colors[NAME_KINDS["roof"]])
    w = crop.shape[1]
    _assert_close_rgb(crop[:, : w // 2 - 2].reshape(-1, 3).mean(axis=0), GREEN, label="on the photo")
    _assert_close_rgb(crop[:, w // 2 + 2:].reshape(-1, 3).mean(axis=0), (90, 100, 120), label="past its edge")
    rgb = np.asarray(tex.image)[..., :3].reshape(-1, 3).astype(int)
    on_green = np.all(np.abs(rgb - GREEN) < 30, axis=1).mean()
    assert on_green == pytest.approx(0.5, abs=0.06)  # half the roof green, not all of it smeared green
