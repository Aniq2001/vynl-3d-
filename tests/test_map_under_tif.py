"""A TIF (an aerial photo) locked in its place is the design's map: the satellite map under the design steps aside
for it by itself, the way it does for the Roofs-from-the-map photo. Right-click the photo > Show the satellite map
around it brings the satellite map back (kept with the design). A photo still being lined up isn't locked, so the
satellite map stays to line it up on; hiding or unlocking the photo brings the map back. Off-screen, no network."""
import io

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin
from PySide6 import QtWidgets

from postterra_sketchmapper.photo_ground import ground_part
from postterra_sketchmapper.project import ModelObject, Project
from postterra_sketchmapper.ui.maplayer import MAP_NAME

KUCHING = (1.5597561, 110.345397)
SHOW_AROUND = "Show the satellite map around it"


class _FakeMapService:
    """Offline stand-in for the satellite and height tiles: notes every tile asked for."""

    def __init__(self):
        buf = io.BytesIO()
        Image.fromarray(np.full((256, 256, 3), (120, 140, 160), np.uint8)).save(buf, format="PNG")
        self.tile = buf.getvalue()
        buf = io.BytesIO()
        Image.fromarray(np.full((256, 256, 3), (128, 0, 0), np.uint8)).save(buf, format="PNG")
        self.heights = buf.getvalue()
        self.asked = []

    def __call__(self, req, timeout=None):
        self.asked.append(req.full_url)
        return io.BytesIO(self.heights if "terrarium" in req.full_url else self.tile)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._map_opener = _FakeMapService()
    w.set_map_wanted(True, save=False)
    w.show_ground.setChecked(True)  # off at the start: these tests look at it
    yield w
    w._may_close = lambda *a: True
    w.close()


def _tif(prj, half=20.0) -> ModelObject:
    """A flat photo on the ground, as File > Put an aerial photo or the TIF Studio lays one."""
    img = np.zeros((16, 16, 3), np.uint8)
    img[:, :8] = (200, 40, 40)
    corners = np.array([[-half, half], [half, half], [half, -half], [-half, -half]], float)
    m = ModelObject(id=prj._next_model_id(), name="ORTHOPHOTO", parts=[ground_part(img, corners)],
                    matrix=np.eye(4), source="ortho.tif")
    prj.models.append(m)
    return m


def _location_lock(prj, m) -> int:
    """What the TIF Studio does with Location Lock on: the photo goes in a locked group."""
    g = prj.make_group([], [m.id], name=f"{m.name} (Location Locked)")
    prj.set_group_locked(g.id, True)
    return g.id


def _map_on(win) -> bool:
    actor = win.plotter.actors.get(MAP_NAME)
    return actor is not None and bool(actor.GetVisibility())


def _somewhere(win):
    win.project.set_location(lat=KUCHING[0], lon=KUCHING[1])


def test_a_tif_locked_in_its_place_is_the_map_so_the_satellite_map_steps_aside(win):
    _somewhere(win)
    win.map_follow(now=True)
    assert _map_on(win), "a design with a place on Earth gets the satellite map"
    _location_lock(win.project, _tif(win.project))
    win.map_follow(now=True)
    assert not _map_on(win)
    assert SHOW_AROUND in win.statusBar().currentMessage(), "the status bar says how to bring the map back"


def test_a_tif_that_gives_the_design_its_place_never_fetches_the_satellite_map(win):
    _location_lock(win.project, _tif(win.project))
    _somewhere(win)  # the TIF Studio sets the place from the TIF's own tags as it lays the photo
    win.map_follow(now=True)
    assert not _map_on(win)
    assert win._map_opener.asked == [], "no satellite tiles fetched for a map nobody sees"


def _grid_on(win) -> bool:
    actor = win.plotter.actors.get("grid")
    return actor is not None and bool(actor.GetVisibility())


def test_the_grid_steps_aside_under_the_tif_too_so_its_lines_dont_show_through(win):
    _somewhere(win)
    _location_lock(win.project, _tif(win.project))
    win.render_ground()
    win.map_follow(now=True)
    assert not _map_on(win) and not _grid_on(win)


def test_a_photo_being_lined_up_with_the_map_off_keeps_the_grid(win):
    win.set_map_wanted(False, save=False)
    _tif(win.project)
    win.render_ground()
    assert _grid_on(win)


def test_a_photo_still_being_lined_up_keeps_the_satellite_map(win):
    _somewhere(win)
    _tif(win.project)  # not locked: you move, turn and scale it onto the map
    win.map_follow(now=True)
    assert _map_on(win)


def test_show_the_satellite_map_around_it_brings_it_back_and_off_again(win):
    _somewhere(win)
    _location_lock(win.project, _tif(win.project))
    win.map_follow(now=True)
    assert not _map_on(win)
    win.set_map_round_photo(True)
    assert win.project.map_round_photo and _map_on(win)
    win.set_map_round_photo(False)
    assert not win.project.map_round_photo and not _map_on(win)


def test_show_the_satellite_map_around_it_turns_the_map_on_when_it_was_switched_off(win):
    _somewhere(win)
    _location_lock(win.project, _tif(win.project))
    win.set_map_wanted(False, save=False)
    win.set_map_round_photo(True)
    assert win.map_wanted and win.map_act.isChecked() and _map_on(win)


def test_hiding_the_tif_brings_the_satellite_map_back(win):
    _somewhere(win)
    m = _tif(win.project)
    _location_lock(win.project, m)
    win.map_follow(now=True)
    assert not _map_on(win)
    win.set_model_hidden(m.id, True)
    assert win._map_timer.isActive(), "hiding the photo makes the map look again"
    win._map_check()
    assert _map_on(win)


def test_unlocking_the_tif_brings_the_satellite_map_back_to_line_it_up_on(win):
    _somewhere(win)
    gid = _location_lock(win.project, _tif(win.project))
    win.map_follow(now=True)
    assert not _map_on(win)
    win.project.set_group_locked(gid, False)
    win._refresh_scene_tree()  # every Lock / Unlock refreshes the Scene list
    assert win._map_timer.isActive(), "a lock change makes the map look again"
    win._map_check()
    assert _map_on(win)


def test_the_choice_is_saved_with_the_design(tmp_path):
    prj = Project()
    assert prj.map_round_photo is False
    prj.map_round_photo = True
    prj.save(tmp_path / "a.ptsm")
    assert Project.open(tmp_path / "a.ptsm").map_round_photo is True
    prj.map_round_photo = False
    prj.save(tmp_path / "b.ptsm")
    assert Project.open(tmp_path / "b.ptsm").map_round_photo is False


def _texts(menu) -> dict:
    return {a.text(): a for a in menu.actions() if a.text()}


def test_right_click_on_the_tif_in_the_view_offers_the_satellite_map_around_it(win, monkeypatch):
    _somewhere(win)
    m = _tif(win.project)
    _location_lock(win.project, m)
    win.map_follow(now=True)
    win._set_selection(set(), {m.id})
    monkeypatch.setattr(win, "_model_hit", lambda *_: None)
    acts = _texts(win.view_menu_at(10, 10))
    assert SHOW_AROUND in acts and acts[SHOW_AROUND].isCheckable() and not acts[SHOW_AROUND].isChecked()
    acts[SHOW_AROUND].trigger()
    assert win.project.map_round_photo and _map_on(win)
    win._set_selection(set(), {m.id})
    assert _texts(win.view_menu_at(10, 10))[SHOW_AROUND].isChecked()


def test_right_click_on_the_tif_scene_row_offers_the_satellite_map_around_it(win):
    _somewhere(win)
    gid = _location_lock(win.project, _tif(win.project))
    menu = QtWidgets.QMenu(win)
    win._group_tree_menu(menu, gid)
    acts = _texts(menu)
    assert SHOW_AROUND in acts
    acts[SHOW_AROUND].trigger()
    assert win.project.map_round_photo


def test_no_satellite_map_tick_for_a_photo_being_lined_up_or_a_design_with_no_place(win, monkeypatch):
    m = _tif(win.project)
    gid = _location_lock(win.project, m)
    menu = QtWidgets.QMenu(win)
    win._group_tree_menu(menu, gid)
    assert SHOW_AROUND not in _texts(menu), "no place on Earth: there is no satellite map to show"
    _somewhere(win)
    win.project.set_group_locked(gid, False)
    win._set_selection(set(), {m.id})
    monkeypatch.setattr(win, "_model_hit", lambda *_: None)
    assert SHOW_AROUND not in _texts(win.view_menu_at(10, 10)), "an unlocked photo has the map under it anyway"


# ------------------------------------------------------------- a TIF opened from its file, which says its own place
def _geotiff(path, colour=(90, 120, 80), x=426948.0):
    """A small GeoTIFF in Kuching (UTM 49N): 40 x 20 pixels of half a metre."""
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, value in ((33550, (0.5, 0.5, 0.0)), (33922, (0.0, 0.0, 0.0, x, 172200.0, 0.0))):
        ifd[tag] = value
        ifd.tagtype[tag] = 12
    ifd[34735] = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32649)
    ifd.tagtype[34735] = 3
    Image.fromarray(np.full((20, 40, 3), colour, np.uint8)).save(path, tiffinfo=ifd)
    return path


def test_opening_a_tif_that_knows_its_place_leaves_no_satellite_map_under_it(win, tmp_path):
    win.open_data(str(_geotiff(tmp_path / "ortho.tif")))
    win.map_follow(now=True)

    (m,) = win.project.models
    assert win.project.location.is_set
    assert m.id in win.project.locked_items()[1]
    assert not _map_on(win)


def test_unlocking_an_opened_tif_brings_the_satellite_map_back(win, tmp_path):
    win.open_data(str(_geotiff(tmp_path / "ortho.tif")))
    (m,) = win.project.models
    win.set_models_locked([m.id], False)
    win.map_follow(now=True)
    assert _map_on(win)


def test_opening_a_tif_is_still_one_undo_step(win, tmp_path):
    win.open_data(str(_geotiff(tmp_path / "ortho.tif")))
    win.undo()
    assert not win.project.models
    win.redo()
    (m,) = win.project.models
    assert m.id in win.project.locked_items()[1]


def test_several_tifs_opened_together_are_all_locked_in_their_places(win, tmp_path):
    tiles = [_geotiff(tmp_path / f"tile{i}.tif", x=426948.0 + 20 * i) for i in range(3)]
    for t in tiles:
        win.add_photo_ground_dialog(str(t), interactive=False)
    win.map_follow(now=True)
    assert len(win.project.models) == 3
    assert {m.id for m in win.project.models} <= set(win.project.locked_items()[1])
    assert not _map_on(win)


def test_a_photo_that_doesnt_know_its_place_comes_in_unlocked_to_be_lined_up(win, tmp_path):
    _somewhere(win)
    plain = tmp_path / "plain.tif"
    Image.fromarray(np.full((20, 40, 3), 90, np.uint8)).save(plain)
    m = win.add_photo_ground_dialog(str(plain))
    win.map_follow(now=True)
    assert m.id not in win.project.locked_items()[1]
    assert _map_on(win)


def test_the_app_says_the_tif_is_locked_and_how_to_move_it(win, tmp_path):
    said = []
    win.cmd_bar.log = said.append
    win.open_data(str(_geotiff(tmp_path / "ortho.tif")))
    assert any("locked" in t and "Unlock" in t for t in said), said
