"""What the window lets go of again: a closed file, a dialog that was closed, a shadow that is off ("its consume alot
of rams", the owner, 22 December)."""
import gc
import sys
import weakref

import numpy as np
import pytest
import pyvista as pv
import shiboken6
from PIL import Image
from PySide6 import QtCore, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import gui, present_explore, view_shade
from postterra_sketchmapper.loaders import MeshPart, PointCloud
from postterra_sketchmapper.project import ModelObject


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.new_h.setValue(6.0)
    w.synchronous = True
    w.plotter.ren_win.SetSize(900, 700)
    yield w
    w._may_close = lambda *a: True
    w.close()


def put(win, mesh, name="m"):
    mesh = mesh.triangulate()
    part = MeshPart(np.array(mesh.points, float), np.array(mesh.faces.reshape(-1, 4)[:, 1:]), color=(200, 90, 60))
    m = ModelObject(win.project._next_model_id(), name, [part], np.eye(4))
    win.project.models.append(m)
    win._after_model_change(select=[])
    return m


def wait(app, seconds=10.0, until=lambda: False):
    clock = QtCore.QElapsedTimer()
    clock.start()
    while not until() and clock.elapsed() < seconds * 1000:
        app.processEvents(QtCore.QEventLoop.AllEvents, 20)
    return until()


def closed(app):
    app.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


class Reader:
    """A file reader's leftovers: few objects, each holding the other."""

    def __init__(self):
        self.me, self.big = self, np.zeros(1000)


# ------------------------------------------------------------------------------------------------ after a long job
@pytest.mark.parametrize("synchronous", (True, False))
def test_what_a_job_leaves_behind_is_collected(win, qapp, synchronous):
    held, got = [], []

    def job():
        r = Reader()
        held.append(weakref.ref(r))
        return 7

    win.synchronous = synchronous
    gc.collect()
    gc.disable()
    try:
        win.run_task("Reading…", job, got.append)
        assert wait(qapp, until=lambda: bool(got) and held[0]() is None)
    finally:
        gc.enable()
    assert got == [7]


def test_a_job_whose_result_cannot_be_used_is_collected_too(win, qapp, monkeypatch):
    held, said = [], []

    def job():
        r = Reader()
        held.append(weakref.ref(r))

    def no(_result):
        raise RuntimeError("no")

    monkeypatch.setattr(win, "error", lambda msg, details="": said.append(msg))
    win.synchronous = False
    gc.collect()
    gc.disable()
    try:
        win.run_task("Reading…", job, no)
        assert wait(qapp, until=lambda: bool(said) and held[0]() is None)
    finally:
        gc.enable()
    assert said == ["no"]


# ------------------------------------------------------------------------------------------------ a closed file
def test_the_edges_of_a_closed_file_are_not_drawn_on_the_next(win):
    put(win, pv.Cube())
    win.set_face_style("hidden") if hasattr(win, "set_face_style") else None
    assert [e.n_lines for _m, e in win._model_edges()] == [12]
    win.new_scene()
    m = put(win, pv.Cylinder(resolution=20, capping=True))
    assert m.id == 1  # numbers start again
    usual = pv.Cylinder(resolution=20, capping=True).triangulate().clean()
    drawn = win._model_edges()[0][1]
    assert drawn.n_lines != 12 and np.allclose(drawn.bounds, usual.bounds, atol=1e-5)


def test_the_edges_of_a_moved_model_are_kept_once(win):
    m = put(win, pv.Cube())
    for i in range(5):
        m.matrix = m.matrix.copy()
        m.matrix[0, 3] = i
        assert win._model_edges()[0][1].center[0] == pytest.approx(i)
    assert len(win._edge_cache) == 1


def test_build_stages_of_a_closed_design_hides_nothing_in_the_next(win, qapp, tmp_path):
    """Its pictures for the guide are still being taken when the next design has been read."""
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.ui import stages_dialog

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win.project.save(tmp_path / "a.ptsm")
    dlg = stages_dialog.open_stages_dialog(win)
    show, take = dlg._on_apply_phase, dlg._capture_phase_fn
    win._project_opened(Project.open(tmp_path / "a.ptsm"))
    drawn = win.model_actors
    show({"hidden_building_ids": [win.project.buildings[0].id], "hidden_object_ids": []})
    assert take(1) is None
    show(None)
    assert not win.hidden_ids and win.model_actors is drawn
    closed(qapp)


def test_moving_a_model_with_its_own_soften_angle_leaves_the_other_edges_alone(win):
    models = [put(win, pv.Cube(center=(3 * i, 0, 0))) for i in range(4)]
    win.project.soft_models[models[0].id] = 45.0
    before = {m.id: e for m, e in win._model_edges()}
    for i in range(3):
        models[0].matrix = models[0].matrix.copy()
        models[0].matrix[2, 3] = i + 1
        now = {m.id: e for m, e in win._model_edges()}
        assert len(now) == 4 and now[models[0].id].center[2] == pytest.approx(i + 1)
        assert all(now[m.id] is before[m.id] for m in models[1:])


def test_fog_lets_the_surfaces_of_a_closed_file_go(win):
    m = put(win, pv.Cube())
    win.set_fog(True)
    shade = win._view_shade
    try:
        shade._watch()  # (what each drawn frame starts with)
        old = [weakref.ref(a) for a in win.model_actors]
        assert old and any(a() is not None and a().__this__ in shade._held for a in old)
        for i in range(6):  # edits: a new surface each time
            m.parts = [MeshPart(m.parts[0].vertices * 1.1, m.parts[0].faces, color=(200, 90, 60))]
            win._after_model_change(select=[])
            shade._watch()
        shown = {a.__this__ for ren in shade._renderers() for a in view_shade._actors(ren)}
        assert set(shade._held) <= shown
        own = m.parts and win.model_actors[0]
        win.new_scene()
        assert set(shade._held) <= {a.__this__ for ren in shade._renderers() for a in view_shade._actors(ren)}
        assert own.GetShaderProperty() not in (shade._prop, shade._fog_prop)  # as it was, should it be shown again
    finally:
        win.set_fog(False)


def test_windows_kept_for_next_time_let_a_closed_design_go(win, qapp, tmp_path):
    from postterra_sketchmapper.project import Project
    from postterra_sketchmapper.ui import bom_dialog, sheets_window, stages_dialog

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win.project.save(tmp_path / "a.ptsm")
    win._project_opened(Project.open(tmp_path / "a.ptsm"))
    opened = [sheets_window.open_sheets_window, bom_dialog.open_bom_dialog, stages_dialog.open_stages_dialog]
    for open_it in opened:
        open_it(win).close()
    old = weakref.ref(win.project)
    win._project_opened(Project.open(tmp_path / "a.ptsm"))
    closed(qapp)
    gc.collect()
    assert old() is None
    for open_it, where in zip(opened, ("prj", "project", "project")):  # opened again: they show the design of now
        w = open_it(win)
        assert getattr(w, where) is win.project
        w.close()


def test_walk_mode_and_the_sheets_let_a_closed_file_go(win):
    from postterra_sketchmapper.sheets import scene

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win._after_model_change(select=[])

    def fill():
        present_explore._get_scene_collider(win.project)
        present_explore._TERRAIN_CACHE[1] = ((), None)
        scene.gather(win.project)
        assert present_explore._COLLIDER_CACHE and scene._CACHE

    fill()
    win.new_scene()
    assert not present_explore._COLLIDER_CACHE and not present_explore._TERRAIN_CACHE and not scene._CACHE
    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win._after_model_change(select=[])
    win.enter_present()
    fill()
    win.leave_present()
    assert not present_explore._COLLIDER_CACHE and not present_explore._TERRAIN_CACHE


def test_a_closed_scan_is_let_go(win, tmp_path):
    P = np.random.default_rng(1).uniform(0, 20, (30_000, 3))
    np.savetxt(tmp_path / "a.xyz", P, fmt="%.3f")
    win.open_scan(str(tmp_path / "a.xyz"))
    assert win._scantool_get_pickers(wait=True)
    win.plotter.render()
    win.lod.light_copy("points") if win.points_actor is not None else None
    held = weakref.ref(win.project.points_data.points if isinstance(win.project.points_data, PointCloud)
                       else win.project.points_data)
    assert held() is not None
    win.new_scene()
    gc.collect()
    assert held() is None and not win._scantool_pickers and not win.lod._cache


# ------------------------------------------------------------------------------------------------ pictures
def test_big_new_pictures_go_to_the_graphics_card_one_by_one():
    """All in one frame, the graphics driver keeps an upload buffer for each of them (400 MB for 24 pictures)."""
    class Watched(pv.Texture):
        def Render(self, renderer):
            sent.append(self.GetInput().GetDimensions()[0])
            super().Render(renderer)

    def drawn(send):
        r, p = np.random.default_rng(5), pv.Plotter(off_screen=True, window_size=(400, 300), lighting="none")
        try:
            textures = [Watched(r.integers(0, 255, (size, size, 3), np.uint8)) for size in (1024, 1500, 64)]
            if send:
                gui.send_pictures(p, textures)
                assert not sent  # nothing was drawn yet: there is no graphics window to send them to
            p.show(auto_close=False)
            for i, t in enumerate(textures):
                p.add_mesh(pv.Plane(center=(2 * i, 0, 0)), texture=t, lighting=False)
            if send:
                gui.send_pictures(p, textures)
                assert sent == [1024, 1500]  # (a small one comes with the frame, as before)
            p.camera_position = "xy"
            p.reset_camera()
            return np.array(p.screenshot(return_img=True))
        finally:
            p.close()

    sent = []
    got = drawn(True)
    assert got.std() > 20 and np.array_equal(got, drawn(False))


def test_the_window_sends_only_new_pictures(win, monkeypatch):
    sent = []
    monkeypatch.setattr(gui, "send_pictures", lambda plotter, new: sent.append(list(new)))
    img = np.random.default_rng(5).integers(0, 255, (32, 32, 3), np.uint8)
    square = np.array([[0, 0, 0], [4, 0, 0], [4, 0, 4], [0, 0, 4]], float)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    parts = [MeshPart(square + [5 * i, 0, 0], np.array([[0, 1, 2], [0, 2, 3]]), uv=uv, image=a, name=f"p{i}")
             for i, a in enumerate((img, img.copy(), img))]
    win.project.models.append(ModelObject(1, "wall", parts, np.eye(4)))
    win._after_model_change(select=[])
    assert [len(s) for s in sent if s] == [2]
    win.render_model()
    assert [len(s) for s in sent if s] == [2] and not sent[-1]


# ------------------------------------------------------------------------------------------------ stickers
def test_stickers_of_one_picture_share_it_on_the_graphics_card(win):
    b = win.project.add_building(box(0, 0, 12, 8), 6.0)
    win._after_model_change(select=[b.id])
    r = np.random.default_rng(2)
    a, c = (r.integers(0, 255, (64, 64, 4), np.uint8) for _ in range(2))
    for i, img in enumerate((a, c, a, a)):
        win.project.add_sticker(img, (2.0 + 2.5 * i, 0.0, 3.0), (0, -1, 0), 1.5, 1.5, opacity=1.0 - .1 * i)

    def drawn():
        win.render_stickers()
        return [win.sticker_actors[id(st)] for st in win.project.stickers]

    now = drawn()
    tex = [x.GetTexture() for x in now]
    assert tex[0] is tex[2] is tex[3] and tex[0] is not tex[1]
    assert [round(x.GetProperty().GetOpacity(), 2) for x in now] == [1.0, .9, .8, .7]
    assert [x.GetTexture() for x in drawn()] == tex  # drawn again: not sent to the card again
    win.project.stickers[2].image = c  # another picture for one of them
    assert [x.GetTexture() for x in drawn()] == [tex[0], tex[1], tex[1], tex[0]]
    del win.project.stickers[0], win.project.stickers[2]
    drawn()
    assert len(win._sticker_textures) == 1
    win.new_scene()
    assert not win._sticker_textures


def test_stickers_are_made_again_when_the_graphics_quality_changes(win):
    b = win.project.add_building(box(0, 0, 12, 8), 6.0)
    win._after_model_change(select=[b.id])
    win.project.add_sticker(np.zeros((3000, 4000, 4), np.uint8) + 200, (6.0, 0.0, 3.0), (0, -1, 0), 4.0, 3.0)

    def size():
        return win.sticker_actors[id(win.project.stickers[0])].GetTexture().GetInput().GetDimensions()[:2]

    try:
        win.set_graphics_quality("low")
        win.render_stickers()
        assert size() == (2000, 1500)
        win.set_graphics_quality("high")
        assert size() == (4000, 3000)
        win.set_graphics_quality("low")
        assert size() == (2000, 1500)
    finally:
        win.set_graphics_quality("auto")


# ------------------------------------------------------------------------------------------------ the sun
def test_the_suns_picture_is_kept_small_and_goes_with_the_sun(win):
    can, why = view_shade.works()
    if not can:
        pytest.skip(why)
    put(win, pv.Cube(x_length=4, y_length=4, z_length=8))
    win.sun_on.setChecked(True)
    sun = win._rl_sun_map
    assert sun is not None and sun.texture is not None
    data = sun.texture.GetInput().GetPointData().GetScalars()
    assert data.GetDataTypeSize() * data.GetNumberOfComponents() == 3  # bytes for each point of it
    win.sun_on.setChecked(False)
    assert win._rl_sun_map is sun  # on again soon: no waiting
    assert win._rl_sun_rest.isActive()
    win.sun_on.setChecked(True)
    assert win._rl_sun_map is sun and not win._rl_sun_rest.isActive()
    win.sun_on.setChecked(False)
    win._rl_sun_rest.timeout.emit()
    assert win._rl_sun_map is None and sun._plotter is None and sun.texture is None
    win.sun_on.setChecked(True)  # and it comes back
    assert win._rl_sun_map is not None and win._view_shade.sun_map is win._rl_sun_map
    window = win._rl_sun_map._plotter
    win.new_scene()  # the old design's picture goes at once; its hidden window, slow to make, is for the next one
    assert win._view_shade.sun_map is None and win._rl_sun_map.texture is None and win._rl_sun_map._plotter is window
    put(win, pv.Cube(x_length=4, y_length=4, z_length=8))
    assert win._view_shade.sun_map is win._rl_sun_map and win._rl_sun_map._plotter is window
    assert win._rl_sun_rest.interval() >= 5 * 60 * 1000  # making it again takes 2 seconds: not after each short look


# ------------------------------------------------------------------------------------------------ dialogs
def test_the_location_window_goes_with_its_map(win, qapp, monkeypatch):
    from PySide6 import QtGui

    made, usual = [], win.location_dialog

    def location_dialog():
        dlg = usual()
        dlg.map._tiles[("x", 1, 1, 1)] = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB32)
        made.append(dlg)
        QtCore.QTimer.singleShot(0, dlg.reject)
        return dlg

    monkeypatch.setattr(win, "location_dialog", location_dialog)
    assert win.ask_location() is False
    tiles = made[0].map._tiles if shiboken6.isValid(made[0]) else {}
    closed(qapp)
    assert not tiles and not shiboken6.isValid(made[0])
    win.synchronous = False
    monkeypatch.setattr(win, "_names_of", lambda models: [])
    win.find_location()
    assert wait(qapp, until=lambda: not shiboken6.isValid(made[1]))


def test_closed_dialogs_are_deleted(win, qapp, monkeypatch):
    from postterra_sketchmapper.ui import automation_dialog, showcase_overlay

    win.project.add_building(box(0, 0, 10, 8), 6.0)
    win._after_model_change(select=[])
    for cls in (automation_dialog.SmartAutomationDialog, showcase_overlay.ShowcaseEditorDialog):
        monkeypatch.setattr(cls, "exec", lambda self: (self.finished.emit(0), 0)[1])
    win.synchronous = False
    for open_it in (win.open_smart_automations, win.open_showcase_editor):
        dlg = open_it()
        assert shiboken6.isValid(dlg)  # whoever opened it can still read it
        closed(qapp)
        assert not shiboken6.isValid(dlg)


def write_tif(path, seed, w=3000, h=2200):
    r = np.random.default_rng(seed).integers(0, 255, (h // 100, w // 100, 3), np.uint8)
    Image.fromarray(np.kron(r, np.ones((100, 100, 1), np.uint8))).save(path)


@pytest.fixture
def studio(qapp):
    from postterra_sketchmapper.ui.tiff_studio_dialog import TiffStudioDialog

    dlg = TiffStudioDialog()
    dlg.said = []
    dlg._notify_error = dlg.said.append
    yield dlg
    dlg._scene_model = None
    dlg.close()
    dlg.deleteLater()


def test_the_tif_studio_reads_its_picture_again_when_it_is_opened_again(studio, qapp, tmp_path):
    dlg = studio
    write_tif(tmp_path / "a.tif", 1)
    assert dlg.load_file(tmp_path / "a.tif")
    dlg.show()
    was = dlg._full_rgba.copy()
    assert dlg._full_rgba is not dlg._preview_src_rgba
    dlg.close()
    assert dlg._full_rgba is None  # only looked at
    dlg.show()
    assert np.array_equal(dlg._full_rgba, was)
    dlg._crop_box = (10, 20, 500, 600)
    dlg.brightness_slider.setValue(80)
    dlg.export_geotiff(tmp_path / "out.tif")  # its preview is still to come when the window closes
    dlg.close()
    assert dlg._full_rgba is None  # the work on it is saved
    wait(qapp, 0.2)
    dlg.show()
    assert np.array_equal(dlg._full_rgba, was) and dlg._crop_box == (10, 20, 500, 600)  # the work goes on
    bright = dlg._last_preview_rgba
    assert bright is not None and np.array_equal(bright, dlg.render_preview())
    dlg.close()
    write_tif(tmp_path / "a.tif", 2, w=2800)
    dlg.show()  # another picture under that name now: a cut made for the old one does not fit
    assert dlg._full_rgba.shape[:2] == (2200, 2800) and dlg._crop_box is None
    assert wait(qapp, 2, until=lambda: bool(dlg.said)) and "a.tif" in dlg.said[0]


@pytest.mark.parametrize("happens", ["touched", "gone", "damaged"])
def test_work_in_the_tif_studio_that_is_not_saved_is_never_lost(studio, qapp, tmp_path, happens):
    import os

    dlg, f = studio, tmp_path / "a.tif"
    write_tif(f, 1)
    assert dlg.load_file(f)
    dlg.show()
    was = dlg._full_rgba.copy()
    dlg.export_geotiff(tmp_path / "out.tif")
    dlg._crop_box = (10, 20, 500, 600)  # after that
    dlg._cut_polygons = [("erase", [(50, 50), (90, 50), (90, 90)])]
    dlg.close()
    if happens == "touched":  # the same picture, copied back or synced
        os.utime(f, (1e9, 1e9))
    elif happens == "gone":
        f.unlink()
    else:
        f.write_bytes(f.read_bytes()[:500])
    dlg.show()
    wait(qapp, 0.1)
    assert np.array_equal(dlg._full_rgba, was) and not dlg.said
    assert dlg._crop_box == (10, 20, 500, 600) and len(dlg._cut_polygons) == 1
    dlg.export_geotiff(tmp_path / "again.tif")


@pytest.mark.parametrize("happens", ["away", "half written"])
def test_the_tif_studio_waits_for_a_file_that_is_away(studio, qapp, tmp_path, happens):
    """A USB drive unplugged and plugged in again: the cuts made are still there."""
    dlg, f = studio, tmp_path / "a.tif"
    write_tif(f, 1)
    assert dlg.load_file(f)
    dlg.show()
    dlg._crop_box = (10, 20, 500, 600)
    dlg.export_geotiff(tmp_path / "out.tif")
    dlg.close()
    f.rename(tmp_path / "b.tif")
    if happens == "half written":
        f.write_bytes((tmp_path / "b.tif").read_bytes()[:500])
    dlg.show()
    assert not dlg.said  # (a box now would come before the window)
    assert wait(qapp, 2, until=lambda: bool(dlg.said)) and dlg._full_rgba is None
    wait(qapp, 0.1)
    assert len(dlg.said) == 1 and "again" in dlg.said[0] and "opened anew" not in dlg.said[0]
    dlg.close()
    (tmp_path / "b.tif").replace(f)
    dlg.show()
    assert dlg._full_rgba is not None and dlg._crop_box == (10, 20, 500, 600) and len(dlg.said) == 1


def test_saving_over_the_opened_tif_does_not_cut_it_twice(studio, tmp_path):
    from postterra_sketchmapper import tiff_studio as ts

    dlg, f = studio, tmp_path / "map.tif"
    yy, xx = np.mgrid[0:2200, 0:3000]
    img = np.dstack([(xx // 16) % 256, (yy // 12) % 256, xx * 0, xx * 0 + 255]).astype(np.uint8)
    ts.save_geotiff(f, img, ts.GeoRef(wf=(0.5, 0.0, 0.0, -0.5, 300000.0, 170000.0), epsg=32649))
    assert dlg.load_file(f)
    dlg.show()
    dlg._on_canvas_crop_changed((1000, 500, 2600, 2100))
    dlg.export_geotiff(f)  # Save… onto the same name
    dlg.close()
    dlg.show()
    dlg.export_geotiff(tmp_path / "second.tif")
    got, geo = ts.load_tiff_document(tmp_path / "second.tif")
    assert got.shape[:2] == (1600, 1600) and np.array_equal(got[0, 0, :3], img[500, 1000, :3])
    assert geo.wf[4:] == pytest.approx((300500.0, 169750.0))


def test_the_tif_studio_keeps_a_picture_it_could_not_read_again(studio, tmp_path):
    dlg = studio
    write_tif(tmp_path / "a.tif", 1)
    assert dlg.load_file(tmp_path / "a.tif")
    dlg.show()
    (tmp_path / "a.tif").unlink()
    dlg.close()
    assert dlg._full_rgba is not None


def test_the_tif_studio_lets_a_closed_designs_photo_go(win, qapp, tmp_path):
    from postterra_sketchmapper.ui.tiff_studio_dialog import open_tiff_studio_dialog

    write_tif(tmp_path / "a.tif", 1)
    m = win.project.import_ground_photo(tmp_path / "a.tif") if hasattr(win.project, "import_ground_photo") else None
    if m is None:
        win.open_data(str(tmp_path / "a.tif"))
        m = win.project.models[-1]
    dlg = open_tiff_studio_dialog(win, model=m)
    assert dlg._scene_model is m and dlg._source_path and dlg._full_rgba is not None
    dlg.close()
    assert dlg._full_rgba is None  # (its file has it)
    open_tiff_studio_dialog(win).close()
    assert dlg._scene_model is m
    held = weakref.ref(m)
    del m, dlg
    win.new_scene()
    closed(qapp)
    gc.collect()
    assert held() is None
    again = open_tiff_studio_dialog(win)
    assert again._scene_model is None and again._full_rgba is None
    again.close()


def test_nothing_new_is_loaded_to_let_go(win, monkeypatch):
    """A new scene does not bring in the drawing sheets only to empty their list."""
    monkeypatch.delitem(sys.modules, "postterra_sketchmapper.sheets.scene", raising=False)
    win.new_scene()
    assert "postterra_sketchmapper.sheets.scene" not in sys.modules
