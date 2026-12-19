"""Lock / Unlock a model (an imported GeoTIFF orthophoto above all): a locked model can't be moved, turned, scaled,
painted or erased, a Select box skips it, its Scene row says "locked", lock and unlock are one undo step each, and
the lock is saved with the design. Off-screen."""
import numpy as np
import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper.photo_ground import ground_part
from postterra_sketchmapper.project import ModelObject, Project


def _ortho(prj, half=20.0) -> ModelObject:
    img = np.zeros((16, 16, 3), np.uint8)
    img[:, :8] = (200, 40, 40)
    corners = np.array([[-half, half], [half, half], [half, -half], [-half, -half]], float)
    m = ModelObject(id=prj._next_model_id(), name="ORTHOPHOTO 2", parts=[ground_part(img, corners)],
                    matrix=np.eye(4), source="ortho.tif")
    prj.models.append(m)
    return m


# ---------------------------------------------------------------------- project
def test_lock_is_one_undo_step_and_in_locked_items():
    prj = Project()
    m = _ortho(prj)
    assert m.id not in prj.locked_items()[1]
    prj.set_model_locked([m.id], True)
    assert prj.model(m.id).locked and m.id in prj.locked_items()[1]
    prj.undo()
    assert not prj.model(m.id).locked
    prj.redo()
    assert prj.model(m.id).locked
    prj.set_model_locked([m.id], False)
    assert not prj.model(m.id).locked
    prj.undo()
    assert prj.model(m.id).locked


def test_locked_model_does_not_move_turn_scale_or_erase():
    prj = Project()
    m = _ortho(prj)
    prj.set_model_locked([m.id], True)
    before = np.array(prj.model(m.id).matrix)
    for call in (lambda: prj.move_items([], [m.id], 5.0, 0.0),
                 lambda: prj.rotate_items([], [m.id], 30.0),
                 lambda: prj.scale_items([], [m.id], 2.0)):
        try:
            call()
        except ValueError:
            pass
        assert np.allclose(prj.model(m.id).matrix, before)
    try:
        prj.remove_models([m.id])
    except ValueError:
        pass
    assert prj.model(m.id) is not None


def test_locked_model_is_not_painted():
    from postterra_sketchmapper.design_materials import paint_models

    prj = Project()
    m = _ortho(prj)
    prj.set_model_locked([m.id], True)
    img = np.full((4, 4, 3), 9, np.uint8)
    try:
        paint_models(prj, [m.id], img, (1.0, 1.0))
    except ValueError:
        pass
    assert prj.model(m.id).parts[0].image[0, 0, 0] != 9


def test_lock_is_saved_and_comes_back(tmp_path):
    prj = Project()
    m = _ortho(prj)
    other = _ortho(prj)
    prj.set_model_locked([m.id], True)
    path = tmp_path / "locked.ptsm"
    prj.save(path)
    back = Project.open(path)
    assert back.model(m.id).locked
    assert not back.model(other.id).locked


def test_outline_row_says_locked():
    prj = Project()
    m = _ortho(prj)
    prj.set_model_locked([m.id], True)
    row = next(r for r in prj.scene_outline()["models"] if r["id"] == m.id)
    assert row["locked"] is True


# ---------------------------------------------------------------------- window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _menu_texts(monkeypatch, opener):
    """Run *opener* (which builds a QMenu and shows it) and return {text: action} of the menu it shows."""
    shown = {}

    real = QtWidgets.QMenu

    class Menu(real):  # shows nothing: notes what the menu offers
        def exec(self, *a, **k):
            shown.update({act.text(): act for act in self.actions() if act.text()})

        popup = exec

    monkeypatch.setattr(QtWidgets, "QMenu", Menu)
    opener()
    monkeypatch.setattr(QtWidgets, "QMenu", real)
    return shown


def _model_row(win, mid):
    win._refresh_scene_tree()
    return next(it for it in win._tree_items() if win._tree_key(it) == ("model", mid))


def test_scene_row_menu_locks_and_unlocks(win, monkeypatch):
    m = _ortho(win.project)
    win.refresh_after_model_change() if hasattr(win, "refresh_after_model_change") else None
    row = _model_row(win, m.id)
    pos = win.scene_tree.visualItemRect(row).center()
    monkeypatch.setattr(win.scene_tree, "itemAt", lambda *_: row)
    acts = _menu_texts(monkeypatch, lambda: win._tree_menu(pos))
    assert "Lock" in acts and "Unlock" not in acts
    acts["Lock"].trigger()
    assert win.project.model(m.id).locked
    row = _model_row(win, m.id)
    assert "locked" in row.text(1)
    monkeypatch.setattr(win.scene_tree, "itemAt", lambda *_: row)
    acts = _menu_texts(monkeypatch, lambda: win._tree_menu(pos))
    assert "Unlock" in acts and "Lock" not in acts
    acts["Unlock"].trigger()
    assert not win.project.model(m.id).locked
    assert "locked" not in _model_row(win, m.id).text(1)


def test_view_menu_offers_lock_for_selected_model(win, monkeypatch):
    m = _ortho(win.project)
    win._set_selection(set(), {m.id})
    monkeypatch.setattr(win, "_model_hit", lambda *_: None)
    menu = win.view_menu_at(10, 10)
    acts = {a.text(): a for a in menu.actions() if a.text()}
    assert "Lock" in acts
    acts["Lock"].trigger()
    assert win.project.model(m.id).locked
    win._set_selection(set(), {m.id})
    menu = win.view_menu_at(10, 10)
    assert "Unlock" in {a.text() for a in menu.actions()}


def test_select_box_skips_a_locked_model(win):
    from postterra_sketchmapper.ui.sketchup_extras import project_to_display

    m = _ortho(win.project)
    win.refresh_view() if hasattr(win, "refresh_view") else None
    win.plotter.ren_win.SetSize(800, 600)
    win.plotter.reset_camera(bounds=(-25, 25, -25, 25, -1, 1))
    whole = (-10, -10, 2000, 2000)
    assert m.id in win.items_in_box(win.plotter.renderer, whole, True)[1]
    win.project.set_model_locked([m.id], True)
    assert m.id not in win.items_in_box(win.plotter.renderer, whole, True)[1]
    assert project_to_display  # imported for the screen helper's side effects only


def test_line_still_draws_on_a_locked_orthophoto(win, tmp_path):
    """Drawing on top of a locked orthophoto still works (as in tests/test_bug8_line_on_tif.py for a locked group)."""
    from PIL import Image

    px = 20.0
    tif = tmp_path / "ortho.tif"
    Image.fromarray(np.full((32, 32, 3), (150, 170, 140), np.uint8)).save(tif, format="TIFF")
    photo = win.project.add_photo_ground(tif, local_corners=[[-5.0, 30.0], [30.0, 30.0], [30.0, -5.0], [-5.0, -5.0]])
    win.project.set_model_locked([photo.id], True)
    win._after_model_change()
    win.new_h.setValue(6.0)
    win.snap.setCurrentIndex(max(0, win.snap.findData(0.0)))
    z = float(photo.bounds()[1][2])
    win._in_plan = lambda x, y: False
    win._ground_point = lambda x, y: np.array([x / px, y / px, float(win.project.ground_z())])
    win._model_hit = lambda x, y: {"bid": None, "mid": photo.id, "pos": np.array([x / px, y / px, z]),
                                   "normal": np.array([0.0, 0.0, 1.0]), "obj": None, "cell": 0, "part": 0,
                                   "roof": False}
    win.set_mode("line")
    for x, y in ((40, 40), (200, 40), (200, 160), (40, 160), (40, 40)):
        assert win.click_at(x, y)
    assert len(win.project.buildings) == 1
    assert np.allclose(win.project.model(photo.id).matrix, photo.matrix) and win.project.model(photo.id).locked


def test_delete_on_a_locked_model_says_it_is_locked_not_erased(win):
    m = _ortho(win.project)
    win.project.set_model_locked([m.id], True)
    win._set_selection(set(), {m.id})
    win.delete_selection()
    said = win.statusBar().currentMessage()
    assert win.project.model(m.id) is not None
    assert "Erased" not in said and "locked" in said and "Unlock" in said, said
    assert win.selected_models == {m.id}  # still chosen, for Unlock


def test_delete_counts_only_what_went(win):
    kept, gone = _ortho(win.project), _ortho(win.project)
    win.project.set_model_locked([kept.id], True)
    win._set_selection(set(), {kept.id, gone.id})
    win.delete_selection()
    said = win.statusBar().currentMessage()
    assert [m.id for m in win.project.models] == [kept.id]
    assert "Erased 1 object(s)" in said and "1 locked" in said, said


def test_a_hidden_locked_model_stays_hidden_when_delete_leaves_it(win):
    m = _ortho(win.project)
    win.project.set_model_locked([m.id], True)
    win.hidden_models = {m.id}
    win.delete_items([], [m.id])
    assert win.hidden_models == {m.id}
