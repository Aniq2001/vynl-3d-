"""The Ornament from a photo window (ui/ornament_dialog.py) and placing it with the mouse (ui/ornamenttools.py)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import box

from postterra_sketchmapper import ornament as orn
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.designs_panel import DesignsPanel
from postterra_sketchmapper.ui.ornament_dialog import OrnamentDialog
from postterra_sketchmapper.ui.ornamenttools import OrnamentTools


@pytest.fixture
def dlg(qapp):
    d = OrnamentDialog()
    d.show()
    QTest.qWait(10)
    yield d
    d.close()
    d.deleteLater()


def test_a_photo_is_traced_and_shown_with_its_usual_size(dlg):
    assert not dlg.ok.isEnabled()  # no photo yet
    assert dlg.set_photo(orn.sample_photo("rose", fold=12))
    tr = dlg.trace
    assert tr.shape == "round" and tr.fold == 12 and dlg.ok.isEnabled()
    assert "12 turns, each mirrored" in dlg.found.text() and "straightened" in dlg.notes.text()
    assert dlg.repeats.specialValueText() == "Auto (12)" and dlg.mirror.text() == "Mirrored (found: yes)"
    assert dlg.place() == "wall" and dlg.size_box.value() == 2.0 and dlg.depth_box.value() == 0.12
    assert dlg.piece_view.caption == "2.00 × 2.00 m"
    dlg.size_box.setValue(1.5)
    assert dlg.piece_view.caption == "1.50 × 1.50 m"
    st = dlg.settings()
    assert st == {"place": "wall", "size": 1.5, "thickness": 0.12, "glass": True, "textured": True}
    for view in (dlg.trace_view, dlg.piece_view):
        pm = view.grab()  # both draw without errors
        assert not pm.isNull()


def test_the_clean_up_can_be_chosen(dlg):
    dlg.set_photo(orn.sample_photo("rose", fold=12))
    dlg.repeats.setValue(1)  # trace it as it is
    dlg.mirror.setCheckState(Qt.Unchecked)
    dlg.retrace()
    assert dlg.trace.fold == 1 and not dlg.trace.mirror
    assert dlg.mirror.text() == "Mirrored"  # chosen, so no "found"
    assert dlg.options() == {"fold": 1, "bars": 0.0, "mirror": False}
    dlg.bars.setValue(10)
    dlg.retrace()
    assert dlg.options()["bars"] == 1.0
    dlg.set_photo(orn.sample_photo("grille"))  # a new photo: Auto again
    assert dlg.repeats.value() == 0 and dlg.mirror.checkState() == Qt.PartiallyChecked
    assert dlg.trace.name == "Grille" and dlg.place() == "facade"


def test_a_photo_without_an_ornament_says_so(dlg):
    dlg.set_photo(np.full((120, 160, 3), 90, np.uint8))
    assert dlg.trace is None and not dlg.ok.isEnabled()
    assert "one brightness" in dlg.found.text()


def test_the_designs_panel_has_a_from_a_photo_button(qapp):
    panel = DesignsPanel()
    hits = []
    panel.from_photo.connect(lambda: hits.append(1))
    assert "From a photo" in panel.photo_btn.text()
    panel.photo_btn.click()
    assert hits == [1]
    panel.deleteLater()


# ---------------------------------------------------------------- placing with the mouse (the mixin)
class _Plotter:
    def __init__(self):
        self.actors = {}

    def remove_actor(self, name, render=False):
        self.actors.pop(name, None)

    def render(self):
        pass


class Host(OrnamentTools, QtWidgets.QWidget):
    """What OrnamentTools uses of the main window."""

    def __init__(self, prj):
        QtWidgets.QWidget.__init__(self)
        self.project = prj
        self.click_mode = "select"
        self.is_presenting = False
        self.plotter = _Plotter()
        self.hints, self.selected, self.changes = [], [], 0
        self.face = None

    def set_mode(self, mode):
        self.click_mode = mode

    def _hint(self, text):
        self.hints.append(text)

    def _design_textured(self):
        return False

    def _after_model_change(self, select=None):
        self.changes += 1

    def select_group(self, gid):
        self.selected.append(gid)

    def _face_under(self, x, y):
        return self.face

    def _design_ground_point(self, x, y):
        return np.array([20.0, 4.0, 0.0])

    def _show_preview(self, lines, at, labels):
        self.plotter.actors["preview"] = (lines, labels)


@pytest.fixture
def host(qapp):
    prj = Project()
    b = prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    h = Host(prj)
    h.face = {"bid": b.id, "pos": np.array([6.0, 0.0, 5.0]), "normal": np.array([0.0, -1.0, 0.0])}
    yield h, b
    h.deleteLater()


def test_place_it_then_click_a_wall(host):
    h, b = host
    tr = orn.trace(orn.sample_photo("rose", fold=8))
    st = {"place": "wall", "size": 2.0, "thickness": 0.1, "glass": True, "textured": False}
    assert h.start_ornament(tr, st) and h.click_mode == "ornament"
    assert "Click a wall to push in the rose window" in h.hints[-1]
    h._ornament_mouse_move(10, 10)
    lines, labels = h.plotter.actors["preview"]
    assert len(lines[0]) == orn.CIRCLE_SIDES + 1 and lines[0][:, 1].max() < 0  # just in front of the wall
    steps = len(h.project._undo)
    assert h._ornament_click(10, 10, ctrl=True)  # Ctrl: another one next
    assert h.click_mode == "ornament" and len(h.project._undo) == steps + 1
    h.face = {"bid": b.id, "pos": np.array([0.0, 4.0, 5.0]), "normal": np.array([-1.0, 0.0, 0.0])}
    assert h._ornament_click(10, 10)
    assert h.click_mode == "select" and h._ornament is None and len(h.project.groups) == 2
    assert len(h.project.definitions) == 1 and h.selected == [g.id for g in h.project.groups]
    assert "pushed" in h.hints[-1] and "Ctrl+Z" in h.hints[-1]
    h.face = None
    h.start_ornament(tr, st)
    assert not h._ornament_click(10, 10) and "Click a wall" in h.hints[-1]


def test_a_wall_too_small_and_the_ground(host):
    h, _b = host
    tr = orn.trace(orn.sample_photo("grille"))
    h.start_ornament(tr, {"place": "wall", "size": 30.0, "thickness": 0.05, "glass": False, "textured": False})
    assert not h._ornament_click(10, 10) and "no room" in h.hints[-1]
    h.start_ornament(tr, {"place": "ground", "size": 3.0, "thickness": 0.05, "glass": False, "textured": False})
    assert "Click the ground or a floor to stand the grille" in h.hints[-1]
    h._ornament_mouse_move(5, 5)
    assert "preview" in h.plotter.actors
    assert h._ornament_click(5, 5)
    g = h.project.groups[-1]
    assert np.allclose(g.matrix[:3, 3], (20.0, 4.0, 0.0))
    assert "stood up" in h.hints[-1]


def test_open_the_window_without_showing_it(host, monkeypatch):
    h, _b = host
    dlg = h.open_ornament_dialog(orn.sample_photo("rose", fold=6), show=False)
    assert isinstance(dlg, QtWidgets.QDialog) and dlg.trace.fold == 6
    assert not dlg.real.isChecked()  # follows the Designs panel's Real textures
    assert h.start_ornament(dlg.trace, dlg.settings()) and h.click_mode == "ornament"
    dlg.deleteLater()
    h.is_presenting = True
    assert h.open_ornament_dialog(orn.sample_photo("rose"), show=False) is None
