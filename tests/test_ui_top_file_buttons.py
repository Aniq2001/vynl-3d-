"""New, Open, Save, Save as and Import 3D model have buttons on the top bar, and the bar is compact (17 December)."""
import pytest
from PySide6 import QtGui, QtWidgets

from postterra_sketchmapper.ui.topbar import BAR_H, FILE_BUTTONS, TopBar


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_each_button_runs_the_menus_own_command(qapp):
    mb = QtWidgets.QMenu()
    m = mb.addMenu("&File")
    ran = []
    for words, _icon in FILE_BUTTONS:
        m.addAction(words + "…", lambda words=words: ran.append(words), QtGui.QKeySequence("Ctrl+O"))
    top = TopBar(mb, QtGui.QAction("Undo"), QtGui.QAction("Redo"), ["Start"])
    assert list(top.file_btns) == [w for w, _i in FILE_BUTTONS]
    for b in top.file_btns.values():
        assert not b.icon().isNull() and b.toolTip().endswith("(Ctrl+O)")
        b.click()
    assert ran == [w for w, _i in FILE_BUTTONS]
    m.actions()[2].setEnabled(False)
    assert not top.file_btns["Save project"].isEnabled()


def test_they_stand_between_the_files_name_and_the_views(win, qapp):
    win.resize(1700, 900)
    win.show()
    for _ in range(5):
        qapp.processEvents()
    top = win.top_bar
    assert len(top.file_btns) == 7 and top.height() == BAR_H == 44
    x = lambda w: w.mapTo(win, w.rect().topLeft()).x()  # noqa: E731
    last = top.file_btns["Import 3D model"]
    assert x(top.menu_btn) < x(top.file_btns["New model"]) < x(last) < x(top.file_btns["Put an aerial photo"])
    assert x(top.file_btns["Put an aerial photo"]) < x(win.view_bar_widget)
    tips = [b.toolTip() for b in top.file_btns.values()]
    assert tips == ["New model  (Ctrl+N)", "Open project  (Ctrl+O)", "Save project  (Ctrl+S)",
                    "Save as  (Ctrl+Shift+S)", "Import 3D model  (Ctrl+I)",
                    "TIFF / GeoTIFF Photo Studio (Cut & Enhance)",
                    "Put an aerial photo or GeoTIFF map under the design"]
