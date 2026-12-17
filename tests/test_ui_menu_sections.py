"""The ☰ menu keeps files, the map and 3D Warehouse apart: File has only file commands, Map has the place, the map
pictures and the map files (Google Earth, File Geodatabase, ArcGIS scene layers), and 3D Warehouse has the ready-made
models. Both new sections come straight after File, each with its own icon in the ☰ panel."""
import pytest
from PySide6 import QtGui

MAP_TEXTS = ["Location on Earth…", "Find location on the map… (LOCATE)",
             "Import Google Earth (KMZ, KML)…", "Import File Geodatabase (GDB)…",
             "Import ArcGIS scene layer package (SLPK)…"]
WAREHOUSE_TEXTS = ["3D Warehouse… (ready-made models)", "SketchUp 3D Warehouse…",
                   "Save to My warehouse… (the selection)", "Add a sample model"]


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _menus(win) -> dict:
    return {a.text().replace("&", ""): a.menu() for a in win.main_menu.actions() if a.menu() is not None}


def _texts(menu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_map_and_3d_warehouse_come_straight_after_file(win):
    assert list(_menus(win))[:4] == ["File", "Map", "3D Warehouse", "Edit"]


def test_file_keeps_only_file_commands(win):
    file_menu = _menus(win)["File"]
    texts = _texts(file_menu)
    assert not set(texts) & set(MAP_TEXTS + WAREHOUSE_TEXTS), texts
    subs = {a.text() for a in file_menu.actions() if a.menu() is not None}
    assert subs <= {"Export other formats", "Drawing sheets tools"}, subs
    assert not any("map" in t.lower() for t in texts), texts
    keys = {a.text(): a.shortcut().toString() for a in file_menu.actions()}
    assert keys["Export…"] == "Ctrl+E" and keys["Export 3D model…"] == "Ctrl+Alt+E"
    assert keys["Import 3D model…"] == "Ctrl+I" and keys["Open a scan… (LAS, LAZ, BIN, OBJ)"] == "Ctrl+Shift+O"


def test_map_holds_the_place_the_map_pictures_and_the_map_files(win):
    from postterra_sketchmapper.ui.maptools import MAP_FORMATS

    map_menu = _menus(win)["Map"]
    acts = map_menu.actions()
    texts = _texts(map_menu)
    assert set(MAP_TEXTS) <= set(texts), texts
    assert win.map_act in acts and win.photo_act in acts
    export = next(a.menu() for a in acts if a.menu() is not None)
    assert export.title() == "Export for maps"
    assert _texts(export) == [t for t, _f, _tip in MAP_FORMATS.values()]


def test_3d_warehouse_holds_the_warehouse_commands(win, monkeypatch):
    from postterra_sketchmapper.ui.warehouse_window import SKETCHUP_PAGE

    wh = _menus(win)["3D Warehouse"]
    assert _texts(wh) == WAREHOUSE_TEXTS
    assert win.warehouse_act in wh.actions() and win.save_warehouse_act in wh.actions()
    assert not any(t.startswith("3D Warehouse") for t in _texts(_menus(win)["View"])), "View still has 3D Warehouse"
    opened = []
    monkeypatch.setattr(win, "open_warehouse", lambda query=None, place=None: opened.append(place))
    next(a for a in wh.actions() if a.text() == "SketchUp 3D Warehouse…").trigger()
    assert opened == [SKETCHUP_PAGE]


def test_the_menu_panel_shows_map_and_3d_warehouse_with_their_icons(win):
    from postterra_sketchmapper.ui.menupanel import read_menu

    sections = {s.title: s for s in read_menu(win.main_menu)}
    assert sections["Map"].icon == "map" and sections["3D Warehouse"].icon == "building-warehouse"
    assert "Location on Earth…" in [i.text for i in sections["Map"].items]
    assert "Location on Earth…" not in [i.text for i in sections["File"].items]
    assert isinstance(win.map_act, QtGui.QAction)
