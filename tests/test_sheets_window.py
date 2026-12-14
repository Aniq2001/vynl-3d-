"""The Drawing sheets window (ui/sheets_window.py), phase 1: list, fields, saving, undo, menu entry."""
import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper.sheets import kinds, model, store
from postterra_sketchmapper.ui import sheets_window as sw
from postterra_sketchmapper.ui import store as ui_store
from sheets_fixtures import design_box, design_l_shape, design_two_buildings


class Host(QtWidgets.QWidget):
    def __init__(self, prj, selected=(), models=(), section=None):
        super().__init__()
        self.project = prj
        self._sel = list(selected)
        self.selected_models = set(models)
        self.section = section

    def _selected_building_ids(self):
        return list(self._sel)


@pytest.fixture
def clean_settings(qapp):
    s = ui_store.settings()
    old = {k: s.value(k) for k in (store.DRAWN_BY_KEY, sw.FOLDER_KEY)}
    s.remove(store.DRAWN_BY_KEY)
    s.remove(sw.FOLDER_KEY)
    yield
    for k, v in old.items():
        if v is None:
            s.remove(k)
        else:
            s.setValue(k, v)
    s.sync()


@pytest.fixture
def fake_kind():
    k = kinds.ViewKind("fake", "Fake view", lambda *a: None, lambda ctx: None, lambda ctx: "FAKE")
    off = kinds.register_view_kind(k)
    yield k
    off()


@pytest.fixture
def stand_ins(qapp):
    """Stand-in plan and section kinds (the built-in views come in a later task)."""
    offs = [kinds.register_view_kind(kinds.ViewKind(n, n.title(), lambda *a: None, lambda c: None, lambda c: n.upper()))
            for n in ("plan", "section")]
    yield
    for off in offs:
        off()


def _open(host):
    w = sw.SheetsWindow(host)
    return w


def test_menu_entry_only_when_switched_on(qapp, monkeypatch):
    host = Host(design_box())
    from postterra_sketchmapper import features
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "sheets", False)  # switched off: no entry
    assert sw.add_menu_entry(QtWidgets.QMenu(), host) is None
    monkeypatch.setitem(features.DEFAULTS, "sheets", True)  # on for everyone (the shipped default)
    menu = QtWidgets.QMenu()
    assert sw.add_menu_entry(menu, host) is not None
    monkeypatch.setitem(features.DEFAULTS, "sheets", False)
    monkeypatch.setenv("POSTTERRA_FEATURES", "sheets")
    menu = QtWidgets.QMenu()
    act = sw.add_menu_entry(menu, host)
    assert act is not None and act.text() == "Drawing sheets…"
    assert act in menu.actions()


def test_new_window_starts_with_a_plan_of_the_selection(qapp, clean_settings, fake_kind):
    prj = design_two_buildings()
    ids = [prj.buildings[1].id]
    w = _open(Host(prj, selected=ids))
    sheets = store.sheets_of(prj)
    assert [s.name for s in sheets] == ["Sheet 1"]
    assert len(sheets[0].views) == 1
    assert sheets[0].views[0].items == {"buildings": ids, "models": [], "rooms": []}
    assert w.sheet_list.count() == 1 and w.view_list.count() == 1
    assert "1 item" in w.shows.text() and "selection" in w.shows.text()
    w2 = _open(Host(design_box()))
    assert store.sheets_of(w2.prj)[0].views[0].items is None
    assert w2.shows.text() == "Whole design"


def test_new_window_plan_is_a_plan(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    assert store.sheets_of(prj)[0].views[0].kind == "plan"
    assert w.view_list.item(0).text() == "Plan"


def test_changes_are_saved_with_one_undo_step_each(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    n0 = len(prj._undo)
    w.paper.setCurrentText("A1")
    w.paper.activated.emit(w.paper.currentIndex())
    assert store.sheets_of(prj)[0].paper == "A1" and len(prj._undo) == n0 + 1
    w.title_edit.setText("GROUND FLOOR")
    w.title_edit.editingFinished.emit()
    w.title_edit.editingFinished.emit()  # no change, no second step
    assert store.sheets_of(prj)[0].title == "GROUND FLOOR" and len(prj._undo) == n0 + 2
    w.add_sheet()
    assert [s.name for s in store.sheets_of(prj)] == ["Sheet 1", "Sheet 2"] and len(prj._undo) == n0 + 3
    w.remove_sheet()
    assert len(store.sheets_of(prj)) == 1 and len(prj._undo) == n0 + 4
    w.orient.setCurrentIndex(1)
    w.orient.activated.emit(1)
    assert store.sheets_of(prj)[0].landscape is False and len(prj._undo) == n0 + 5
    assert prj.undo()
    assert store.sheets_of(prj)[0].landscape is True


def test_drawn_by_is_remembered(qapp, clean_settings):
    assert store.last_drawn_by() == ""
    w = _open(Host(design_box()))
    w.drawn_by_edit.setText("A. Builder")
    w.drawn_by_edit.editingFinished.emit()
    assert store.last_drawn_by() == "A. Builder"
    w2 = _open(Host(design_box()))
    assert w2.drawn_by_edit.text() == "A. Builder"
    assert store.sheets_of(w2.prj)[0].drawn_by == "A. Builder"


def test_section_tool_plane_button(qapp, clean_settings, stand_ins):
    prj = design_box()
    sec = {"origin": (5.0, 3.0, 0.0), "normal": (1.0, 0.0, 0.0)}
    w = _open(Host(prj, section=sec))
    sh = store.sheets_of(prj)[0]
    sh.views.append(model.ViewSpec("section", 100))
    store.set_sheets(prj, [sh])
    w.reload_if_changed()
    w.view_list.setCurrentRow(1)
    assert w.plane_btn.isEnabled()
    w.plane_btn.click()
    o = store.sheets_of(prj)[0].views[1].options
    assert o["origin"] == [5.0, 3.0, 0.0] and o["normal"] == [1.0, 0.0, 0.0]
    # a vertical plane (looking straight down) cannot be a section
    w.win.section = {"origin": (0, 0, 1.0), "normal": (0.0, 0.0, 1.0)}
    w._show_view()
    assert not w.plane_btn.isEnabled()
    w.win.section = None
    w._show_view()
    assert not w.plane_btn.isEnabled()


def test_unknown_view_kind_is_listed_as_not_available(qapp, clean_settings):
    prj = design_box()
    prj.sheets = [{"name": "S", "views": [{"kind": "nosuchkind", "scale": 500, "options": {"path": 3}, "future": 1}]}]
    w = _open(Host(prj))
    assert w.view_list.count() == 1
    assert w.view_list.item(0).text() == "nosuchkind (not available in this copy)"
    assert not w.scale.isEnabled() and not w.hidden.isEnabled() and not w.view_title.isEnabled()
    # it is kept as it was
    assert prj.sheets[0]["views"][0]["future"] == 1 and prj.sheets[0]["views"][0]["options"] == {"path": 3}


def test_add_view_lists_registered_kinds(qapp, clean_settings, fake_kind):
    prj = design_box()
    w = _open(Host(prj))
    w._fill_add_menu()
    labels = [a.text() for a in w.add_view_menu.actions()]
    assert labels == ["Plan", "Section", "Elevation", "Site plan", "Fake view"]
    w.add_view_menu.actions()[-1].trigger()
    views = store.sheets_of(prj)[0].views
    assert [v.kind for v in views] == ["plan", "fake"]
    assert w.view_list.count() == 2 and w.view_list.currentRow() == 1
    w.remove_view()
    assert len(store.sheets_of(prj)[0].views) == 1
    kinds.VIEW_KINDS.pop("fake")  # what unregistering does
    w._fill_add_menu()
    assert "Fake view" not in [a.text() for a in w.add_view_menu.actions()]
    kinds.VIEW_KINDS["fake"] = fake_kind


def test_a_kind_that_is_not_available_is_not_offered(qapp, clean_settings):
    k = kinds.ViewKind("nope", "Nope", lambda *a: None, lambda c: None, lambda c: "", available=lambda prj: False)
    off = kinds.register_view_kind(k)
    try:
        w = _open(Host(design_box()))
        w._fill_add_menu()
        assert "Nope" not in [a.text() for a in w.add_view_menu.actions()]
    finally:
        off()


def test_reloads_after_undo_in_the_main_window(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    w.add_sheet()
    assert w.sheet_list.count() == 2
    assert prj.undo()
    assert w.reload_if_changed() is True
    assert w.sheet_list.count() == 1
    assert w.reload_if_changed() is False


def test_the_preview_never_crashes_the_window(qapp, clean_settings, monkeypatch):
    w = _open(Host(design_box()))
    import postterra_sketchmapper.sheets.layout as layout

    monkeypatch.setattr(layout, "compose", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad sheet")))
    w.refresh_preview()
    assert w.warnings.text() == ""  # not shown yet: nothing is drawn
    w.show()  # drawn on show
    assert "bad sheet" in w.warnings.text()
    w.close()


def test_preview_shows_a_picture(qapp, clean_settings):
    import time

    w = _open(Host(design_two_buildings()))
    w.resize(1100, 650)
    w.show()
    w.schedule_preview()
    deadline = time.time() + 5
    while w._preview_img is None and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert w._preview_img is not None and not w._preview_img.isNull()
    pm = w.preview.pixmap()
    assert pm is not None and not pm.isNull()
    assert "could not" not in w.warnings.text().lower()
    w.close()


def test_export_pdf_dxf_and_png_write_files(qapp, clean_settings, tmp_path):
    w = _open(Host(design_two_buildings()))
    w._ask_path = lambda title, suffix, flt: str(tmp_path / ("out" + suffix))
    assert w.export_pdf() and (tmp_path / "out.pdf").read_bytes()[:4] == b"%PDF"
    assert w.export_dxf() and (tmp_path / "out.dxf").stat().st_size > 100
    assert w.save_png() and (tmp_path / "out.png").read_bytes()[:4] == b"\x89PNG"
    assert w._folder() == str(tmp_path)
    assert "Could not" not in w.warnings.text()
    w._ask_path = lambda *a: ""
    assert w.export_pdf() is None


def test_export_errors_go_to_the_warnings(qapp, clean_settings, tmp_path, monkeypatch):
    w = _open(Host(design_box()))
    monkeypatch.setattr(w, "_ask_path", lambda title, suffix, flt: str(tmp_path / ("x" + suffix)))
    import postterra_sketchmapper.sheets.paint as paint

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(paint, "export_pdf", boom)
    assert w.export_pdf() is None
    assert "boom" in w.warnings.text()


def test_fit_uses_the_designs_size(qapp, clean_settings, stand_ins):
    prj = design_two_buildings()  # about 32 x 10 m on A3 landscape: 420-40 wide
    w = _open(Host(prj))
    w.scale.setCurrentIndex(w.scale.findData(20))
    w.scale.activated.emit(w.scale.currentIndex())
    w.fit_btn.click()
    assert store.sheets_of(prj)[0].views[0].scale == 100
    assert w.scale.currentData() == 100


def test_section_plane_can_be_dropped_by_looking_or_offset(qapp, clean_settings, stand_ins):
    prj = design_box()
    sec = {"origin": (5.0, 3.0, 0.0), "normal": (1.0, 0.0, 0.0)}
    w = _open(Host(prj, section=sec))
    sh = store.sheets_of(prj)[0]
    sh.views.append(model.ViewSpec("section", 100))
    store.set_sheets(prj, [sh])
    w.reload_if_changed()
    w.view_list.setCurrentRow(1)
    w.plane_btn.click()
    assert "origin" in store.sheets_of(prj)[0].views[1].options
    assert w.looking.isEnabled() and w.offset.isEnabled()
    n = len(prj._undo)
    w.looking.setCurrentIndex(2)
    w.looking.activated.emit(2)
    o = store.sheets_of(prj)[0].views[1].options
    assert "origin" not in o and "normal" not in o and o["side"] == "S" and len(prj._undo) == n + 1
    w.plane_btn.click()
    w.offset.setValue(1.5)
    w.offset.editingFinished.emit()
    o = store.sheets_of(prj)[0].views[1].options
    assert "origin" not in o and o["offset"] == 1.5


def test_site_view_is_fitted_like_a_plan(qapp, clean_settings, fake_kind):
    prj = design_two_buildings()
    w = _open(Host(prj))
    sh = w._cur_sheet()
    plan = model.ViewSpec("plan", 100)
    site = model.ViewSpec("site", 100)
    assert w._fit_for(sh, site) == w._fit_for(sh, plan)


def test_spin_box_changes_make_one_undo_step(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    n = len(prj._undo)
    for v in (1.3, 1.4, 1.5, 1.6):  # holding an arrow
        w.cut_height.setValue(v)
    assert len(prj._undo) == n  # nothing saved yet
    w.flush_spin()
    assert len(prj._undo) == n + 1
    assert store.sheets_of(prj)[0].views[0].options["cut_above"] == 1.6
    w.cut_height.setValue(2.0)
    w.cut_height.editingFinished.emit()
    assert len(prj._undo) == n + 2


def test_pending_spin_edit_is_saved_when_switching_view(qapp, clean_settings, stand_ins):
    prj = design_box()
    w = _open(Host(prj))
    sh = store.sheets_of(prj)[0]
    sh.views.append(model.ViewSpec("section", 100))
    store.set_sheets(prj, [sh])
    w.reload_if_changed()
    w.view_list.setCurrentRow(0)
    w.cut_height.setValue(2.5)
    w.view_list.setCurrentRow(1)  # switch at once, before the timer
    v = store.sheets_of(prj)[0].views
    assert v[0].options["cut_above"] == 2.5 and "cut_above" not in v[1].options
    w.show()
    w.view_list.setCurrentRow(0)
    w.cut_height.setValue(3.0)
    w.hide()
    assert store.sheets_of(prj)[0].views[0].options["cut_above"] == 3.0


def test_a_new_project_in_the_main_window_never_gets_the_old_sheets(qapp, clean_settings):
    a, b = design_box(), design_two_buildings()
    host = Host(a)
    w = _open(host)
    a_sheets = [dict(d) for d in a.sheets]
    w.title_edit.setText("OLD PROJECT TITLE")  # typed, not yet saved
    host.project = b
    w.title_edit.editingFinished.emit()  # the edit lands after the switch
    assert a.sheets == a_sheets  # A unchanged
    assert "OLD PROJECT TITLE" not in str(b.sheets)
    assert [s.name for s in store.sheets_of(b)] == ["Sheet 1"]  # B got its own starting sheet only
    assert w.prj is b and w.title_edit.text() == ""
    w.title_edit.setText("NEW")
    w.title_edit.editingFinished.emit()
    assert store.sheets_of(b)[0].title == "NEW" and a.sheets == a_sheets


def test_undo_in_the_main_window_refreshes_the_preview(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    w.add_sheet()
    w._timer.stop()
    prj.undo()
    assert w.reload_if_changed() and w._timer.isActive()


def test_selected_rooms_are_kept_in_the_view_items(qapp, clean_settings):
    host = Host(design_box())
    host.selected_rooms = {5, 2}
    w = _open(host)
    v = store.sheets_of(host.project)[0].views[0]
    assert v.items == {"buildings": [], "models": [], "rooms": [2, 5]}
    assert "2 items" in w.shows.text()
    w2 = _open(Host(design_box(), selected=[]))  # a host without rooms: no "rooms" key problem
    assert store.sheets_of(w2.prj)[0].views[0].items is None


@pytest.mark.parametrize("design", [design_two_buildings, design_l_shape])
@pytest.mark.parametrize("paper", ["A3", "A4"])
def test_suggested_scale_fits_the_sheet(qapp, clean_settings, design, paper):
    from postterra_sketchmapper.sheets import layout

    prj = design()
    w = _open(Host(prj))
    sh = w._cur_sheet()
    sh.paper, sh.landscape = paper, True
    for kind in ("plan", "elevation"):  # each on a sheet of its own
        sh.views = [w._new_view(kind, sh)]
        if kind == "elevation":
            sh.views[0].options["side"] = "S"
        w._commit()
        assert sh.views[0].scale == w._fit_for(sh, sh.views[0])
        sd = layout.compose(prj, sh, "T")
        assert not [x for x in sd.warnings if "does not fit" in x], (kind, sd.warnings)


# ---- final review fixes -------------------------------------------------------------------------------------------

def _top_bar(host, name):
    """The main window's top bar, as gui.py makes it: it shows the open file's name (set_file_name)."""
    from PySide6 import QtGui
    from postterra_sketchmapper.ui.topbar import TopBar

    host.top_bar = TopBar(QtWidgets.QMenu(), QtGui.QAction("u"), QtGui.QAction("r"), ["One", "Two"])
    host.top_bar.set_file_name(name)
    return host.top_bar


def test_title_block_and_file_names_come_from_the_open_project_file(qapp, clean_settings, tmp_path, monkeypatch):
    from postterra_sketchmapper.sheets import layout
    from postterra_sketchmapper.ui import save_as

    prj = design_box()
    host = Host(prj)
    bar = _top_bar(host, "Untitled design")  # what File > New shows
    w = _open(host)
    assert w._project_name() == ""
    assert "Untitled design" in layout.compose(prj, w._cur_sheet(), w._project_name()).drawing.texts()
    bar.set_file_name("Kampung House.ptsm")  # what opening a project shows (gui._project_opened)
    assert w._project_name() == "Kampung House"
    assert "Kampung House" in layout.compose(prj, w._cur_sheet(), w._project_name()).drawing.texts()
    seen = {}

    def fake(parent, title, start, flt):
        seen["start"] = start
        return "", ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(fake))
    w.export_pdf()
    assert seen["start"].endswith("Kampung House.pdf")
    # Save as a project: the top bar (and so the title block) names the new file
    host.statusBar = lambda: QtWidgets.QStatusBar()
    host.cmd_bar = type("Log", (), {"log": lambda self, text: None})()
    host.error = lambda *a, **k: pytest.fail(f"save failed: {a}")
    save_as.save_as(host, str(tmp_path / "Rumah Baru.ptsm"))
    assert bar.file_label.toolTip() == "Rumah Baru.ptsm" and w._project_name() == "Rumah Baru"
    bar.set_file_name("scan.las")  # a scan opened on its own: no project file, the design's own name
    prj.title = "Shop lots"
    assert w._project_name() == "Shop lots"


def _test_kind(name="testkind", options=None, extent=None):
    return kinds.ViewKind(name, "Test kind", lambda *a: None, lambda ctx: None, lambda ctx: "TEST KIND",
                          new_options=options, extent=extent)


def test_a_new_view_takes_its_kinds_options_and_fit_its_extent(qapp, clean_settings):
    calls = []

    def options(prj, items):
        calls.append(items)
        return {"thing": 7}

    off = kinds.register_view_kind(_test_kind(options=options, extent=lambda prj, spec: (60.0, 10.0)))
    try:
        prj = design_box()
        w = _open(Host(prj))
        w.add_view("testkind")
        v = store.sheets_of(prj)[0].views[1]
        assert v.options == {"thing": 7} and calls == [None]
        aw, ah = w._view_area(w._cur_sheet())
        assert v.scale == model.suggest_scale(60.0, 10.0, aw, ah, 45.0) == 200  # not the box's 10 x 6 m
        w.scale.setCurrentIndex(w.scale.findData(20))
        w.scale.activated.emit(w.scale.currentIndex())
        w.fit_btn.click()
        assert store.sheets_of(prj)[0].views[1].scale == 200
    finally:
        off()


def test_a_kind_whose_hooks_fail_or_say_nothing_still_adds_a_view(qapp, clean_settings, capsys):
    def bad(*a):
        raise RuntimeError("no profile here")

    off = kinds.register_view_kind(_test_kind(options=bad, extent=lambda prj, spec: None))
    try:
        prj = design_box()
        w = _open(Host(prj))
        w.add_view("testkind")
        v = store.sheets_of(prj)[0].views[1]
        assert v.options == {} and v.scale == w._fit_for(w._cur_sheet(), model.ViewSpec("plan", 100))
        assert "no profile here" in capsys.readouterr().err
    finally:
        off()
    off = kinds.register_view_kind(_test_kind(extent=bad))
    try:
        assert w._fit_for(w._cur_sheet(), model.ViewSpec("testkind", 100)) is not None  # the scene's bounds
    finally:
        off()


def _terrain(prj, x0, y0, x1, y1, z=0.0):
    from sheets_fixtures import add_model
    import numpy as np

    V = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    return add_model(prj, "Terrain", V, np.array([[0, 1, 2], [0, 2, 3]]), source="auto:terrain")


def test_site_plan_fit_covers_the_terrain_and_what_contributors_draw(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    sh = w._cur_sheet()
    plan, site = model.ViewSpec("plan", 100), model.ViewSpec("site", 100)
    assert w._fit_for(sh, site) == w._fit_for(sh, plan)
    _terrain(prj, -100, -60, 100, 60)
    assert w._fit_for(sh, plan) == 50 and w._fit_for(sh, site) == 1000  # 200 x 120 m of ground on A3
    off = kinds.register_contributor(("site",), lambda ctx: None, extent=lambda prj, spec: (-400, -10, 400, 10))
    try:
        assert w._fit_for(sh, site) == 1000
        assert kinds.view_extent(prj, site) == (800.0, 120.0)
    finally:
        off()
    assert kinds.view_extent(prj, site) == (200.0, 120.0)


def test_a_project_with_only_terrain_or_survey_data_starts_with_a_site_plan(qapp, clean_settings):
    from postterra_sketchmapper.project import Project

    prj = Project()
    _terrain(prj, -100, -60, 100, 60)
    w = _open(Host(prj))
    v = store.sheets_of(prj)[0].views[0]
    assert v.kind == "site" and v.scale == w._fit_for(w._cur_sheet(), v) == 1000
    prj2 = Project()
    prj2.survey_points = [{"id": "P1", "xyz": [1, 2, 3]}]
    _open(Host(prj2))
    assert store.sheets_of(prj2)[0].views[0].kind == "site"
    prj3 = design_box()
    _terrain(prj3, -100, -60, 100, 60)
    _open(Host(prj3))
    assert store.sheets_of(prj3)[0].views[0].kind == "plan"  # a building as well: a plan, as always


def test_export_shows_every_sheets_warnings(qapp, clean_settings, tmp_path):
    prj = design_two_buildings()
    w = _open(Host(prj))
    w.add_sheet()
    sh2 = w._sheets[1]
    sh2.paper = "A4"
    sh2.views = [model.ViewSpec("elevation", 20, options={"side": "S"})]
    w._commit()
    w.sheet_list.setCurrentRow(0)
    w._ask_path = lambda title, suffix, flt: str(tmp_path / ("out" + suffix))
    for export in (w.export_pdf, w.export_dxf):
        assert export()
        lines = w.warnings.text().split("\n")
        assert lines[0].startswith("Wrote ")
        assert "Sheet 2: SOUTH ELEVATION does not fit on A4 at 1:20: try 1:50 or a bigger paper." in lines[1:]


def test_preview_and_export_show_a_wait_cursor(qapp, clean_settings, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from postterra_sketchmapper.sheets import layout, paint

    seen = []
    real = layout.compose

    def compose(*a, **k):
        cur = QtWidgets.QApplication.overrideCursor()
        seen.append(None if cur is None else cur.shape())
        return real(*a, **k)

    monkeypatch.setattr(layout, "compose", compose)
    w = _open(Host(design_box()))
    w.show()
    w.refresh_preview()
    w._ask_path = lambda title, suffix, flt: str(tmp_path / ("out" + suffix))
    assert w.export_pdf()
    w.close()
    assert seen and all(s == Qt.WaitCursor for s in seen)
    assert QtWidgets.QApplication.overrideCursor() is None


def test_a_pending_spin_edit_never_overwrites_an_undo_in_the_main_window(qapp, clean_settings):
    prj = design_box()
    w = _open(Host(prj))
    w.add_sheet()
    w.sheet_list.setCurrentRow(0)
    w.cut_height.setValue(2.5)  # pending: saved 600 ms later
    assert prj.undo()  # Undo in the main window takes the second sheet away
    w.flush_spin()  # the timer fires
    assert [s.name for s in store.sheets_of(prj)] == ["Sheet 1"]
    assert "cut_above" not in store.sheets_of(prj)[0].views[0].options
    assert prj.can_redo and w.sheet_list.count() == 1
