"""The Drawing sheets window (ui/sheets_window.py), phase 1: list, fields, saving, undo, menu entry."""
import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper.sheets import kinds, model, store
from postterra_sketchmapper.ui import sheets_window as sw
from postterra_sketchmapper.ui import store as ui_store
from sheets_fixtures import design_box, design_two_buildings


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
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    assert sw.add_menu_entry(QtWidgets.QMenu(), host) is None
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
    assert sheets[0].views[0].items == {"buildings": ids, "models": []}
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
    prj.sheets = [{"name": "S", "views": [{"kind": "profile", "scale": 500, "options": {"path": 3}, "future": 1}]}]
    w = _open(Host(prj))
    assert w.view_list.count() == 1
    assert w.view_list.item(0).text() == "profile (not available in this copy)"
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
    assert "bad sheet" in w.warnings.text()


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
