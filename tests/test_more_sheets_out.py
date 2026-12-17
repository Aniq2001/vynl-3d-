"""Sheets made in one go and how they get out: sets, set-ups, DXF dimensions and true size, printing, SVG, the window
(sheets/sets.py, dxfmodel.py, printing.py, ui/more_sheets.py, ui/sheet_dialogs.py)."""
import ezdxf
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.sheets import block, dxfout, layout, model, pictures, printing, sets, settings
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec
from sheets_fixtures import add_model, design_gable, design_two_buildings, room_ring_mesh
from test_more_sheets import camera, png, storeys  # noqa: F401  (a fixture)


# =========================================================================== sets and set-ups
def test_a_ready_set_is_numbered_and_fits(storeys):  # noqa: F811
    got = sets.ready_set(storeys, like=Sheet(drawn_by="Me"), start=3)
    assert [s.name for s in got] == ["3 Site plan", "4 Ground floor plan", "5 First floor plan", "6 South elevation",
                                     "7 North elevation", "8 East elevation", "9 West elevation", "10 Section A",
                                     "11 Section B", "12 Schedule"]
    assert [s.number for s in got] == [str(i) for i in range(3, 13)] and {s.drawn_by for s in got} == {"Me"}
    warnings = []
    layout.compose_all(storeys, got, warnings=warnings)
    assert not warnings
    for kind in ("plan", "elevation", "section"):
        assert len({v.scale for s in got for v in s.views if v.kind == kind}) == 1
    assert [v.options["cut_above"] for s in got for v in s.views if v.kind == "plan"] == [1.2, 4.2]
    one = sets.ready_set(storeys, ("elevations", "sections"), together=True)
    assert [len(s.views) for s in one] == [4, 2] and not [w for s in one for w in layout.compose(storeys, s).warnings]


@pytest.mark.parametrize("size", [0.2, 3, 60, 900])
def test_the_set_fits_small_and_big_designs(size):
    prj = Project()
    prj.add_building(box(0, 0, size, size * 0.6), size * 0.2)
    got = sets.ready_set(prj)
    assert not [w for s in got for w in layout.compose(prj, s).warnings]
    plan = next(v for s in got for v in s.views if v.kind == "plan")
    assert size * 1000 / plan.scale > 30  # and is not a speck


@pytest.mark.parametrize("size", [(12, 8), (60, 9), (9, 60)])
def test_the_drawings_of_a_set_stand_in_the_middle(size):
    prj = Project()
    prj.add_building(box(0, 0, *size), 4.0)
    for s in sets.ready_set(prj):
        s = model.sheet_from_dict(model.sheet_to_dict(s))  # it is saved with the sheet
        x0, y0, x1, y1 = layout.view_area(s)
        bx0, by0, bx1, by1 = layout.compose(prj, s).boxes[0]
        if s.views[0].kind == "table":
            assert bx0 - x0 < 5 and y1 - by1 < 5
            continue
        assert bx0 >= x0 and by0 >= y0 and bx1 <= x1 and by1 <= y1
        assert abs((by0 - y0) - (y1 - by1)) < 0.5
        beside_arrow = by1 > y1 - layout.ARROW_ZONE and bx1 > x1 - layout.ARROW_ZONE - 1
        assert beside_arrow or abs((bx0 - x0) - (x1 - bx1)) < 0.5
        if s.views[0].kind in layout._NORTH_KINDS:
            assert bx1 <= x1 - layout.ARROW_ZONE + 1e-6 or by1 <= y1 - layout.ARROW_ZONE + 1e-6


def test_a_set_of_an_empty_project_does_not_raise():
    assert len(sets.ready_set(Project(), tuple(sets.PARTS))) == 11


def test_set_ups_go_to_another_project():
    s = Sheet(name="Front", date="1 Jan", views=[
        ViewSpec("plan", 30, items={"buildings": [1], "models": []}, options={"hatch": "brick"}),
        ViewSpec("view3d", 100, options={"camera": camera((9, 9, 9)), "draw": "both"})], extra={"dims": {"unit": "mm"}})
    block.put(s, {"company": "Acme", "client": "Somebody"})
    sets.save_setup("My: set", [s])
    assert "My_ set" in sets.setup_names()
    new = sets.use_setup(design_gable(), "My: set", [Sheet(name="front")], fit=False)
    assert [(n.name, n.number, n.date) for n in new] == [("Front (2)", "2", "")]
    v = new[0].views[0]
    assert v.items is None and v.scale == 30 and v.options["hatch"] == "brick"
    assert "camera" not in new[0].views[1].options
    assert block.of(new[0]) == {"company": "Acme"} and new[0].extra["dims"] == {"unit": "mm"}
    sets.delete_setup("My: set")
    assert "My_ set" not in sets.setup_names()
    for bad in ("", " .. ", "nothing here"):
        with pytest.raises(sets.SetupError):
            sets.load_setup(bad)
    (sets._folder() / "broken.json").write_text("{", "utf-8")
    with pytest.raises(sets.SetupError, match="could not be read"):
        sets.load_setup("broken")
    sets.delete_setup("broken")


# =========================================================================== DXF
def test_dimensions_are_real_and_measure_what_they_say(tmp_path):
    prj = design_two_buildings()
    sheets = [Sheet(name="mm", views=[ViewSpec("plan", 200)], extra={"dims": {"unit": "mm", "decimals": 0}}),
              Sheet(name="m", views=[ViewSpec("plan", 200)]),
              Sheet(name="ft", views=[ViewSpec("plan", 200)], extra={"dims": {"unit": "ft_in"}})]
    plain = ezdxf.readfile(dxfout.export_dxf(prj, sheets, tmp_path / "a.dxf"))
    assert not plain.layout("m").query("DIMENSION")
    doc = ezdxf.readfile(dxfout.export_dxf(prj, sheets, tmp_path / "b.dxf", real_dims=True, model_unit="m"))
    assert not doc.audit().errors and doc.header["$INSUNITS"] == 6
    for name, per_m in (("mm", 1000), ("m", 1), ("ft", 1)):
        dims = doc.layout(name).query("DIMENSION")
        assert len(dims) > 8 and not doc.layout(name).query("LWPOLYLINE[layer=='PT-DIM']")
        sizes = [d.get_measurement() * d.override().get("dimlfac", 1) for d in dims]
        assert min(abs(v - 10 * per_m) for v in sizes) < 1e-6 * per_m
        if name != "ft":
            assert all(d.dxf.text == "<>" for d in dims)
        for d in dims:  # drawn with its text
            assert any(e.dxftype() == "MTEXT" for e in d.get_geometry_block())


@pytest.mark.parametrize("unit, per_m, code", [("m", 1, 6), ("mm", 1000, 4)])
def test_model_space_is_true_size_with_tags_as_layers(tmp_path, unit, per_m, code):
    prj = design_two_buildings()
    add_model(prj, "Room", *room_ring_mesh(50, 1, 58, 7, 0.3, 3), layer="Walls/new")
    sheets = [Sheet(views=[ViewSpec("plan", 200), ViewSpec("elevation", 200, options={"side": "S"}), ViewSpec("table")])]
    doc = ezdxf.readfile(dxfout.export_dxf(prj, sheets, tmp_path / "a.dxf", real_dims=True, model_unit=unit))
    msp = doc.modelspace()
    assert doc.header["$INSUNITS"] == code and not doc.audit().errors
    P = np.vstack([np.array([p[:2] for p in e.get_points()]) for e in msp.query("LWPOLYLINE[layer=='Walls_new']")])
    plan, up = P[P[:, 0] < 59 * per_m], P[P[:, 0] > 59 * per_m]
    assert plan.min(0) == pytest.approx((50 * per_m, 1 * per_m)) and plan.max(0) == pytest.approx((58 * per_m, 7 * per_m))
    assert np.ptp(up, axis=0) == pytest.approx((8 * per_m, 3 * per_m), abs=0.01 * per_m)
    d = min(msp.query("DIMENSION"), key=lambda d: abs(d.get_measurement() - 10 * per_m))
    assert d.get_measurement() * d.override().get("dimlfac", 1) == pytest.approx(10)
    assert "Footprint" not in {e.dxf.text for e in msp.query("TEXT")}  # the table is only on the sheet


def test_pictures_are_left_out_of_a_dxf_with_a_word(tmp_path):
    w = []
    sh = Sheet(views=[ViewSpec("picture", options={"data": pictures.encode(png())})])
    dxfout.export_dxf(Project(), [sh], tmp_path / "a.dxf", warnings=w)
    assert len(w) == 1 and "use PDF" in w[0]


# =========================================================================== printing and SVG
def _pdf_printer(path):
    from PySide6 import QtPrintSupport

    p = QtPrintSupport.QPrinter(QtPrintSupport.QPrinter.HighResolution)
    p.setOutputFormat(QtPrintSupport.QPrinter.PdfFormat)
    p.setOutputFileName(str(path))
    return p


def test_printing_is_at_true_scale(qapp, tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 4.0)
    sheets = [Sheet(views=[ViewSpec("plan", 100)]), Sheet(paper="A1", views=[ViewSpec("plan", 20)]),
              Sheet(paper="A4", landscape=False, views=[ViewSpec("plan", 100)])]
    sds = layout.compose_all(prj, sheets)

    def size_mm(page):
        return page.rect.width / 72 * 25.4, page.rect.height / 72 * 25.4

    def rects(page):
        return [(r.width / 72 * 25.4, r.height / 72 * 25.4) for r in (d["rect"] for d in page.get_drawings())]

    assert printing.print_sheets(_pdf_printer(tmp_path / "a.pdf"), sds) == 3
    with pymupdf.open(tmp_path / "a.pdf") as doc:
        for page, paper, w in zip(doc, ((420, 297), (841, 594), (210, 297)), (100, 500, 100)):
            assert size_mm(page) == pytest.approx(paper, abs=0.5)
            assert any(a == pytest.approx(w, abs=0.1) and b == pytest.approx(w * 0.6, abs=0.1) for a, b in rects(page))
    p = _pdf_printer(tmp_path / "b.pdf")  # A4 in the printer, an A3 sheet
    printing.set_paper(p, sds[2])
    assert printing.too_small(p, sds[:1]) and not printing.too_small(p, sds[2:]) and printing.has_paper_of(p, sds[2])
    printing.print_sheets(p, sds[:1], keep_paper=True, shrink=True)
    with pymupdf.open(tmp_path / "b.pdf") as doc:
        assert size_mm(doc[0]) == pytest.approx((297, 210), abs=0.5)
        assert any(a == pytest.approx(100 * 297 / 420, abs=0.2) and b == pytest.approx(0.6 * a, abs=0.2)
                   for a, b in rects(doc[0]))
    with pytest.raises(ValueError):
        printing.print_sheets(p, [])


def test_svg_is_as_big_as_the_paper(qapp, tmp_path):
    sd = layout.compose(design_gable(), Sheet(views=[ViewSpec("plan", 100)]))
    text = printing.write_svg(sd, tmp_path / "a.svg", "House").read_text("utf-8")
    assert 'width="420mm" height="297mm"' in text and "10.00" in text and "<title>House</title>" in text


# =========================================================================== the window
@pytest.fixture(scope="module")
def win(qapp, tmp_path_factory):
    import os

    os.environ["POSTTERRA_HOME"] = str(tmp_path_factory.mktemp("home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


@pytest.fixture
def sheets(win):
    """The Drawing sheets window on a fresh design."""
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    prj.set_roof(b.id, RoofSpec(kind="gable"))
    win.project = prj
    w = win._moresheets_window()
    w.reload_if_changed()
    assert len(prj.sheets) == 1
    yield w
    w.hide()


def test_the_menu_is_beside_drawing_sheets(win):
    file = next(a.menu() for a in win.main_menu.actions() if a.menu() and "File" in a.menu().title())
    names = [a.text() for a in file.actions()]
    assert names.index("Drawing sheets tools") == names.index("Drawing sheets…") + 1


def test_the_add_menu_offers_the_rest(sheets):
    sheets._fill_add_menu()
    names = [a.text() for a in sheets.add_view_menu.actions()]
    assert {"3D view", "Picture…", "Note…", "Table"} <= set(names) and names.count("3D view") == 1


def test_commands_put_things_on_the_sheet_one_undo_step_each(win, sheets):
    prj = win.project
    for text, kind in (("sheet3d both", "view3d"), ("sheettable doors", "table"), ("sheetnote Mind the step", "note")):
        n = len(prj._undo)
        assert win.run_command(text)
        assert prj.sheets[0]["views"][-1]["kind"] == kind and len(prj._undo) == n + 1
    v = prj.sheets[0]["views"]
    assert v[1]["options"]["draw"] == "both" and v[1]["options"]["camera"]["position"]
    assert v[2]["options"]["what"] == "openings" and v[3]["options"]["text"] == "Mind the step"
    n = len(prj._undo)
    for bad in ("sheet3d sideways", "sheettable cats", "sheetset B7"):
        win.run_command(bad)
    assert len(prj._undo) == n
    prj.undo()
    assert [x["kind"] for x in prj.sheets[0]["views"]] == ["plan", "view3d", "table"]


def test_sheetset_makes_the_set_in_one_undo_step(win, sheets):
    win.run_command("sheetset a2")
    assert len(win.project.sheets) == 10 and {s["paper"] for s in win.project.sheets[1:]} == {"A2"}
    win.project.undo()
    assert len(win.project.sheets) == 1


def test_a_click_on_the_preview_places_a_view(win, sheets):
    sheets.resize(1200, 800)
    sheets.refresh_preview()
    assert not sheets.preview.pixmap().isNull()

    def middle():
        return QtCore.QRectF(sheets.preview.contentsRect()).center()

    mid = middle()
    assert sheets.paper_point(mid) == pytest.approx((210, 148.5), abs=0.5)
    assert sheets.paper_point(QtCore.QPointF(-5, 0)) is None

    def click(at):
        e = QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, at, sheets.preview.mapToGlobal(at), QtCore.Qt.LeftButton,
                              QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(sheets.preview, e)

    click(mid)
    assert win.project.sheets[0]["views"][0]["x"] is None  # nothing was waiting
    sheets.place_btn.click()
    click(mid)
    b = layout.compose(win.project, model.sheet_from_dict(win.project.sheets[0])).boxes[0]
    assert ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) == pytest.approx((210, 148.5), abs=0.6)
    assert not sheets.place_btn.isChecked()
    sheets.add_note("Here")
    assert sheets.place_btn.isChecked()
    click(middle())
    sheets.arrow_btn.click()
    click(middle() + QtCore.QPointF(50, 50))
    v = win.project.sheets[0]["views"][-1]
    assert (v["x"], v["y"]) == pytest.approx((210, 148.5), abs=0.5) and v["options"]["to"][0] > 220


def test_typed_scales_and_paper_sizes(win, sheets, monkeypatch):
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("1:30", True))
    sheets._scale_picked(None)
    assert sheets.prj.sheets[0]["views"][0]["true_scale"] == 30 and sheets.scale.currentText() == "1:30"
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("big", True))
    sheets._scale_picked(None)
    assert "not a scale" in sheets.warnings.text() and sheets.scale.currentText() == "1:30"
    assert sheets.set_paper_size(600, 300) and not sheets.set_paper_size(10, 10)
    sheets._show_sheet()
    assert sheets.paper.currentText() == "Own size…"
    sheets._paper_picked("A3")
    assert "paper_mm" not in sheets.prj.sheets[0]


def test_every_kind_has_working_options(win, sheets, tmp_path):
    from postterra_sketchmapper.ui import sheet_dialogs as sd

    (tmp_path / "a.png").write_bytes(png())
    win.project.scenes = [{"id": "q", "name": "Front", "camera": camera((5, -50, 2))}]
    sheets.add_picture(str(tmp_path / "a.png"))
    for kind in ("site", "section", "elevation"):
        sheets.add_view(kind)
    sheets.add_3d_view()
    sheets.add_note("x")
    sheets.add_special("table", {"what": "areas"})
    sh = sheets._cur_sheet()
    assert len(sh.views) == 8
    for i, v in enumerate(sh.views):
        sheets.view_list.setCurrentRow(i)
        before = model.view_from_dict(model.view_to_dict(v))
        d = sd.ViewOptions(win, v, sheets)
        assert d.form.rowCount() >= 2
        d.apply(v)
        a, b = (layout.compose(win.project, Sheet(views=[x])).boxes[0] for x in (before, v))
        assert a == pytest.approx(b), v.kind  # OK without a change changes nothing on the paper
        if v.kind == "view3d":
            d.camera.setCurrentIndex(d.camera.findData("s:q"))
            d.placed.setChecked(True)
            d.x_box.setValue(100)
            d.apply(v)
            assert v.options["scene"] == "q" and "camera" not in v.options and v.x == 100
            assert sd.ViewOptions(win, v, sheets).camera.currentText() == "Saved view: Front"
        d.deleteLater()
    bad = tmp_path / "b.png"
    bad.write_bytes(b"nope")
    assert sheets.add_picture(str(bad)) is None and "could not be read" in sheets.warnings.text()


def test_title_block_and_units_are_for_all_sheets(win, sheets):
    sheets.add_sheet()
    n = len(win.project._undo)
    assert sheets.set_title_block({"company": "Acme"}, keep=True) and len(win.project._undo) == n + 1
    assert sheets.set_units(settings.DimStyle("mm", 0))
    sheets.add_sheet()
    assert all(s["block"] == {"company": "Acme"} and s["dims"]["unit"] == "mm" for s in win.project.sheets)
    win.project = design_gable()  # a new project starts with the user's own
    sheets.reload_if_changed()
    assert win.project.sheets[0]["block"] == {"company": "Acme"} and "dims" not in win.project.sheets[0]
    block.set_user_defaults({})


def test_dialogs_give_back_what_they_show(win, sheets):
    from postterra_sketchmapper.ui import sheet_dialogs as sd

    values = {"company": "A", "address": "B\nC", "client": "D", "checked_by": "E", "logo": pictures.encode(png()),
              "product": False}
    assert sd.TitleBlockDialog(values).values() == values and sd.TitleBlockDialog({}).values() == {}
    for u in settings.UNITS:
        for n in range(settings.MAX_DECIMALS[u] + 1):
            s = settings.DimStyle(u, n, u == "mm")
            assert sd.UnitsDialog(s).style_chosen() == s
    d = sd.UnitsDialog(settings.DimStyle())
    d.unit.setCurrentIndex(d.unit.findData("ft_in"))
    assert d.example.text() == "10'-8\"" and d.style_chosen() == settings.DimStyle("ft_in", 4)
    assert sd.ReadySetDialog(win.project, True).parts() == sets.USUAL
    x = sd.DxfDialog(False, "mm")
    assert (x.dims.isChecked(), x.model.currentData()) == (False, "mm")


def test_exports_from_the_window(win, sheets, tmp_path, monkeypatch):
    target = {"path": tmp_path / "a.svg"}
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target["path"]), ""))
    assert sheets.save_svg() and (tmp_path / "a.svg").stat().st_size > 2000
    target["path"] = tmp_path / "a.dxf"
    sheets.set_dxf_options(True, "m")
    assert sheets.export_dxf()
    doc = ezdxf.readfile(tmp_path / "a.dxf")
    assert doc.modelspace().query("DIMENSION") and doc.layout("Sheet 1").query("DIMENSION")
    sheets.set_dxf_options(True, None)


def test_printing_from_the_window(win, sheets, tmp_path, monkeypatch):
    from PySide6 import QtPrintSupport

    monkeypatch.setattr(QtPrintSupport.QPrinterInfo, "availablePrinterNames", staticmethod(lambda: []))
    assert sheets.print_sheets() is None and "No printer" in sheets.warnings.text()  # and no print window opened
    p = _pdf_printer(tmp_path / "a.pdf")
    sds = layout.compose_all(win.project, sheets._sheets)
    printing.set_paper(p, sds[0])
    assert sheets._print_on(p, sds) == 1 and "at true scale" in sheets.warnings.text()


def test_set_ups_from_the_window(win, sheets):
    assert sheets.use_setup() is None and "no saved set-up" in sheets.warnings.text()
    assert sheets.save_setup("Mine") and sheets.use_setup("Mine")
    assert len(win.project.sheets) == 2
    assert sheets.use_setup("Mine", replace=True) and len(win.project.sheets) == 1
    sets.delete_setup("Mine")
