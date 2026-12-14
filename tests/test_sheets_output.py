"""PDF, PNG and DXF writers and the project glue (Task 10, phase 1: drawings built by hand stand in for sheets)."""
from dataclasses import dataclass, field

import ezdxf
import numpy as np
import pytest

from postterra_sketchmapper.sheets import dxfout, paint, store
from postterra_sketchmapper.sheets.drawing import LAYERS, RED, Drawing, Logo
from postterra_sketchmapper.sheets.model import Sheet

TITLE = "Rumah Panjang ±0.00 m² 圣彼得"


@dataclass
class FakeSheet:
    width: float
    height: float
    drawing: Drawing
    warnings: list = field(default_factory=list)


def _drawing(w, h, title="PLAN"):
    d = Drawing()
    d.line("sheet", [(10, 10), (w - 10, 10), (w - 10, h - 10), (10, h - 10)], closed=True)
    d.line("cut", [(40, 40), (120, 40), (120, 90)])
    d.line("outline", [(40, 100), (120, 100)])
    d.line("detail", [(40, 110), (120, 110)])
    d.line("hidden", [(40, 120), (120, 120)])
    d.line("dim", [(40, 130), (120, 130)], rgb=RED)
    d.text("dim", (80, 135), "3.20", 2.5, rgb=RED)
    d.fill("hatch", [[(150, 40), (190, 40), (190, 80), (150, 80)], [(160, 50), (180, 50), (180, 70)]],
           rgb=(64, 64, 64))
    d.text("text", (60, 160), title, 5.0, align="left", valign="bottom")
    d.text("text", (60, 180), "two\nlines", 3.5, angle=30.0)
    d.add(Logo((w - 60, 12, w - 12, 40)))
    return d


def _two_sheets():
    return [FakeSheet(420, 297, _drawing(420, 297)), FakeSheet(210, 297, _drawing(210, 297))]


def _dark(img):
    img = img.convertToFormat(img.Format.Format_RGB32)
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
    return int((a[:, : img.width() * 4].reshape(img.height(), img.width(), 4)[..., :3].max(2) < 100).sum())


def test_pdf_has_one_page_per_sheet_and_renders(qapp, tmp_path):
    from PySide6 import QtCore, QtPdf

    path = paint.write_pdf(_two_sheets(), tmp_path / "out.pdf")
    doc = QtPdf.QPdfDocument(None)
    doc.load(str(path))
    assert doc.status() == QtPdf.QPdfDocument.Status.Ready
    assert doc.pageCount() == 2
    s0, s1 = doc.pagePointSize(0), doc.pagePointSize(1)
    assert (s0.width(), s0.height()) == pytest.approx((1190.55, 841.89), abs=1.5)
    assert (s1.width(), s1.height()) == pytest.approx((595.28, 841.89), abs=1.5)
    img = doc.render(0, QtCore.QSize(600, 424))
    assert _dark(img) > 50


def test_pdf_is_vector(qapp, tmp_path):
    path = paint.write_pdf(_two_sheets(), tmp_path / "v.pdf")
    assert b"/Subtype /Image" not in path.read_bytes()


def test_png_preview_size(qapp):
    img = paint.render_drawing(_two_sheets()[0], dpi=100)
    assert (img.width(), img.height()) == (1654, 1169)
    assert _dark(img) > 50


def test_dxf_reads_back_with_its_layers(tmp_path):
    path = dxfout.write_dxf(_two_sheets(), ["Plan A", "Plan A"], tmp_path / "o.dxf")
    doc = ezdxf.readfile(str(path))
    for name in LAYERS.values():
        assert name in doc.layers
    lw = {"PT-CUT": 50, "PT-OUTLINE": 25, "PT-DETAIL": 13, "PT-HIDDEN": 13, "PT-DIM": 13, "PT-TEXT": 18,
          "PT-HATCH": 9, "PT-SHEET": 35}
    for name, w in lw.items():
        assert doc.layers.get(name).dxf.lineweight == w
    assert doc.layers.get("PT-HIDDEN").dxf.linetype == "PT-HIDDEN"
    names = [n for n in doc.layout_names_in_taborder() if n != "Model"]
    assert names == ["Plan A", "Plan A (2)"]
    lay = doc.layout("Plan A")
    assert (lay.dxf_layout.dxf.paper_width, lay.dxf_layout.dxf.paper_height) == pytest.approx((420, 297))
    assert doc.layout("Plan A (2)").dxf_layout.dxf.paper_width == pytest.approx(210)
    on = {}
    for e in lay:
        on.setdefault(e.dxf.layer, []).append(e)
    for layer in ("PT-CUT", "PT-OUTLINE", "PT-DIM", "PT-TEXT", "PT-HATCH", "PT-SHEET"):
        assert on.get(layer), layer
    hatch = on["PT-HATCH"][0]
    assert hatch.dxftype() == "HATCH" and hatch.rgb == (64, 64, 64)
    assert any(e.dxftype() == "LWPOLYLINE" for e in on["PT-CUT"])


def test_dxf_dimensions_are_on_their_own_layer(tmp_path):
    path = dxfout.write_dxf(_two_sheets()[:1], ["S"], tmp_path / "d.dxf")
    lay = ezdxf.readfile(str(path)).layout("S")
    dim = [e for e in lay if e.dxf.layer == "PT-DIM"]
    assert {e.dxftype() for e in dim} == {"LWPOLYLINE", "TEXT"}
    assert all(e.dxf.true_color == 0xC80000 for e in dim)  # red keeps its true colour
    assert not [e for e in lay if e.dxftype() == "TEXT" and e.dxf.text == "3.20" and e.dxf.layer != "PT-DIM"]


def test_non_ascii_text_is_written(qapp, tmp_path):
    d = _drawing(420, 297, title=TITLE)
    sds = [FakeSheet(420, 297, d)]
    assert paint.write_pdf(sds, tmp_path / "t.pdf").stat().st_size > 500
    path = dxfout.write_dxf(sds, ["Rumah"], tmp_path / "t.dxf")
    texts = [e.dxf.text for e in ezdxf.readfile(str(path)).layout("Rumah") if e.dxftype() == "TEXT"]
    assert TITLE in texts


def test_empty_drawing_still_writes(qapp, tmp_path):
    sds = [FakeSheet(297, 210, Drawing(), ["Nothing to draw."])]
    assert paint.write_pdf(sds, tmp_path / "e.pdf").exists()
    assert dxfout.write_dxf(sds, ["E"], tmp_path / "e.dxf").exists()
    assert paint.render_drawing(sds[0]).width() == 1169


def test_set_sheets_is_one_undo_step():
    from postterra_sketchmapper.project import Project

    prj = Project()
    assert store.sheets_of(prj) == []
    assert store.set_sheets(prj, [Sheet(name="A"), Sheet(name="B")]) is True
    assert [s.name for s in store.sheets_of(prj)] == ["A", "B"]
    assert store.set_sheets(prj, store.sheets_of(prj)) is False  # nothing changed: no undo step
    assert prj.undo()
    assert prj.sheets == []


def test_drawn_by_is_remembered_and_never_the_windows_user(monkeypatch):
    monkeypatch.setenv("USERNAME", "owner")
    assert store.last_drawn_by() == ""
    store.remember_drawn_by("A. Lee")
    assert store.last_drawn_by() == "A. Lee"


# ---- phase 2: real sheets composed from a design --------------------------------------------------------------------

import postterra_sketchmapper.sheets  # noqa: E402,F401  (registers the built-in views)
from postterra_sketchmapper.sheets.model import ViewSpec  # noqa: E402
from sheets_fixtures import add_model, box_mesh, design_two_buildings  # noqa: E402


def _real():
    prj = design_two_buildings()
    add_model(prj, "Garden wall", *box_mesh(0, -3, 0, 10, -2.8, 2))  # a model: poché on PT-HATCH (buildings: outline)
    s1 = Sheet(name="Plan and elevation", paper="A3", landscape=True, title="GROUND FLOOR PLAN", number="1",
               views=[ViewSpec("plan", 100), ViewSpec("elevation", 100, options={"side": "S"})])
    s2 = Sheet(name="Section", paper="A4", landscape=False, title="SECTION", number="2",
               views=[ViewSpec("section", 100, options={"origin": [5, 3, 0], "normal": [1, 0, 0]})])
    return prj, [s1, s2]


def test_real_pdf_pages_and_pixels(qapp, tmp_path):
    from PySide6 import QtCore, QtPdf

    prj, sheets = _real()
    path = paint.export_pdf(prj, sheets, tmp_path / "r.pdf", "Two buildings")
    assert b"/Subtype /Image" not in path.read_bytes()
    doc = QtPdf.QPdfDocument(None)
    doc.load(str(path))
    assert doc.status() == QtPdf.QPdfDocument.Status.Ready and doc.pageCount() == 2
    s0, s1 = doc.pagePointSize(0), doc.pagePointSize(1)
    assert (s0.width(), s0.height()) == pytest.approx((1190.55, 841.89), abs=1.5)
    assert (s1.width(), s1.height()) == pytest.approx((595.28, 841.89), abs=1.5)
    assert _dark(doc.render(0, QtCore.QSize(600, 424))) > 200


def test_real_png_preview_size(qapp, tmp_path):
    prj, sheets = _real()
    img = paint.render_png(prj, sheets[0], tmp_path / "p.png", 100, "Two buildings")
    assert (img.width(), img.height()) == (1654, 1169)
    assert (tmp_path / "p.png").exists() and _dark(img) > 200


def test_real_dxf_layers(tmp_path):
    prj, sheets = _real()
    path = dxfout.export_dxf(prj, sheets, tmp_path / "r.dxf", "Two buildings")
    doc = ezdxf.readfile(str(path))
    names = [n for n in doc.layout_names_in_taborder() if n != "Model"]
    assert names == ["Plan and elevation", "Section"]
    lay = doc.layout("Plan and elevation")
    assert (lay.dxf_layout.dxf.paper_width, lay.dxf_layout.dxf.paper_height) == pytest.approx((420, 297))
    layers = {e.dxf.layer for e in lay}
    for layer in ("PT-CUT", "PT-OUTLINE", "PT-DIM", "PT-TEXT", "PT-HATCH", "PT-SHEET"):
        assert layer in layers, layer


def test_real_dimensions_are_on_their_own_layer(tmp_path):
    from postterra_sketchmapper.sheets import layout
    from postterra_sketchmapper.sheets.drawing import Fill, Line, Text

    prj, sheets = _real()
    prims = [p for p in layout.compose(prj, sheets[0]).drawing.prims if getattr(p, "cls", None) == "dim"]
    want = {"LWPOLYLINE": sum(isinstance(p, Line) for p in prims), "HATCH": sum(isinstance(p, Fill) for p in prims),
            "TEXT": sum(len(p.text.split("\n")) for p in prims if isinstance(p, Text))}
    assert want["LWPOLYLINE"] and want["TEXT"]
    lay = ezdxf.readfile(str(dxfout.export_dxf(prj, sheets[:1], tmp_path / "d.dxf"))).layout("Plan and elevation")
    got = {"LWPOLYLINE": 0, "HATCH": 0, "TEXT": 0}
    for e in lay:
        if e.dxf.layer == "PT-DIM" and e.dxftype() in got:
            got[e.dxftype()] += 1
    assert got == want


def test_real_non_ascii_title(qapp, tmp_path):
    prj, sheets = _real()
    sheets[0].title = TITLE
    assert paint.export_pdf(prj, sheets[:1], tmp_path / "t.pdf").stat().st_size > 500
    doc = ezdxf.readfile(str(dxfout.export_dxf(prj, sheets[:1], tmp_path / "t.dxf")))
    texts = [e.dxf.text for e in doc.layout("Plan and elevation") if e.dxftype() == "TEXT"]
    assert any(TITLE in t for t in texts)


def test_sheet_with_an_empty_view_still_exports(qapp, tmp_path):
    from postterra_sketchmapper.project import Project

    prj = Project()
    sheet = Sheet(name="Empty", views=[ViewSpec("plan", 100), ViewSpec("profile", 100)])
    assert paint.export_pdf(prj, [sheet], tmp_path / "e.pdf").exists()
    assert dxfout.export_dxf(prj, [sheet], tmp_path / "e.dxf").exists()
    assert paint.render_png(prj, sheet).width() > 0


# ---- fix round 1: glyphs and logo -------------------------------------------------------------------------------------

def _ink(text, qapp, **kw):
    d = Drawing()
    d.text("text", (5, 5), text, 6.0, align="left", valign="bottom", **kw)
    return _dark(paint.render_drawing(FakeSheet(60, 20, d), dpi=200))


def test_text_draws_glyphs_not_boxes(qapp):
    h, i = _ink("HHHH", qapp), _ink("IIII", qapp)
    assert h > 0 and i > 0 and h != i and abs(h - i) / max(h, i) > 0.1
    assert _ink("圣彼得", qapp) > 0


def test_logo_fills_its_rectangle(qapp):
    d = Drawing()
    d.add(Logo((10, 10, 40, 40)))
    img = paint.render_drawing(FakeSheet(50, 50, d), dpi=100)
    blue = 0
    for x in range(img.width()):
        for y in range(img.height()):
            c = img.pixelColor(x, y)
            blue += (abs(c.red() - 0x17) < 12 and abs(c.green() - 0x47) < 12 and abs(c.blue() - 0xE6) < 12)
    side = 30 / 25.4 * 100
    assert blue > 0.6 * side * side


# ---- fix round 2: failures are reported, DXF text sits on the baseline -------------------------------------------------

def test_pdf_to_a_missing_folder_raises(qapp, tmp_path):
    with pytest.raises(OSError, match="Could not write"):
        paint.write_pdf(_two_sheets(), tmp_path / "no_such_folder" / "x.pdf")


def test_pdf_to_a_locked_file_raises(qapp, tmp_path):
    import sys
    if sys.platform != "win32":
        pytest.skip("share-mode locking is Windows only")
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                              wintypes.DWORD, wintypes.HANDLE]
    path = tmp_path / "locked.pdf"
    h = k.CreateFileW(str(path), 0x40000000, 0, None, 2, 0x80, None)  # write, no sharing
    assert h not in (None, wintypes.HANDLE(-1).value)
    try:
        with pytest.raises(OSError, match="Could not write"):
            paint.write_pdf(_two_sheets(), path)
    finally:
        k.CloseHandle(h)


def test_no_sheets_raises(qapp, tmp_path):
    with pytest.raises(ValueError, match="no sheets"):
        paint.write_pdf([], tmp_path / "n.pdf")


def test_png_to_a_missing_folder_raises(qapp, tmp_path):
    from postterra_sketchmapper.project import Project

    with pytest.raises(OSError):
        paint.render_png(Project(), Sheet(), tmp_path / "nope" / "x.png")


def test_dxf_text_sits_on_the_baseline(tmp_path):
    d = Drawing()
    d.text("text", (50, 50), "base", 5.0, align="left", valign="bottom")
    d.text("text", (50, 80), "mid", 5.0, align="center", valign="middle")
    path = dxfout.write_dxf([FakeSheet(100, 100, d)], ["T"], tmp_path / "b.dxf")
    for e in ezdxf.readfile(str(path)).layout("T"):
        if e.dxftype() == "TEXT":
            assert e.dxf.valign == 0 and e.dxf.halign in (0, 1)


# ---- final review fixes -------------------------------------------------------------------------------------------

def test_hidden_lines_dash_in_dxf_as_in_the_pdf(tmp_path):
    from postterra_sketchmapper.sheets.drawing import DASH

    doc = ezdxf.readfile(str(dxfout.write_dxf(_two_sheets()[:1], ["S"], tmp_path / "h.dxf")))
    assert doc.header["$LTSCALE"] == pytest.approx(1.0)
    assert doc.header.get("$PSLTSCALE", 1) == 1  # paper space: dashes in paper mm
    assert doc.linetypes.get("PT-HIDDEN").simplified_line_pattern() == pytest.approx(DASH)  # 1.6 on, 1.0 off


def test_exports_hand_back_every_sheets_warnings(qapp, tmp_path):
    prj, sheets = _real()
    sheets[1].views = [ViewSpec("elevation", 20, options={"side": "S"})]
    want = "Section: SOUTH ELEVATION does not fit on A4 at 1:20: try 1:50 or a bigger paper."
    for export, name in ((paint.export_pdf, "w.pdf"), (dxfout.export_dxf, "w.dxf")):
        got = []
        assert export(prj, sheets, tmp_path / name, "Two buildings", warnings=got).exists()
        assert want in got and all(g.startswith(("Plan and elevation: ", "Section: ")) for g in got), export
    got = []
    paint.render_png(prj, sheets[1], None, 50, warnings=got)
    assert got == [want]


def test_sections_are_lettered_across_the_sheets(tmp_path):
    prj, sheets = _real()
    sheets[0].views.append(ViewSpec("section", 100, options={"side": "E"}))
    doc = ezdxf.readfile(str(dxfout.export_dxf(prj, sheets, tmp_path / "s.dxf")))
    texts = {name: {e.dxf.text for e in doc.layout(name) if e.dxftype() == "TEXT"} for name in ("Plan and elevation",
                                                                                                "Section")}
    assert "SECTION A-A" in texts["Plan and elevation"] and "SECTION B-B" in texts["Section"]
