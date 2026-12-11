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
    assert doc.layers.get("PT-HIDDEN").dxf.linetype.upper() == "DASHED"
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
