"""The DXF import window: pick the drawing's layers, the height for outlines that have none and the drawing's unit,
and see how many buildings that makes before importing."""
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

ezdxf = pytest.importorskip("ezdxf")

from postterra_sketchmapper import dxf_import  # noqa: E402
from postterra_sketchmapper.ui.dxf_dialog import DxfImportDialog  # noqa: E402


def _rect(msp, x, y, w, h, layer):
    msp.add_lwpolyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], close=True, dxfattribs={"layer": layer})


def _drawing(tmp_path, units=6):
    doc = ezdxf.new("R2010")
    doc.units = units
    doc.layers.add("BLDG", color=5)
    doc.layers.add("OLD", color=3).off()
    msp = doc.modelspace()
    _rect(msp, 0, 0, 10, 8, "BLDG")
    _rect(msp, 20, 0, 10, 8, "BLDG")
    _rect(msp, 40, 0, 10, 8, "OLD")
    msp.add_line((0, -5), (50, -5), dxfattribs={"layer": "ROADS"})
    path = tmp_path / "plan.dxf"
    doc.saveas(path)
    return dxf_import.read_dxf(path)


def _rows(dlg):
    return {dlg.layer_list.item(i).data(Qt.UserRole): dlg.layer_list.item(i)
            for i in range(dlg.layer_list.count())}


def test_every_layer_is_listed_and_those_with_outlines_that_are_on_are_ticked(qapp, tmp_path):
    dlg = DxfImportDialog(_drawing(tmp_path))
    rows = _rows(dlg)
    assert set(rows) == {"BLDG", "OLD", "ROADS"}
    assert dlg.chosen_layers() == ["BLDG"]
    assert "2 outlines" in rows["BLDG"].text() and "off in the drawing" in rows["OLD"].text()


def test_the_summary_counts_the_buildings_and_the_button_says_so(qapp, tmp_path):
    dlg = DxfImportDialog(_drawing(tmp_path))
    dlg.refresh()
    assert "2 buildings" in dlg.summary.text() and "50 × 8 m" not in dlg.summary.text()
    assert dlg.ok_button.text() == "Import 2 buildings" and dlg.ok_button.isEnabled()
    _rows(dlg)["OLD"].setCheckState(Qt.Checked)
    dlg.refresh()
    assert dlg.ok_button.text() == "Import 3 buildings" and "50 × 8 m" in dlg.summary.text()
    dlg.select_none()
    dlg.refresh()
    assert not dlg.ok_button.isEnabled() and "Tick" in dlg.summary.text()


def test_auto_units_say_what_the_file_says(qapp, tmp_path):
    dlg = DxfImportDialog(_drawing(tmp_path, units=4))
    assert "millimetres" in dlg.units.itemText(0).lower()
    assert dlg.choices()["unit_scale"] == pytest.approx(0.001)
    dlg.units.setCurrentIndex(dlg.units.findData(1.0))
    assert dlg.choices()["unit_scale"] == 1.0


def test_a_drawing_without_units_is_taken_as_metres_and_says_so(qapp, tmp_path):
    dlg = DxfImportDialog(_drawing(tmp_path, units=0))
    assert "doesn't say" in dlg.units.itemText(0) and "metres" in dlg.units.itemText(0)
    assert dlg.choices()["unit_scale"] == 1.0


def test_the_choices_are_what_the_window_shows(qapp, tmp_path):
    dlg = DxfImportDialog(_drawing(tmp_path), height=9.0)
    assert dlg.height_box.value() == 9.0
    dlg.height_box.setValue(12.5)
    dlg.min_area.setValue(0.5)
    dlg.select_all()
    c = dlg.choices()
    assert c["height"] == 12.5 and c["min_area"] == 0.5 and c["layers"] == ["BLDG", "OLD", "ROADS"]
