"""Cut and fill, and Ground with break lines, in the window (ui/earthwork_tools.py)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box as rect

from postterra_sketchmapper import gui
from postterra_sketchmapper.loaders import PointCloud
from postterra_sketchmapper.survey.model import SurveyPoints
from postterra_sketchmapper.ui import scan_dialogs as sd
from postterra_sketchmapper.ui.earthwork_tools import DEPTH_LEGEND, VIEW


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.synchronous = True
    w.plotter.ren_win.SetSize(1000, 700)
    w.said = []
    log = w.cmd_bar.log
    w.cmd_bar.log = lambda t, *a, **k: (w.said.append(t), log(t, *a, **k))[1]
    yield w
    w._may_close = lambda *a: True
    w.close()


def slope(win, name="Slope", f=lambda x: x / 10):
    V = np.array([[x, y, f(x)] for x in (0.0, 20) for y in (0.0, 10)])
    return win._add_terrain(V, np.array([[0, 2, 3], [0, 3, 1]]), name)


def survey(win, xyz, codes=None):
    xyz = np.asarray(xyz, float)
    s = SurveyPoints(1, "Points", [str(i) for i in range(len(xyz))], xyz, codes or [""] * len(xyz))
    win.project.survey_points = [s.to_dict()]
    win._after_model_change()


def test_to_a_level_everywhere_and_inside_an_outline(win, tmp_path):
    slope(win)
    win._set_selection(set(), set())
    n_undo = len(win.project._undo) if hasattr(win.project, "_undo") else None
    assert win.run_command("cutfill 1")
    text = win._scantool_report.text.toPlainText()
    assert "take away): 50.00 m³" in text and "bring): 50.00 m³" in text and "balance at level 1.000 m" in text
    assert VIEW in win.plotter.actors and DEPTH_LEGEND in win.plotter.scalar_bars.keys()
    assert n_undo is None or len(win.project._undo) == n_undo  # nothing in the design changed
    b = win.project.add_building(rect(10, 0, 15, 4).difference(rect(11, 1, 12, 2)), 3.0, base_z=0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    win.run_command("cutfill 1")  # 5 x 4 x 0.25, without the hole: 1 x 0.15
    text = win._scantool_report.text.toPlainText()
    assert "take away): 4.85 m³" in text and f"inside {b.name}" in text and "19.00 m²" in text
    # saved, and cleared in one go
    got = {}
    win._scantool_write = lambda path, fn: (fn(path), got.setdefault("path", path))
    from postterra_sketchmapper import earthwork

    r = earthwork.work_out(win._scantool_surface(("terrain", win.terrains()[0].id)), 1.0, b.polygon)
    win.scantool_save_cutfill_csv(r, str(tmp_path / "c.csv"))
    assert (tmp_path / "c.csv").read_text(encoding="utf-8-sig").splitlines()[-1].startswith("Total,,19.000,4.850")
    win._scantool_colours_off()
    assert VIEW not in win.plotter.actors and not len(win.plotter.scalar_bars.keys())
    assert win._scantool_report is None


def test_between_two_grounds_through_the_dialog(win, monkeypatch):
    slope(win)
    slope(win, "Wanted", lambda x: x / 10 + 0.5)
    win._set_selection(set(), set())

    def choose(dlg):
        assert isinstance(dlg, sd.CutFillDialog) and dlg.now.count() == 2
        dlg.other.setChecked(True)
        assert dlg.want.isEnabled() and not dlg.level.isEnabled()
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(QtWidgets.QDialog, "exec", choose)
    win.scantool_cutfill_dialog()
    text = win._scantool_report.text.toPlainText()
    assert "bring): 100.00 m³" in text and "Wanted: Wanted" in text
    with pytest.raises(ValueError, match="same one"):
        k = ("terrain", win.terrains()[0].id)
        win.scantool_cutfill(k, k)
    win.run_command("cutfill off")
    assert VIEW not in win.plotter.actors


def test_scan_ground_and_survey_points_are_grounds_too(win):
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(0, 60, (200_000, 2)), np.full(200_000, 2.0)])
    win._data_loaded(PointCloud(P), "c.las", "auto", "auto")
    lot = win.project.add_building(rect(20, 20, 30, 26), 3.0)
    survey(win, [[10, 10, 5], [50, 10, 5], [50, 50, 5], [10, 50, 5]])
    win._set_selection({lot.id}, set())
    keys = [k for k, _n in win.scantool_surfaces()]
    assert keys == [("survey", 0), ("scan", 0)]
    win.scantool_cutfill(("scan", 0), ("survey", 0))  # from 2 up to 5 on 10 x 6 m
    text = win._scantool_report.text.toPlainText()
    assert "bring): 180.00 m³" in text and "lowest points" in text
    win.scantool_cutfill(("scan", 0), None, 1.5)
    assert "take away): 30.00 m³" in win._scantool_report.text.toPlainText()
    # the scan turned: the colours would lie wrong, so they go
    win.turn_scan(20)
    assert VIEW not in win.plotter.actors
    win._scantool_close_report()


def test_empty_design_and_bad_typing_say_what_to_do(win):
    win.run_command("cutfill")
    assert "no ground yet" in win.said[-1]
    win.run_command("cutfill 3")
    assert "no ground yet" in win.said[-1]
    win.run_command("breaklines")
    assert "Import survey points first" in win.said[-1]
    win.run_command("breaklines K1")
    assert "Import survey points first" in win.said[-1]
    slope(win)
    before = len(win.said)
    win.run_command("cutfill hello")
    assert len(win.said) > before and VIEW not in win.plotter.actors
    b = win.project.add_building(rect(100, 100, 110, 110), 3.0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    win.run_command("cutfill 1")
    assert "does not reach" in win.said[-1]


def test_a_new_design_drops_the_colours(win):
    from postterra_sketchmapper.project import Project

    slope(win)
    win.run_command("cutfill 1")
    win._project_opened(Project())
    win.render_all()
    assert VIEW not in win.plotter.actors and DEPTH_LEGEND not in win.plotter.scalar_bars.keys()


def test_break_lines_from_codes_make_a_terrain_to_edit(win, monkeypatch):
    side = [[x, y, 0.0] for x in np.arange(0, 41, 2.0) for y in (-1.5, 1.5)]
    survey(win, [*side, [0, 0, 2], [40, 0, 2]], ["g"] * len(side) + ["BANK1", "BANK1"])
    win.run_command("breaklines bank1")
    m = win.terrains()[0]
    V, F = win._model_mesh(m)
    ridge = np.abs(V[:, 1]) < 1e-9
    assert ridge.sum() > 3 and np.allclose(V[ridge, 2], 2)
    assert win.drape_selection is not None and m.source.startswith("sandbox:") and m.layer == "Ground"
    win.project.undo()
    assert not win.project.models
    win._after_model_change()
    win.run_command("breaklines NONE")
    assert "No two survey points have the code NONE" in win.said[-1] and "BANK1" in win.said[-1]

    def choose(dlg):
        row = [dlg.codes.item(i) for i in range(dlg.codes.count())]
        from PySide6.QtCore import Qt

        assert [r.text().split()[0] for r in row] == ["BANK1", "g"]
        row[0].setCheckState(Qt.Checked)
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(QtWidgets.QDialog, "exec", choose)
    win.scantool_breaklines_dialog()
    assert len(win.terrains()) == 1
    # none chosen: says so
    monkeypatch.setattr(QtWidgets.QDialog, "exec", lambda d: QtWidgets.QDialog.Accepted)
    win._set_selection(set(), set())
    win.scantool_breaklines_dialog()
    assert "no break line" in win.said[-1] and len(win.terrains()) == 1


def test_a_selected_outline_is_a_break_line_at_its_height(win):
    survey(win, [[x, y, 0.0] for x in np.arange(0, 41, 5.0) for y in np.arange(0, 41, 5.0)])
    b = win.project.add_building(rect(11, 12, 29, 27), 3.0, base_z=1.5)
    win._after_model_change()
    win._set_selection({b.id}, set())
    win.scantool_breaklines()
    V, _F = win._model_mesh(win.terrains()[0])
    on = (np.abs(V[:, 0] - 11) < 1e-6) & (V[:, 1] >= 12) & (V[:, 1] <= 27)
    assert on.sum() >= 2 and np.allclose(V[on, 2], 1.5)
