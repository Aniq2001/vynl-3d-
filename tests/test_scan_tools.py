"""Tools › Scan in the window (ui/scan_tools.py): snapping to the points, box and slice, several scans, the check."""
import numpy as np
import pytest
import pyvista as pv
from PySide6 import QtWidgets
from shapely.geometry import box as rect

from postterra_sketchmapper import gui, scans
from postterra_sketchmapper.loaders import PointCloud
from postterra_sketchmapper.project import Project

E0, N0 = 412_345.0, 171_234.0


@pytest.fixture
def win(qapp):
    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w.plotter.ren_win.SetSize(1000, 700)
    yield w
    w._may_close = lambda *a: True
    w.close()


def house(rng, n=4000, w=10.0, d=8.0, h=5.0, gap=0.0):
    """Points on the four walls (x 0..w, y 0..d) and on the ground round them."""
    u, v = rng.uniform(0, 1, n), rng.uniform(0.02, 0.98, n)
    walls = [np.column_stack([u * w, np.full(n, -gap), v * h]), np.column_stack([u * w, np.full(n, d + gap), v * h]),
             np.column_stack([np.full(n, -gap), u * d, v * h]), np.column_stack([np.full(n, w + gap), u * d, v * h])]
    g = np.column_stack([rng.uniform(-15, w + 15, 4 * n), rng.uniform(-15, d + 15, 4 * n), rng.normal(0, 0.005, 4 * n)])
    g = g[~((g[:, 0] > 0) & (g[:, 0] < w) & (g[:, 1] > 0) & (g[:, 1] < d))]
    return np.vstack([*walls, g])


def load(win, tmp_path, P, name="a.xyz"):
    f = tmp_path / name
    np.savetxt(f, P, fmt="%.4f")
    win.open_scan(str(f))
    return f


def screen(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return tuple(_world_to_display(win.plotter, np.asarray(p, float), win.plotter.renderer))[:2]


def look(win, pos, at):
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetParallelProjection(False)
    cam.SetPosition(*pos)
    cam.SetFocalPoint(*at)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()


def drawn(win):
    win.points_actor.GetMapper().Update()
    return pv.wrap(win.points_actor.GetMapper().GetInput())


def shown_points(win):
    return np.asarray(drawn(win).points)


# ------------------------------------------------------------------------------------------------- snapping
def test_measuring_goes_from_scan_point_to_scan_point(win, tmp_path):
    P = np.vstack([house(np.random.default_rng(1)), [[2.0, -0.5, 3.3333], [7.0, -0.5, 1.1111]]])
    load(win, tmp_path, P)
    look(win, (5, -25, 4), (5, 0, 2.5))
    win.set_mode("tape")
    P = win.project.data.points
    for want in (P[-2], P[-1]):
        x, y = screen(win, want)
        hit = win.pinpoint_pick_3d(x + 1, y - 1)
        assert hit.kind == "scan" and hit.label == "Scan Point"
        assert any(np.array_equal(hit.point, q) for q in P)
    x, y = screen(win, P[-2])
    np.testing.assert_allclose(win._tape_point(x, y), P[-2], atol=0.06)
    win.click_at(x, y)
    win.click_at(*screen(win, P[-1]))
    m = win.project.measurements[-1]
    assert np.linalg.norm(np.array(m["a"]) - m["b"]) == pytest.approx(np.linalg.norm(P[-2] - P[-1]), abs=0.1)
    assert all(any(np.allclose(m[k], q, atol=1e-9) for q in P) for k in ("a", "b"))  # real scan points, not near them
    assert win._scantool_pickers and win.run_command("scansnap off")
    assert win._tape_point(x, y)[2] == pytest.approx(0, abs=0.1)  # the ground behind, as before
    win.run_command("scansnap")
    assert win.scan_snap_act.isChecked()


def test_drawing_on_the_ground_stands_under_the_scan_point(win, tmp_path):
    P = np.array([[0, 0, 2], [6, 0, 2], [6, 5, 2], [0, 5, 2], [-20, -20, 0], [20, 20, 0], [20, -20, 0], [-20, 20, 0.0]])
    load(win, tmp_path, P)
    look(win, (3, -20, 18), (3, 2.5, 0))
    win.set_mode("poly")
    P = win.project.data.points
    for i in (0, 1, 2, 3):
        win._cad_mouse_move(*screen(win, P[i]))
        assert win._pp_hover(*screen(win, P[i])).kind == "scan"
        win.click_at(*screen(win, P[i]))
    win.click_at(*screen(win, P[0]))
    b = win.project.buildings[0]
    assert b.polygon.area == pytest.approx(30, abs=1e-6)
    np.testing.assert_allclose(sorted(b.polygon.exterior.coords[:-1]), sorted(map(tuple, P[:4, :2])), atol=1e-6)


def test_snap_lets_the_models_corners_go_first_and_does_not_see_through_walls(win, tmp_path):
    load(win, tmp_path, np.vstack([house(np.random.default_rng(2)), [[5, 20, 2]]]))
    b = win.project.add_building(rect(0, -1, 10, 8), 5.0, base_z=0.0)
    win._after_model_change()
    look(win, (5, -25, 4), (5, 0, 2.5))
    win.set_mode("tape")
    corner = [0, -1, b.roof_z]
    assert win.pinpoint_pick_3d(*screen(win, corner)).kind == "endpoint"
    x, y = screen(win, [5, -1, 2.0])  # the middle of the front wall, 1 m before the scan's
    hit = win._pick(x, y, win.model_actors)
    assert hit is not None and win.scantool_point_at(x, y, hit[2]) is None
    assert win.scantool_point_at(x, y) is not None  # it is there, behind the wall


def test_no_snap_without_points_or_in_moving_tools(win, tmp_path):
    win.set_mode("tape")
    assert win.pinpoint_pick_3d(300, 300) is None or win.pinpoint_pick_3d(300, 300).kind != "scan"
    load(win, tmp_path, house(np.random.default_rng(1)))
    look(win, (5, -25, 4), (5, 0, 2.5))
    win.set_mode("tape")
    at = screen(win, [5, 0, 2.5])
    assert win.pinpoint_pick_3d(*at).kind == "scan"
    win.show_points.setChecked(False)
    assert getattr(win.pinpoint_pick_3d(*at), "kind", None) != "scan"
    win.show_points.setChecked(True)
    win.set_mode("select")
    assert not win._scantool_active()


def test_the_picker_is_made_on_a_helper_and_shared(win, tmp_path):
    from PySide6 import QtCore

    load(win, tmp_path, house(np.random.default_rng(1)))
    look(win, (5, -25, 4), (5, 0, 2.5))
    win.synchronous = False
    win.set_mode("tape")
    at = screen(win, [5, 0, 2.5])
    assert win.scantool_point_at(*at) is None  # not ready: nothing waits
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(1500, loop.quit)
    loop.exec()
    assert win.scantool_point_at(*at) is not None and not win._scantool_jobs
    win.synchronous = True


# ------------------------------------------------------------------------------------------------- box and slice
def test_box_and_slices_change_only_what_shows(win, tmp_path):
    load(win, tmp_path, house(np.random.default_rng(1)) + [E0, N0, 0])
    prj = win.project
    all_points = prj.data.points
    before = all_points.copy()
    m = all_points[:16_000].min(axis=0)  # the house's corner in the design
    assert win.run_command("scanslice 1.2,0.1")
    z = shown_points(win)[:, 2]
    assert 0 < len(z) < 2000 and np.abs(z - prj.base_ground_z() - 1.2).max() <= 0.0501
    win._after_model_change()
    win.color_mode.setCurrentIndex(1)  # drawing again keeps the slice
    assert np.abs(shown_points(win)[:, 2] - prj.base_ground_z() - 1.2).max() <= 0.0501
    b = prj.add_building(rect(m[0], m[1], m[0] + 10, m[1] + 8), 5.0)
    win._after_model_change(select=[b.id])
    win._set_selection({b.id}, set())
    assert win.run_command("scanbox sel 0.5")
    q = shown_points(win)
    assert q[:, 0].min() >= m[0] - 0.51 and q[:, 0].max() <= m[0] + 10.51 and len(q) > 16_000 - 10
    assert win.run_command("scanbox 12 x 4 x 3")
    q = shown_points(win)
    assert len(q) and (np.ptp(q, axis=0) <= [12.001, 4.001, 3.001]).all()
    assert win.run_command("scanbox 2 x 2 x 1")  # the empty middle of the house: nothing to draw, no fault
    assert win.points_actor is None
    # a point outside the box is not offered
    look(win, (m[0] + 5, m[1] - 25, 4), (m[0] + 5, m[1], 2.5))
    win.set_mode("tape")
    assert getattr(win.pinpoint_pick_3d(*screen(win, [m[0] + 1, m[1], 4])), "kind", "") != "scan"
    assert win.run_command("scanall")
    assert len(shown_points(win)) == len(all_points) and prj.data.points is all_points
    np.testing.assert_array_equal(all_points, before)


def test_upright_slice_through_two_points_and_bad_typing(win, tmp_path):
    load(win, tmp_path, house(np.random.default_rng(1)))
    said = []
    win.cmd_bar.log, old = said.append, win.cmd_bar.log
    assert win.run_command("scanslice points,0.2") and win.command_running
    win._cmd_submit("3,0")
    win._cmd_submit("3,8")
    assert not win.command_running
    q = shown_points(win)
    assert len(q) and np.abs(q[:, 0] - 3).max() <= 0.1001
    win.run_command("scanslice points")
    win.cancel_command()
    assert win._scantool_region is not None and not win.command_running
    for bad in ("scanbox 3,4", "scanbox hello", "scanslice 1,0", "scanbox 1,-2,3", "scanslice 1,2,3", "checkscan x",
                "scanbox sel"):
        win._set_selection(set(), set())
        before = win._scantool_region
        win.run_command(bad)
        assert win._scantool_region is before, bad
    win.run_command("scanbox off")
    assert win._scantool_region is None
    win.cmd_bar.log = old
    assert any("Select a building" in s for s in said)


def test_a_new_design_has_no_box_and_an_empty_one_says_what_to_do(win, tmp_path):
    said = []
    win.cmd_bar.log = said.append
    for c in ("scanbox 1,1,1", "scanslice 1", "checkscan 0.05", "scanslice points"):
        win.run_command(c)
        assert "Open a scan first" in said[-1] and not win.command_running
    load(win, tmp_path, house(np.random.default_rng(1)))
    win.run_command("scanslice 1.2")
    load(win, tmp_path, house(np.random.default_rng(1)), "b.xyz")
    assert win._scantool_region is None and len(shown_points(win)) == len(win.project.data.points)


def test_dialogs_give_their_choices(win, tmp_path, monkeypatch):
    from postterra_sketchmapper.ui import scan_dialogs as sd

    load(win, tmp_path, house(np.random.default_rng(1)))
    monkeypatch.setattr(QtWidgets.QDialog, "exec", lambda self: QtWidgets.QDialog.Accepted)
    win.scantool_slice_dialog()
    assert win._scantool_region.text.startswith("a level slice")
    win.scantool_box_dialog()
    assert win._scantool_region.text.startswith("a box 10")
    d = sd.ScanSliceDialog()
    d.upright.setChecked(True)
    assert not d.height_m.isEnabled()
    win.scantool_check_dialog()  # nothing drawn yet: says so
    assert win._scantool_check is None


# ------------------------------------------------------------------------------------------------- several scans
def test_two_scans_show_hide_colour_main_remove(win, tmp_path):
    rng = np.random.default_rng(1)
    A, B = house(rng) + [E0, N0, 0], house(rng) + [E0 + 40, N0, 0]
    load(win, tmp_path, A)
    np.savetxt(tmp_path / "b.xyz", B, fmt="%.4f")
    win.run_command(f'scanadd "{tmp_path / "b.xyz"}"')
    prj = win.project
    nA, nB = len(prj.data.points), len(prj.scan_clouds[1].points)
    assert len(shown_points(win)) == nA + nB and np.ptp(shown_points(win)[:, 0]) == pytest.approx(80, abs=0.5)
    dlg = win.scantool_scans_dialog()
    assert dlg.table.rowCount() == 2 and dlg.boxes[0]["main"].isChecked() and not dlg.boxes[0]["last"].isEnabled()
    dlg.boxes[1]["show"].setChecked(False)
    assert len(shown_points(win)) == nA
    dlg.boxes[1]["show"].setChecked(True)
    win.scantool_colour(1, (255, 0, 0))
    rgb = np.asarray(drawn(win)["rgb"])
    assert (rgb == [255, 0, 0]).all(axis=1).sum() == nB
    win.scantool_show_scan(0, False)
    assert len(shown_points(win)) == nB
    win.scantool_show_scan(0, True)
    # both are snapped to, and both turn together
    look(win, (45, -25, 4), (45, 0, 2.5))
    win.set_mode("tape")
    P = prj.scan_clouds[1].points
    hit = win.pinpoint_pick_3d(*screen(win, P[10]))
    assert hit.kind == "scan" and any(np.array_equal(hit.point, q) for q in P)
    gap = np.linalg.norm(P[0] - prj.data.points[0])
    win.turn_scan(30)
    assert np.linalg.norm(prj.scan_clouds[1].points[0] - prj.data.points[0]) == pytest.approx(gap, abs=1e-6)
    prj.undo()
    win.render_points()
    np.testing.assert_allclose(prj.scan_clouds[1].points, P, atol=1e-6)
    win.run_command("scanslice 1.2")
    win.scantool_make_main(1)
    assert prj.source.endswith("b.xyz") and len(shown_points(win)) < nA and win._scantool_region is not None
    win.run_command("scanall")
    win._scantool_dialog.refresh()
    win.scantool_remove(prj.more_scans[0]["id"])
    assert len(shown_points(win)) == nB and not prj.more_scans
    dlg.accept()
    assert win._scantool_dialog is None


def test_open_with_a_missing_file_says_so_and_takes_the_new_place(win, tmp_path):
    rng = np.random.default_rng(1)
    load(win, tmp_path, house(rng))
    np.savetxt(tmp_path / "b.xyz", house(rng) + [40, 0, 0], fmt="%.4f")
    win.scantool_add(tmp_path / "b.xyz")
    win.project.save(tmp_path / "d.ptsm")
    (tmp_path / "b.xyz").rename(tmp_path / "c.xyz")
    said = []
    win.cmd_bar.log = said.append
    win.open_project(str(tmp_path / "d.ptsm"))
    assert any("1 scan could not be found" in s and "b.xyz" in s for s in said)
    dlg = win.scantool_scans_dialog()
    assert "file not found" in dlg.table.item(1, 2).text() and dlg.boxes[1]["last"].text() == "Find file…"
    n = len(shown_points(win))
    win.scantool_find(1, str(tmp_path / "c.xyz"))
    assert len(shown_points(win)) > 1.9 * n
    assert not scans.missing(win.project)
    # the main scan's own file gone
    win.project.save(tmp_path / "d.ptsm")
    (tmp_path / "a.xyz").rename(tmp_path / "z.xyz")
    win.open_project(str(tmp_path / "d.ptsm"))
    assert any("a.xyz" in s for s in said) and win.points_actor is not None  # the other one shows
    win.run_command("scanslice 1.2")
    assert win._scantool_region is not None
    win.scantool_find(0, str(tmp_path / "z.xyz"))
    assert win.project.is_point_cloud and win.project.source.endswith("z.xyz")


def test_adding_a_bad_or_missing_file_changes_nothing(win, tmp_path):
    load(win, tmp_path, house(np.random.default_rng(1)))
    (tmp_path / "bad.xyz").write_text("no points\n")
    said = []
    win.cmd_bar.log = said.append
    win.run_command(f"scanadd {tmp_path / 'bad.xyz'}")
    assert "can't be read" in said[-1]
    win.run_command("scanadd nowhere.xyz")
    assert "no file" in said[-1] and not win.project.more_scans
    win.run_command(f"scanadd {tmp_path / 'a.xyz'}")
    assert "already" in said[-1]


def test_first_scan_added_to_drawn_buildings(win, tmp_path):
    win.project.add_building(rect(0, 0, 10, 8), 5.0)
    win._after_model_change()
    np.savetxt(tmp_path / "a.xyz", house(np.random.default_rng(1)), fmt="%.4f")
    win.scantool_add(tmp_path / "a.xyz")
    assert win.project.is_point_cloud and len(win.project.buildings) == 1 and win.points_actor is not None
    assert win.extract_btn.isEnabled()


# ------------------------------------------------------------------------------------------------- the check
def test_check_colours_figures_files_and_back(win, tmp_path):
    P = house(np.random.default_rng(1), gap=0.02)
    load(win, tmp_path, P)
    b = win.project.add_building(rect(0, 0, 10, 8), 5.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    plain = len(shown_points(win))
    win.run_command("checkscan 0.04,0.3")
    c = win._scantool_check["check"]
    assert c.figures["mean"] == pytest.approx(0.02, abs=1e-4) and c.signed.all()
    assert "Distance (m)" in win.plotter.scalar_bars.keys()
    rgb = np.asarray(drawn(win)["rgb"])
    assert len(rgb) == plain  # every point once: compared ones in colours, the others grey
    grey = (rgb == [176, 180, 186]).all(axis=1).sum()
    assert grey == plain - len(c.distance) and (rgb[:len(c.distance), 0] > 120).mean() > 0.9  # half way to red
    text = win._scantool_report.text.toPlainText()
    assert "Mean (+ in front" in text and "+20.0 mm" in text and "Within 2 cm" in text
    win.scantool_save_report(text, str(tmp_path / "r.txt"))
    assert (tmp_path / "r.txt").read_text(encoding="utf-8").startswith("Model checked")
    win.scantool_save_check_csv(c, str(tmp_path / "r.csv"))
    assert len((tmp_path / "r.csv").read_text(encoding="utf-8-sig").splitlines()) == len(c.distance) + 1
    win.scantool_save_report(text, str(tmp_path / "no such folder" / "r.txt"))  # says so, no fault
    # a hidden or turned scan ends the check; the command off too
    win.run_command("checkscan off")
    assert win._scantool_check is None and not len(win.plotter.scalar_bars.keys()) and win._scantool_report is None
    assert len(shown_points(win)) == plain
    win.run_command("checkscan 0.04")
    win.turn_scan(5)
    assert win._scantool_check is None and "Distance (m)" not in win.plotter.scalar_bars.keys()
    win._scantool_close_report()


def test_check_all_things_with_a_shaped_roof_model_and_group(win, tmp_path):
    from postterra_sketchmapper.loaders import MeshPart

    load(win, tmp_path, house(np.random.default_rng(1)))
    prj = win.project
    prj.add_building(rect(0, 0, 10, 8).difference(rect(3, 3, 5, 5)), 5.0, base_z=0.0)
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]) + [-3, -3, 0]
    m = prj._add_geo_model("Wedge", [MeshPart(V, np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]))], "x")
    ground = prj._add_geo_model("Terrain", [MeshPart(V * [4, 4, 0], np.array([[0, 1, 2]]))], "sandbox:terrain")
    win._after_model_change()
    win._set_selection(set(), set())
    bids, mids, what = win._scantool_to_check()
    assert len(bids) == 1 and mids == [m.id] and "every" in what
    win.run_command("checkscan 0.05,0.2,0.1")
    assert win._scantool_check["check"].figures["95 % within"] < 0.01
    win._set_selection(set(), {ground.id})
    win.run_command("checkscan 0.05,0.2,0")
    assert win._scantool_check["check"].names == ["Terrain"]
    said = []
    win.cmd_bar.log = said.append
    far = prj.add_building(rect(500, 500, 510, 510), 5.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({far.id}, set())
    win.run_command("checkscan 0.05")
    assert "No scan points are within" in said[-1] and win._scantool_check is None


def test_classes_and_own_colours_draw_with_a_box(win):
    n = 5000
    pc = PointCloud(np.random.default_rng(0).uniform(0, 10, (n, 3)), classification=np.full(n, 6, np.uint8),
                    colors=np.tile(np.array([10, 20, 30], np.uint8), (n, 1)))
    win._data_loaded(pc, "c.las", "auto", "auto")
    win.run_command("scanbox 40,40,40")
    rgb = lambda: np.asarray(drawn(win)["rgb"])  # noqa: E731
    assert (rgb() == [10, 20, 30]).all()
    win.color_mode.setCurrentText("Classification")
    assert (rgb() == np.asarray(gui.CLASS_COLORS[6])[:3]).all()


def test_project_without_a_file_position_opens(tmp_path):
    prj = Project()
    prj.save(tmp_path / "e.ptsm")
    with open(tmp_path / "e.ptsm", "rb") as f:
        assert Project.open(f).more_scans == []


def test_check_of_a_pitched_roof_piece(win):
    from postterra_sketchmapper.roofs import RoofSpec

    prj = win.project
    b = prj.add_building(rect(0, 0, 10, 8), 5.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable", 30.0))
    b = prj.building(b.id)
    assert b.roof is not None
    V, F, *_ = b.roof.solid.triangles()
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    up = n[:, 2] > 0.5
    P = np.vstack([T[up].mean(axis=1) + 0.03 * n[up], [[-9, -9, 0], [19, 17, 0.0]]])
    assert up.sum() >= 2
    prj.data, prj.source = PointCloud(np.asarray(P, float)), "c.las"
    win._after_model_change()
    win._set_selection({b.id}, set())
    win.run_command("checkscan 0.05,0.5,0")
    c = win._scantool_check["check"]
    np.testing.assert_allclose(c.distance, 0.03, atol=1e-5)
    assert len(c.distance) == up.sum() and c.signed.all()
    win._scantool_close_report()


def test_check_and_cut_and_fill_on_a_helper_thread(win, tmp_path):
    from PySide6 import QtCore

    load(win, tmp_path, house(np.random.default_rng(1)))
    b = win.project.add_building(rect(0, 0, 10, 8), 5.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({b.id}, set())

    def wait(until):
        for _ in range(100):
            if until():
                return True
            loop = QtCore.QEventLoop()
            QtCore.QTimer.singleShot(50, loop.quit)
            loop.exec()
        return False
    win.synchronous = False
    win.run_command("checkscan 0.05")
    assert wait(lambda: win._scantool_check is not None)
    win.run_command("cutfill 1")
    assert wait(lambda: win._scantool_depths is not None)
    win._scantool_colours_off()
    assert win._scantool_check is None and win._scantool_depths is None and not win._tasks
    assert not len(win.plotter.scalar_bars.keys())
    win.synchronous = True
