"""Survey in the window (ui/survey_tools.py): menus behind the "survey" switch, importing a point file, ground from
the points, contours, drawing and undo. Off-screen; no dialogs (the methods take their answers as arguments)."""
import numpy as np
import pytest

CSV = """ID,E,N,Z,Code
1,500000.0,4000000.0,10.0,TREE
2,500010.0,4000000.0,11.0,
3,500010.0,4000010.0,12.5,WALL
4,500000.0,4000010.0,11.5,
5,500005.0,4000005.0,14.0,TOP
3,500010.0,4000010.0,12.0,WALL
x,abc,def,1,
"""


def _window(monkeypatch, tmp_path, on=True):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import features

    monkeypatch.setitem(features.DEFAULTS, "survey", on)
    if on:
        monkeypatch.setenv("POSTTERRA_FEATURES", "survey")
    else:
        monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    return w


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    w = _window(monkeypatch, tmp_path)
    yield w
    w._may_close = lambda: True
    w.close()


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "site.csv"
    p.write_text(CSV, encoding="utf-8")
    return p


def _menus(win) -> dict:
    return {a.menu().title().replace("&", ""): a.menu() for a in win.main_menu.actions() if a.menu() is not None}


def _texts(menu) -> list:
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def test_menus_absent_when_switched_off(qapp, tmp_path, monkeypatch):
    w = _window(monkeypatch, tmp_path, on=False)
    try:
        menus = _menus(w)
        assert "Survey" not in _texts(menus["Tools"])
        assert not any("survey" in t.lower() for t in _texts(menus["File"]))
        assert getattr(w, "survey_menu", None) is None
    finally:
        w._may_close = lambda: True
        w.close()


def test_menus_present_when_switched_on(win):
    menus = _menus(win)
    assert "Survey" in _texts(menus["Tools"])
    assert _texts(win.survey_menu) == ["Survey points…", "Make ground from points", "Ground from heights (DEM)…",
                                       "Contours…", "Profile path", "Profiles…", "Show point codes"]
    file_texts = _texts(menus["File"])
    assert "Import survey points…" in file_texts
    assert "Import ground heights (DEM)…" in file_texts
    assert hasattr(win, "start_profile_path") and hasattr(win, "open_profiles")


def test_import_makes_a_survey_points_item_on_the_survey_layer(win, csv_path):
    prj = win.project
    report = win.import_survey_points(csv_path)
    assert len(prj.survey_points) == 1
    item = prj.survey_points[0]
    assert item["layer"] == "Survey"
    assert any(lay.name == "Survey" for lay in prj.layers)
    assert item["ids"] == ["1", "2", "3", "4", "5"]
    assert item["codes"][0] == "TREE"
    # an empty design takes the points' place: the offset is their rounded middle
    assert np.allclose(prj.offset[:2], [500005.0, 4000005.0])
    xyz = np.asarray(item["xyz"])
    assert np.allclose(xyz[0], [-5.0, -5.0, 10.0])
    assert np.allclose(xyz[2], [5.0, 5.0, 12.0])  # the last of the duplicate kept
    assert "3" in report and "1 row" in report  # duplicates and skipped rows are reported
    assert any(n.startswith("survey_pts_") for n in win._survey_names)
    win.undo()
    assert prj.survey_points == []
    assert not any(n.startswith("survey_pts_") for n in win._survey_names)


def test_survey_points_are_offered_to_snapping(win, csv_path):
    win.import_survey_points(csv_path)
    segs, _centres = win._snap_geometry()
    ends = np.asarray(segs)[:, :2]
    assert np.any(np.all(np.isclose(ends, [5.0, 5.0]), axis=1))
    corners, _mid = win._ext_snap_points(np.array([5.0, 5.0, 12.0]), 1.0)
    assert np.any(np.all(np.isclose(corners, [5.0, 5.0, 12.0]), axis=1))


def test_hidden_survey_layer_is_not_drawn(win, csv_path):
    win.import_survey_points(csv_path)
    win.project.set_layer_visible("Survey", False)
    win.render_model()
    assert not any(n.startswith("survey_pts_") for n in win._survey_names)


def test_show_point_codes_is_one_undo_step(win, csv_path):
    win.import_survey_points(csv_path)
    win.set_show_point_codes(True)
    assert win.project.survey_points[0]["show_codes"] is True
    win.undo()
    assert win.project.survey_points[0]["show_codes"] is False


def test_make_ground_from_points_makes_a_terrain(win, csv_path):
    from postterra_sketchmapper.ui.sandbox_tools import is_terrain

    win.import_survey_points(csv_path)
    n = len(win.project.models)
    m = win.make_ground_from_points(max_edge=None)
    assert m is not None and is_terrain(m)
    assert len(win.project.models) == n + 1
    assert m.name.startswith("Ground from points")
    V = np.vstack([np.asarray(v) for _n, v, *_r in m.world_parts()])
    assert np.isclose(V[:, 2].max(), 14.0) and np.isclose(V[:, 2].min(), 10.0)
    win.undo()
    assert len(win.project.models) == n
    assert len(win.project.survey_points) == 1


def test_contours_item_saved_replaced_and_undone(win, csv_path, tmp_path):
    from postterra_sketchmapper.project import Project

    win.import_survey_points(csv_path)
    m = win.make_ground_from_points()
    c = win.make_contours(m.id, interval=1.0, index_every=2)
    assert c is not None
    prj = win.project
    assert len(prj.contours) == 1 and prj.contours[0]["terrain_id"] == m.id
    assert prj.contours[0]["lines"]
    assert any(n.startswith("survey_ct_") for n in win._survey_names)
    win.make_contours(m.id, interval=0.5, index_every=5)  # replaces the earlier one for that terrain
    assert len(prj.contours) == 1 and prj.contours[0]["interval"] == 0.5
    prj.save(tmp_path / "a.ptsm")
    back = Project.open(tmp_path / "a.ptsm")
    assert len(back.contours) == 1 and back.contours[0]["interval"] == 0.5
    win.undo()
    assert len(prj.contours) == 1 and prj.contours[0]["interval"] == 1.0
    win.undo()
    assert prj.contours == []


def test_contours_terrain_choice(win, csv_path):
    win.import_survey_points(csv_path)
    assert win._contour_terrain(ask=False) is None  # no terrain yet
    m = win.make_ground_from_points()
    win._set_selection(set(), set())
    assert win._contour_terrain(ask=False).id == m.id  # the only one


def test_height_map_as_ground(win, tmp_path):
    from postterra_sketchmapper.ui.sandbox_tools import is_terrain

    p = tmp_path / "dem.asc"
    rows = "\n".join(" ".join(str(100 + r + c) for c in range(6)) for r in range(5))
    p.write_text(f"ncols 6\nnrows 5\nxllcorner 300000\nyllcorner 6000000\ncellsize 2\nNODATA_value -9999\n{rows}\n")
    m = win.height_map_ground(p, drape=False)
    assert m is not None and is_terrain(m)
    lo, hi = m.bounds()
    assert hi[0] - lo[0] == pytest.approx(10.0) and hi[1] - lo[1] == pytest.approx(8.0)
    assert max(abs(lo[0]), abs(hi[0])) < 1000  # moved near the origin, the offset kept
    win.undo()
    assert not any(is_terrain(x) for x in win.project.models)


def test_import_window_shows_the_guess(win, csv_path):
    from postterra_sketchmapper.ui.survey_tools import make_import_dialog

    d = make_import_dialog(csv_path, win)
    g = d.guess()
    assert g.sep == "," and g.header and g.order == "EN"
    assert sorted(g.roles.values()) == sorted(["id", "e", "n", "z", "code"])
    assert d.table.rowCount() == 1 + 8 and d.epsg() is None
    d.order.setCurrentIndex(1)  # Northing first: the plan columns swap
    roles = d.guess().roles
    assert roles[1] == "n" and roles[2] == "e"
    d.deleteLater()


def test_height_map_drapes_the_map_photo(win, tmp_path):
    p = tmp_path / "dem.asc"
    rows = "\n".join(" ".join(str(100 + r + c) for c in range(6)) for r in range(5))
    p.write_text(f"ncols 6\nnrows 5\nxllcorner 0\nyllcorner 0\ncellsize 2\n{rows}\n")
    img = np.zeros((8, 8, 3), np.uint8)
    win.project.add_photo_ground(tmp_path / "photo.png", corners=[[-5, 20], [20, 20], [20, -5], [-5, -5]], image=img)
    m = win.height_map_ground(p, drape=True)
    part = m.parts[0]
    assert part.image is img and part.uv is not None and len(part.uv) == len(part.vertices)
    assert np.all((part.uv >= 0) & (part.uv <= 1))


def _screen(win, p):
    from postterra_sketchmapper.ui.sketchup_extras import project_to_display

    win.plotter.ren_win.SetSize(800, 600)  # off-screen the view has no size of its own
    win.plotter.reset_camera()
    xy, front = project_to_display(win.plotter.renderer, np.asarray([p], float))
    assert front[0]
    return float(xy[0, 0]), float(xy[0, 1])


def _second_file(tmp_path):
    p = tmp_path / "more.csv"
    p.write_text("ID,E,N,Z\n10,500030,4000000,20\n11,500040,4000000,21\n12,500040,4000010,22\n13,500030,4000010,23\n")
    return p


def test_click_on_a_survey_point_picks_its_list_and_make_ground_uses_it(win, csv_path, tmp_path):
    win.import_survey_points(csv_path)
    win.import_survey_points(_second_file(tmp_path))
    a, b = (it["id"] for it in win.project.survey_points)
    x, y = _screen(win, win.project.survey_points[1]["xyz"][0])
    assert win.select_survey_at(x, y, add=False)
    assert set(win.survey_selection) == {b} and len(win.survey_selection[b]) == 4
    assert "survey_selected" in win._survey_names
    m = win.make_ground_from_points()
    V = np.vstack([np.asarray(v) for _n, v, *_r in m.world_parts()])
    assert V[:, 2].min() == pytest.approx(20.0)  # only the picked list
    x, y = _screen(win, win.project.survey_points[0]["xyz"][0])
    assert win.select_survey_at(x, y, add=True)  # Shift adds
    assert set(win.survey_selection) == {a, b}
    win.select_survey_at(-500, -500, add=False)  # a plain click elsewhere lets them go
    assert win.survey_selection == {}


def test_box_selection_picks_single_survey_points(win, csv_path):
    win.import_survey_points(csv_path)
    iid = win.project.survey_points[0]["id"]
    x, y = _screen(win, win.project.survey_points[0]["xyz"][4])  # the middle point
    win.items_in_box(win.plotter.renderer, (x - 3, y - 3, x + 3, y + 3), False)
    assert win.survey_selection == {iid: {4}}


def test_draping_hides_the_flat_photo_in_the_same_undo_step(win, tmp_path):
    from postterra_sketchmapper.ui.survey_tools import DRAPED_LAYER

    p = tmp_path / "dem.asc"
    rows = "\n".join(" ".join(str(100 + r + c) for c in range(6)) for r in range(5))
    p.write_text(f"ncols 6\nnrows 5\nxllcorner 0\nyllcorner 0\ncellsize 2\n{rows}\n")
    photo = win.project.add_photo_ground(tmp_path / "photo.png", corners=[[-5, 20], [20, 20], [20, -5], [-5, -5]],
                                         image=np.zeros((8, 8, 3), np.uint8))
    layer_before = photo.layer
    n = len(win.project.models)
    win.height_map_ground(p, drape=True)
    prj = win.project
    ph = prj.model(photo.id)
    assert ph.layer == DRAPED_LAYER and ph.id in prj.hidden_items()[1]
    win.undo()
    assert len(prj.models) == n and prj.model(photo.id).layer == layer_before
    assert photo.id not in prj.hidden_items()[1]


def test_picked_points_go_when_another_design_is_opened_or_started(win, csv_path, tmp_path):
    from postterra_sketchmapper.project import Project

    win.import_survey_points(csv_path)
    win.project.save(tmp_path / "b.ptsm")
    x, y = _screen(win, win.project.survey_points[0]["xyz"][0])
    assert win.select_survey_at(x, y, add=False) and win.survey_selection
    win._project_opened(Project.open(tmp_path / "b.ptsm"))  # another design, its item 1 too
    assert win._survey_selection_now() == {}
    assert "survey_selected" not in win._survey_names
    x, y = _screen(win, win.project.survey_points[0]["xyz"][0])
    assert win.select_survey_at(x, y, add=False) and win.survey_selection
    win.new_scene()
    assert win._survey_selection_now() == {}


def test_design_placed_by_latitude_reads_map_numbers_in_its_utm_zone(win, csv_path):
    prj = win.project
    prj.set_location(lat=36.1430, lon=15.0, elevation=50.0)  # UTM 33N: about E 500 000, N 4 000 000
    report = win.import_survey_points(csv_path)  # EPSG left blank
    xyz = np.asarray(prj.survey_points[0]["xyz"])
    assert np.abs(xyz[:, :2]).max() < 1000.0  # near the design, not 4 000 km away
    assert "EPSG:32633" in report and "Warning" not in report
    frame = prj.geo_frame()
    assert xyz[0, 2] == pytest.approx(10.0 - frame._z_shift)  # heights shifted as the Location says


def test_points_far_from_the_design_get_a_warning(win, tmp_path):
    prj = win.project
    prj.set_location(epsg=32633)
    prj.offset = np.array([500000.0, 4000000.0, 0.0])
    p = tmp_path / "far.csv"
    p.write_text("ID,E,N,Z\n1,500000,4300000,10\n2,500010,4300000,11\n3,500010,4300010,12\n")
    report = win.import_survey_points(p)
    assert "Warning" in report and "300 km" in report


def test_height_map_keeps_detail_at_the_design_middle(win, tmp_path):
    from postterra_sketchmapper.survey.ground import Dem

    win.project.add_photo_ground(tmp_path / "photo.png", corners=[[30, 34], [34, 34], [34, 30], [30, 30]],
                                 image=np.zeros((4, 4, 3), np.uint8))
    dem = Dem(np.zeros((50, 50), np.float32), (0.0, 1.0, 0.0, 1.0), None)
    c = win._dem_centre(dem, "dem.asc")
    assert c is not None and abs(c[0] - 32) < 1e-6 and abs(c[1] - 32) < 1e-6


def test_point_file_filter_names_pnts_not_asc():
    from postterra_sketchmapper.ui.survey_tools import POINT_FILTER

    assert "*.pnts" in POINT_FILTER and "*.asc" not in POINT_FILTER


@pytest.fixture(autouse=True)
def _no_leftover_sheet_kinds():
    """A window built with the survey switch on registers the Long profile view; later test files must not see it."""
    yield
    from postterra_sketchmapper.survey import sheet_views

    sheet_views.unregister()
