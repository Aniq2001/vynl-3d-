"""Survey on drawing sheets: points and contours on site plans, the Long profile view, the profile sheet."""
import ezdxf
import numpy as np
import pytest
from shapely.geometry import box

import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)
from postterra_sketchmapper.project import Layer, Project
from postterra_sketchmapper.sandbox import grid_terrain
from postterra_sketchmapper.sheets import dxfout, kinds, paint, store
from postterra_sketchmapper.sheets.drawing import Line, Text
from postterra_sketchmapper.sheets.model import ViewSpec
from postterra_sketchmapper.survey import model as sm
from postterra_sketchmapper.survey import sheet_views
from sheets_fixtures import add_model


@pytest.fixture(autouse=True)
def _registered():
    sheet_views.register()
    yield
    sheet_views.unregister()  # nothing left behind for other test files


def _design():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    V, F = grid_terrain(-20, -20, 40, 30, 0.0, 2.0)
    V[:, 2] = 10.0 + 0.1 * V[:, 0] + 0.05 * V[:, 1]
    t = add_model(prj, "Ground", V, F, source="sandbox:scratch")
    prj.layers.append(Layer(sm.SURVEY_LAYER))
    prj.survey_points = [sm.SurveyPoints(1, "Pts", ["P1", "P12"], np.array([[2.0, 3.0, 10.25], [20.0, 5.0, 23.456]]),
                                         ["", ""]).to_dict()]
    prj.contours = [sm.Contours(2, "Contours", t.id, 1.0, 5, [
        (10.0, np.array([[-5.0, 15.0, 10.0], [5.0, -5.0, 10.0]])),
        (11.0, np.array([[0.0, 20.0, 11.0], [10.0, 0.0, 11.0]]))]).to_dict()]
    prj.profiles = [sm.Profile(3, "A", np.array([[-10.0, 0.0], [10.0, 0.0], [30.0, 10.0]]), t.id, 2).to_dict()]
    return prj, t


def test_site_plan_has_points_and_contours():
    prj, _t = _design()
    d = kinds.build_view(prj, ViewSpec("site", 200)).drawing
    texts = d.texts()
    assert "P1 10.25" in texts and "P12 23.46" in texts
    assert "10.00" in texts  # the index contour's height
    assert "11.00" not in texts  # an ordinary contour has no label
    assert any(len(p) == 2 and np.hypot(*(p[1] - p[0])) == pytest.approx(1.2) for p in d.lines("detail"))


def test_hidden_survey_layer_is_left_out():
    prj, _t = _design()
    next(x for x in prj.layers if x.name == sm.SURVEY_LAYER).visible = False
    texts = kinds.build_view(prj, ViewSpec("site", 200)).drawing.texts()
    assert "P1 10.25" not in texts and "10.00" not in texts


def test_plan_view_has_no_survey():
    prj, _t = _design()
    d = kinds.build_view(prj, ViewSpec("plan", 100)).drawing
    assert not any(t.startswith("P1 ") for t in d.texts())
    assert not any(p.rgb == sheet_views.CONTOUR_RGB for p in d.prims if isinstance(p, (Line, Text)))


def test_profile_view_builds():
    prj, _t = _design()
    res = kinds.build_view(prj, ViewSpec("profile", 200, options={"profile": 3, "exaggeration": 5, "step": 1.0}))
    assert res.title == "LONG PROFILE A" and res.label == "Long profile" and not res.note
    d = res.drawing
    ground = d.lines("outline")
    assert ground
    g = max(ground, key=len)
    # horizontal 1:200 -> 5 mm per metre; the path is 20 + 22.36 m long
    assert g[-1, 0] - g[0, 0] == pytest.approx((20 + np.hypot(20, 10)) * 5, rel=1e-6)
    # vertical 1:40 -> 25 mm per metre; along the first leg height rises 0.1 m per metre
    i = np.flatnonzero(np.isclose(g[:, 0] - g[0, 0], 50.0))[0]
    assert g[i, 1] - g[0, 1] == pytest.approx(1.0 * 25, rel=1e-6)
    texts = d.texts()
    assert any(t.startswith("0+000") for t in texts)
    assert any("1:40" in t for t in texts)
    assert sum(t.startswith("P") and t[1:].isdigit() for t in texts) == 3  # the path's points marked


def test_deleted_profile_gives_an_empty_view():
    prj, _t = _design()
    prj.profiles = []
    res = kinds.build_view(prj, ViewSpec("profile", 100, options={"profile": 3}))
    assert not res.drawing.prims and res.note


def test_add_profile_sheet_is_one_undo_step_and_exports(qapp, tmp_path):
    prj, _t = _design()
    before = len(prj.sheets)
    d = sheet_views.add_profile_sheet(prj, 3)
    assert len(prj.sheets) == before + 1 and prj.sheets[-1] == d
    assert [v["kind"] for v in d["views"]] == ["profile"] and d["views"][0]["options"]["profile"] == 3
    prj.undo()
    assert len(prj.sheets) == before
    prj.redo()
    sheet = store.sheets_of(prj)[-1]
    pdf = paint.export_pdf(prj, [sheet], tmp_path / "p.pdf")
    assert pdf.stat().st_size > 1000
    doc = ezdxf.readfile(str(dxfout.export_dxf(prj, [sheet], tmp_path / "p.dxf")))
    lay = doc.layout(sheet.name)
    texts = [e.dxf.text for e in lay if e.dxftype() == "TEXT"]
    assert any("LONG PROFILE A" in t for t in texts)
    assert "PT-OUTLINE" in {e.dxf.layer for e in lay}


def test_unregister():
    prj, _t = _design()
    sheet_views.unregister()
    assert "profile" not in kinds.VIEW_KINDS
    texts = kinds.build_view(prj, ViewSpec("site", 200)).drawing.texts()
    assert "P1 10.25" not in texts
    sheet_views.unregister()  # twice is harmless
    sheet_views.register()
    sheet_views.register()  # once only
    assert sum(fn is sheet_views.draw_on_site for _t, _n, fn in kinds._CONTRIBUTORS) == 1
    assert "profile" in kinds.VIEW_KINDS
    assert "P1 10.25" in kinds.build_view(prj, ViewSpec("site", 200)).drawing.texts()


def test_whole_design_site_plan_draws_all_survey():
    prj, _t = _design()
    prj.survey_points.append(sm.SurveyPoints(9, "Far", ["F1"], np.array([[300.0, 300.0, 5.0]]), [""]).to_dict())
    assert "F1 5.00" in kinds.build_view(prj, ViewSpec("site", 200)).drawing.texts()


def test_whole_design_without_ground_draws_all_points():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.survey_points = [sm.SurveyPoints(1, "Pts", ["A", "B"], np.array([[2.0, 2.0, 1.0], [80.0, 60.0, 2.0]]),
                                         ["", ""]).to_dict()]
    texts = kinds.build_view(prj, ViewSpec("site", 200)).drawing.texts()
    assert "A 1.00" in texts and "B 2.00" in texts


def test_selection_clips_far_survey():
    prj, _t = _design()
    bid = prj.buildings[0].id
    prj.contours.append(sm.Contours(8, "Far", _t.id, 1.0, 5, [
        (15.0, np.array([[-500.0, 3.0, 15.0], [500.0, 3.0, 15.0]]))]).to_dict())
    d = kinds.build_view(prj, ViewSpec("site", 200, items={"buildings": [bid]})).drawing
    assert "P12 23.46" not in d.texts()
    long = [p for p in d.lines("outline") if np.ptp(p[:, 1]) < 1e-9 and np.ptp(p[:, 0]) > 30]
    assert long and all(np.ptp(p[:, 0]) <= (10 + 2 * 5) * 5 + 1e-6 for p in long)  # cut to the box + 5 m


def test_site_plan_with_a_selection_keeps_to_it():
    prj, _t = _design()
    bid = prj.buildings[0].id
    texts = kinds.build_view(prj, ViewSpec("site", 200, items={"buildings": [bid]})).drawing.texts()
    assert "P1 10.25" in texts and "P12 23.46" not in texts  # 10 x 6 m building + 5 m margin


def test_survey_alone_is_not_clipped():
    prj = Project()
    prj.survey_points = [sm.SurveyPoints(1, "Pts", ["A"], np.array([[300.0, 300.0, 5.0]]), [""]).to_dict()]
    assert "A 5.00" in kinds.build_view(prj, ViewSpec("site", 200)).drawing.texts()


def test_window_registers_only_with_survey_on(monkeypatch):
    from postterra_sketchmapper import features
    from postterra_sketchmapper.ui import survey_tools

    sheet_views.unregister()
    monkeypatch.setattr(features, "enabled", lambda name: False)
    survey_tools.SurveyTools._init_survey_tools(type("W", (), {})())
    assert "profile" not in kinds.VIEW_KINDS


def test_a_new_long_profile_view_picks_the_profile_and_draws():
    prj, _t = _design()
    opts = kinds.new_options(prj, "profile", None)
    assert opts == {"profile": 3, "exaggeration": 2, "step": 1.0}
    res = kinds.build_view(prj, ViewSpec("profile", 200, options=opts))
    assert res.drawing.lines("outline") and not res.note
    length, height = kinds.view_extent(prj, ViewSpec("profile", 100, options=opts))
    assert length == pytest.approx(20 + np.hypot(20, 10))
    assert height > 2.0  # the height range times the exaggeration


def test_long_profile_hooks_without_a_profile():
    prj, _t = _design()
    prj.profiles = []
    assert kinds.new_options(prj, "profile", None) == {}
    assert kinds.view_extent(prj, ViewSpec("profile", 100)) is None


def test_site_plan_extent_covers_the_survey():
    prj, _t = _design()
    boxes = kinds.contributor_boxes(prj, ViewSpec("site", 100))
    assert (-5.0, -5.0, 20.0, 20.0) in boxes
    assert not kinds.contributor_boxes(prj, ViewSpec("site", 100, items={"buildings": [1]}))
