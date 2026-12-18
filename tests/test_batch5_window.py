"""The short menu and tool bar, and the section box, cutting, north, templates and tags in the window."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from test_click_drags import move, no_snap, win  # noqa: F401
from test_erase_edges import aim, px

from postterra_sketchmapper import batch5 as b5
from postterra_sketchmapper import panel_data
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import simple_menu, simple_tools, store
from postterra_sketchmapper.ui.menupanel import read_menu


@pytest.fixture
def house(win, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "app_data_dir", lambda: tmp_path)
    prj = win.project
    b = prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), 6.0)
    win._after_model_change(select=[])
    aim(win, (18, -24, 16), (5, 4, 3))
    no_snap(win)
    return b


def test_short_menu_has_every_named_command_and_loses_none(win):
    win._tool_chosen("sectionbox")  # Edit › Repeat says "Repeat Section Box" now
    sections = read_menu(win.main_menu)
    missing = []
    short = simple_menu.arrange(sections, missing)
    assert missing == []
    shown = {id(it.action) for s in short for it in s.items}
    assert shown == {id(it.action) for s in sections for it in s.items}
    assert [s.title for s in short][:5] == ["File", "Edit", "Camera", "Draw", "Tools"]
    everyday = [s for s in short if not s.title.startswith("More")]
    assert max(len(s.items) for s in everyday) <= 36


def test_short_tool_bar_and_back(win):
    def bar():
        acts = {id(a): k for k, a in win._tbc_rail_actions.items()}
        return [acts.get(id(b.defaultAction())) for g in win.rail._groups for b in g]

    short = [k for k in simple_tools.RAIL if k]
    assert bar() == short
    win.set_short_menu(False)
    assert bar() != short and "cut" in bar() and win.top_bar.arrange_menu is None
    win.set_short_menu(True)
    assert bar() == short and win.top_bar.arrange_menu is not None


def test_section_box_by_clicks_typed_and_undone(win, house):
    prj = win.project
    win._tool_chosen("sectionbox")
    box = win.section_box()
    assert box["lo"][0] < 0 and box["hi"][0] > 10 and "sbox_grips" in win.plotter.actors
    at = px(win, b5.face_centre(box, 1))
    assert win._sb_grip_at(*at) == 1
    steps = len(prj._undo)
    assert win.click_at(*at) and win._sb_move is not None
    to = px(win, b5.face_centre(box, 1) + np.array([-4.0, 0, 0]))
    move(win, to)
    assert win.click_at(*to)
    assert win._sb_move is None and len(prj._undo) == steps + 1
    assert win.section_box()["hi"][0] == pytest.approx(box["hi"][0] - 4, abs=0.15)
    cut = win.model_actors[0].GetMapper().GetClippingPlanes()
    assert cut.GetNumberOfItems() == 1 and "section_cut_fill_-2" in win.plotter.actors
    assert win._su_draw_typed("3")  # exactly 3 m, the same way
    assert win.section_box()["hi"][0] == pytest.approx(box["hi"][0] - 3)
    assert win._ext_finish() and win.click_mode == "select"
    assert "sbox_grips" not in win.plotter.actors and "sbox_frame" in win.plotter.actors
    win._sb_switch(False)
    planes = win.model_actors[0].GetMapper().GetClippingPlanes()
    assert (planes is None or planes.GetNumberOfItems() == 0) and "sbox_frame" not in win.plotter.actors
    assert win.remove_section_box() and win.section_box() is None
    win.undo()
    assert win.section_box() is not None


def test_esc_puts_the_face_back_and_a_drag_moves_it(win, house):
    win._tool_chosen("sectionbox")
    box = panel_data.get(win.project, "section_box")
    at = px(win, b5.face_centre(box, 5))
    win.click_at(*at)
    move(win, (at[0], at[1] - 60))
    assert win.section_box() != box
    win.escape_pressed()
    assert win.section_box() == box and win.click_mode == "sectionbox"
    assert win._size_box_press(*at)
    to = px(win, b5.face_centre(box, 5) - np.array([0, 0, 2.0]))
    move(win, to)
    assert win._photo_place_release(*to)
    assert win.section_box()["hi"][2] == pytest.approx(box["hi"][2] - 2, abs=0.2)


def test_section_box_is_saved(win, house, tmp_path):
    win._tool_chosen("sectionbox")
    win.project.save(tmp_path / "a.ptsm")
    assert Project.open(tmp_path / "a.ptsm").panel_data["section_box"] == win.section_box()


def test_split_with_plane_puts_a_cut_plane_through_the_selection(win, house, qapp):
    """IngeTrazo's Split with Plane (ui/inge_solid.py): a cut plane to place with Move, then Enter splits."""
    prj = win.project
    win._set_selection({house.id}, set())
    win._tool_chosen("splitplane")
    qapp.processEvents()
    assert win.click_mode == "movebld" and [m.source for m in prj.models] == ["cutplane"]
    assert win._ext_finish() and not prj.models and len(prj.buildings) + len(prj.models) >= 2
    win.undo()
    assert len(prj.buildings) == 1 and [m.source for m in prj.models] == ["cutplane"]


def test_split_at_the_section_plane(win, house):
    win._set_selection({house.id}, set())
    assert not win.split_at_section()
    win.project.add_section_plane([5, 4, 0], [0, 1, 0])
    assert win.split_at_section() and len(win.project.buildings) == 2


def test_3d_text_changes_where_it_stands_now(win, house):
    prj = win.project
    m = win.place_3d_text((2, 0, 2), (0, -1, 0), (1, 0, 0), {"text": "ONE", "height": 1.0})
    before = m.world_mesh()[0]
    prj.move_models([m.id], 3.0, 0.0) if hasattr(prj, "move_models") else prj.move_items((), [m.id], 3.0, 0.0)
    win._set_selection(set(), {m.id})
    assert win.edit_3d_text({"text": "ONE", "height": 2.0})
    after = prj.model(m.id).world_mesh()[0]
    assert after[:, 0].min() == pytest.approx(before[:, 0].min() * 2 - 2 + 3, abs=0.2)
    assert np.ptp(after[:, 2]) == pytest.approx(2 * np.ptp(before[:, 2]), rel=0.05)
    assert win.edit_3d_text({"text": "TWO"}) and "TWO" in prj.model(m.id).name
    again = prj.model(m.id).world_mesh()[0]
    assert again[:, 2].min() == pytest.approx(after[:, 2].min(), abs=0.1)
    assert again[:, 1].mean() == pytest.approx(after[:, 1].mean(), abs=0.05)


def test_north(win, house):
    win._tool_chosen("north")
    win.click_at(*px(win, (12, -4, 0)))
    to = px(win, (16, -4, 0))
    move(win, to)
    win.click_at(*to)  # north is along the red axis: 90 degrees clockwise from the green one
    assert panel_data.get(win.project, "north") == pytest.approx(270)
    from postterra_sketchmapper.sun_study import sun_turned

    assert sun_turned(win.project, np.array([0.0, 1.0, 0.5])) == pytest.approx([1, 0, 0.5], abs=1e-6)
    assert win.set_north(0) and panel_data.get(win.project, "north") is None


def test_only_one_tag_shows(win, house):
    prj = win.project
    for n in ("Walls", "Trees"):
        prj.add_layer(n)
    prj.set_layer_visible("Walls", False)
    assert win.show_only_tag("trees")
    assert {la.name: la.visible for la in prj.layers} == {"0": False, "Walls": False, "Trees": True}
    assert win.show_tags_again()
    assert {la.name: la.visible for la in prj.layers} == {"0": True, "Walls": False, "Trees": True}


def test_templates_and_the_selection_as_a_design(win, house, tmp_path):
    assert win.save_template("Shop")
    win.project.add_building(Polygon([(20, 0), (24, 0), (24, 4), (20, 4)]), 3.0)
    win._set_selection({house.id}, set())
    win.synchronous = True
    assert win.save_selection(str(tmp_path / "part"))
    assert len(Project.open(tmp_path / "part.ptsm").buildings) == 1
    assert win.new_from_template("shop") or win.new_from_template("Shop")
    assert len(win.project.buildings) == 1 and win.project.file_path is None


def test_new_window_starts_the_app_again(win, monkeypatch):
    from postterra_sketchmapper.ui import updatechip

    got = []
    monkeypatch.setattr(updatechip, "start_detached", lambda exe, *a, cwd=None: got.append((exe, a, cwd)) or True)
    assert win.new_window()
    assert got and got[0][1] == ("-m", "postterra_sketchmapper")


def test_slanted_views_end_when_the_view_turns(win, house):
    def at(p):
        return np.array(win._label_display(p))

    def drawn():  # the hidden window doesn't draw: tell the app that it is about to
        win.main_view.renderer.InvokeEvent("StartEvent")

    assert win.set_oblique("Cabinet 45°")
    cam = win._main_camera()
    o, x, y, z = (at(p) for p in ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)))
    one = np.linalg.norm(x - o)
    assert (x - o)[1] == pytest.approx(0, abs=1) and (z - o)[1] == pytest.approx(one, rel=0.02)  # the front is true
    assert (y - o) == pytest.approx(one * 0.5 * np.sqrt(0.5) * np.ones(2), rel=0.05)  # depth: half, right and up
    cut = tuple(cam.GetViewShear())
    win.plotter.renderer.ResetCamera()  # a fit, then a pan: still slanted, and still square to the front
    drawn()
    f, q = np.array(cam.GetFocalPoint()), np.array(cam.GetPosition())
    cam.SetFocalPoint(*(f + (3, 0, 1)))
    cam.SetPosition(*(q + (3, 0, 1)))
    drawn()
    assert tuple(cam.GetViewShear()) == cut and cam.GetDirectionOfProjection() == pytest.approx((0, 1, 0), abs=2e-3)
    cam.Azimuth(10)
    drawn()
    assert tuple(cam.GetViewShear()) == (0.0, 0.0, 1.0)
    assert win.run_command("OBLIQUE MILITARY") and cam.GetViewShear()[1] == pytest.approx(-1)
    o, x, y, z = (at(p) for p in ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)))
    assert (x - o) @ (y - o) == pytest.approx(0, abs=0.02 * one ** 2)  # the plan stays a true plan
    assert (z - o)[1] > 0 and (z - o)[0] == pytest.approx(0, abs=1)
    win.set_parallel_projection(False)
    drawn()
    assert tuple(cam.GetViewShear()) == (0.0, 0.0, 1.0)
