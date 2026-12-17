"""Comprehensive tests for SketchUp Core Architectural Modeling Workflows:
1. Full 3D RGB Axes Tool + Align View + Reset Axes + .ptsm round-trip
2. Non-Destructive Intersect Faces (With Model / With Selection)
3. Reverse Faces & Orient Faces
4. Rotate (Q) Click-Drag Custom 3D Fold Axis + Protractor Gizmo + slope (4:12) input
"""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import turning
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.solid import Solid, intersect_faces, orient_faces, reverse_face, reverse_faces
from postterra_sketchmapper.ui.rectaxes import orthonormal_frame


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _menu_action(menu, text: str):
    for act in menu.actions():
        if act.text().replace("&", "") == text:
            return act
    return None


def _menu_sub(menu, text: str):
    for act in menu.actions():
        if act.menu() is not None and act.text().replace("&", "") == text:
            return act.menu()
    return None


# ======================================================================
# 1. Full 3D RGB Axes Tool + Align View + Reset Axes
# ======================================================================
def test_orthonormal_frame_sloped_plane():
    origin = (2.0, 3.0, 5.0)
    # Sloped roof plane: X along (1, 0, 0), Y tilted up at 45° with some X component (not yet orthogonal)
    x_dir = (2.0, 0.0, 0.0)
    y_dir = (0.5, 1.0, 1.0)
    o, x, y, z = orthonormal_frame(origin, x_dir, y_dir)
    assert np.allclose(o, origin)
    assert np.allclose(x, (1.0, 0.0, 0.0))
    assert np.allclose(y, (0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)))
    assert np.allclose(z, (0.0, -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)))
    assert abs(float(x @ y)) < 1e-12
    assert abs(float(x @ z)) < 1e-12
    assert abs(float(y @ z)) < 1e-12
    assert np.allclose(np.cross(x, y), z)


def test_3d_axes_three_click_tool_and_live_rgb_preview(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    win._after_model_change()
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_pick_tolerance", lambda xy: 0.05)

    # Simulate 3D sloped roof hits mapped by screen (x, y)
    hits = {
        (100, 100): {"bid": b.id, "mid": None, "pos": np.array([1.0, 2.0, 6.0]), "normal": np.array([0.0, -0.5, 0.866])},
        (200, 100): {"bid": b.id, "mid": None, "pos": np.array([5.0, 2.0, 6.0]), "normal": np.array([0.0, -0.5, 0.866])},
        (100, 200): {"bid": b.id, "mid": None, "pos": np.array([1.0, 6.0, 10.0]), "normal": np.array([0.0, -0.5, 0.866])},
    }
    monkeypatch.setattr(win, "_model_hit", lambda x, y: hits.get((int(x), int(y))))

    win.set_mode("axes3d")
    # Hover before click 1 shows live RGB preview triad
    win._rect_axes_move(100, 100)
    for actor in ("axes_preview_red", "axes_preview_green", "axes_preview_blue"):
        assert actor in win.plotter.actors

    # Click 1: Origin
    assert win.click_at(100, 100)
    assert win._su_state["mode"] == "axes3d" and len(win._su_state["pts"]) == 1

    # Hover & Click 2: Red X direction (+X)
    win._rect_axes_move(200, 100)
    assert win.click_at(200, 100)
    assert len(win._su_state["pts"]) == 2

    # Hover & Click 3: Green Y direction (sloped +Y +Z at 45°) -> derives tilted Blue Z
    win._rect_axes_move(100, 200)
    assert win.click_at(100, 200)
    assert win._su_state is None

    o, x_ax, y_ax, z_ax = win.draw_axes_3d()
    assert np.allclose(o, (1.0, 2.0, 6.0), atol=1e-5)
    assert np.allclose(x_ax, (1.0, 0.0, 0.0), atol=1e-5)
    assert np.allclose(y_ax, (0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)), atol=1e-5)
    assert np.allclose(z_ax, (0.0, -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)), atol=1e-5)
    assert win.axes_turned() and win.axes_tilted()
    # Persistent RGB 3D axes rendered in viewport
    for actor in ("draw_axes_red", "draw_axes_green", "draw_axes_blue"):
        assert actor in win.plotter.actors


def test_align_view_looks_along_minus_z_with_plus_y_up(win):
    b = win.project.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    win._after_model_change()

    # Place tilted 3D axes on a 30° sloped plane
    win.set_draw_axes_3d((4.0, 5.0, 6.0), (1.0, 0.0, 0.0), (0.0, math.cos(math.radians(30)), math.sin(math.radians(30))))
    o, _x, y_ax, z_ax = win.draw_axes_3d()

    # Align View with no selection centers on placed axes origin
    win._set_selection(set(), set())
    win.align_view(animate=False)
    cam = win._main_camera()
    pos = np.array(cam.GetPosition(), float)
    focal = np.array(cam.GetFocalPoint(), float)
    up = np.array(cam.GetViewUp(), float)
    look_dir = (focal - pos) / float(np.linalg.norm(focal - pos))
    assert np.allclose(focal, o, atol=1e-5)
    assert np.allclose(look_dir, -z_ax, atol=1e-5)
    assert np.allclose(up / float(np.linalg.norm(up)), y_ax, atol=1e-5)

    # Align View with building selected centers on building center while keeping -z_axis look & +y_axis up
    win._set_selection({b.id}, set())
    win.align_view(animate=False)
    pos2 = np.array(cam.GetPosition(), float)
    focal2 = np.array(cam.GetFocalPoint(), float)
    up2 = np.array(cam.GetViewUp(), float)
    look_dir2 = (focal2 - pos2) / float(np.linalg.norm(focal2 - pos2))
    assert np.allclose(focal2, (5.0, 4.0, 3.0), atol=1e-4)
    assert np.allclose(look_dir2, -z_ax, atol=1e-5)
    assert np.allclose(up2 / float(np.linalg.norm(up2)), y_ax, atol=1e-5)


def test_reset_axes_and_backward_compat_set_draw_axes(win):
    # Both 2D call conventions work: (angle, origin) AND (origin, angle)
    win.set_draw_axes(25.0, (3.0, 4.0))
    ang, orig = win.draw_axes()
    assert ang == pytest.approx(25.0)
    assert np.allclose(orig, (3.0, 4.0))

    win.set_draw_axes((7.0, -2.0), 40.0)
    ang2, orig2 = win.draw_axes()
    assert ang2 == pytest.approx(40.0)
    assert np.allclose(orig2, (7.0, -2.0))

    win.reset_axes()
    assert not win.axes_turned()
    assert not win.axes_tilted()
    assert win.project.axes is None
    o, x, y, z = win.draw_axes_3d()
    assert np.allclose(o, (0, 0, 0))
    assert np.allclose(x, (1, 0, 0))
    assert np.allclose(y, (0, 1, 0))
    assert np.allclose(z, (0, 0, 1))


def test_axes_3d_and_legacy_2d_ptsm_round_trip(win, tmp_path):
    win.project.add_building(box(0, 0, 8, 6), 5.0, base_z=0.0)
    win.set_draw_axes_3d((2.5, -1.5, 5.0), (0.8, 0.6, 0.0), (-0.36, 0.48, 0.8))
    o0, x0, y0, z0 = win.draw_axes_3d()

    f3d = tmp_path / "axes3d.ptsm"
    win.project.save(f3d)
    loaded = Project.open(f3d)
    assert loaded.axes is not None
    assert np.allclose(loaded.axes["origin"], o0, atol=1e-6)
    assert np.allclose(loaded.axes["x_axis"], x0, atol=1e-6)
    assert np.allclose(loaded.axes["y_axis"], y0, atol=1e-6)
    assert np.allclose(loaded.axes["z_axis"], z0, atol=1e-6)

    # Legacy 2D .ptsm file (only "angle" and 2-element "origin") opens seamlessly
    f2d = tmp_path / "legacy2d.ptsm"
    with zipfile.ZipFile(f3d, "r") as zin:
        doc = json.loads(zin.read("project.json"))
    doc["axes"] = {"angle": 35.0, "origin": [4.0, -2.0]}
    with zipfile.ZipFile(f2d, "w") as zout:
        zout.writestr("project.json", json.dumps(doc))
    loaded2d = Project.open(f2d)
    assert loaded2d.axes["angle"] == pytest.approx(35.0)
    assert np.allclose(loaded2d.axes["origin"], (4.0, -2.0, 0.0))
    assert np.allclose(loaded2d.axes["z_axis"], (0.0, 0.0, 1.0))
    rad = math.radians(35.0)
    assert np.allclose(loaded2d.axes["x_axis"], (math.cos(rad), math.sin(rad), 0.0))


def test_axes_menu_and_context_menu_items(win, monkeypatch):
    monkeypatch.setattr(win, "_model_hit", lambda x, y: None)
    assert hasattr(win, "axes_menu")
    assert _menu_action(win.axes_menu, "Axes (3D)") is not None
    assert _menu_action(win.axes_menu, "Align View") is not None
    assert _menu_action(win.axes_menu, "Reset Axes") is not None

    menu = win.view_menu_at(10, 10)
    ax_sub = _menu_sub(menu, "Axes")
    assert ax_sub is not None
    assert _menu_action(ax_sub, "Place 3D Axes") is not None
    assert _menu_action(ax_sub, "Align View") is not None
    reset_act = _menu_action(ax_sub, "Reset Axes")
    assert reset_act is not None and not reset_act.isEnabled()

    win.set_draw_axes_3d((1, 2, 3), (0, 1, 0), (-1, 0, 0))
    menu2 = win.view_menu_at(10, 10)
    reset_act2 = _menu_action(_menu_sub(menu2, "Axes"), "Reset Axes")
    assert reset_act2.isEnabled()


# ======================================================================
# 2. Non-Destructive Intersect Faces (With Model / With Selection)
# ======================================================================
def test_intersect_faces_overlapping_boxes_imprints_edges_nondestructively():
    s1 = Solid.from_prism(box(0, 0, 10, 10), 0.0, 6.0)
    s2 = Solid.from_prism(box(5, 3, 15, 7), 0.0, 8.0)
    area1_before = sum(s1.area(f) for f in range(len(s1.faces)))
    vol1_before = s1.volume()
    s2_faces_before = len(s2.faces)

    res = intersect_faces(s1, [s2])
    assert len(res.faces) > len(s1.faces)  # intersection edges imprinted/split faces
    assert res.is_closed()
    assert res.volume() == pytest.approx(vol1_before, rel=1e-4)
    assert sum(res.area(f) for f in range(len(res.faces))) == pytest.approx(area1_before, rel=1e-4)
    # Cutter solid completely untouched (non-destructive)
    assert len(s2.faces) == s2_faces_before


def test_intersect_faces_chimney_closed_loop_island_on_roof():
    # Chimney punches straight through the middle of a flat roof (closed interior loop)
    house = Solid.from_prism(box(0, 0, 10, 10), 0.0, 6.0)
    chimney = Solid.from_prism(box(4, 4, 6, 6), 3.0, 9.0)
    res = intersect_faces(house, [chimney])
    # Top roof face (z == 6) must be split into 2 faces: the 2x2 inner island + 96 m² outer holed roof
    roof_faces = [f for f in range(len(res.faces)) if res.normal(f)[2] > 0.99]
    assert len(roof_faces) == 2
    areas = sorted(res.area(f) for f in roof_faces)
    assert areas[0] == pytest.approx(4.0, rel=1e-4)
    assert areas[1] == pytest.approx(96.0, rel=1e-4)
    assert res.is_closed()


def test_intersect_faces_gable_roof_dormer_valley():
    # Gable roof sloping from z=6 at y=0,8 to ridge z=10 at y=4
    fp = box(0, 0, 12, 8)
    gable = Solid.from_roof(fp, 0.0, [(box(0, 0, 12, 4), (0.0, 1.0, 6.0)),
                                      (box(0, 4, 12, 8), (0.0, -1.0, 14.0))])
    dormer = Solid.from_prism(box(4, 1, 8, 5), 5.0, 11.0)
    res = intersect_faces(gable, [dormer])
    assert len(res.faces) > len(gable.faces)
    assert res.is_closed()
    assert res.volume() == pytest.approx(gable.volume(), rel=1e-4)


def test_project_intersect_faces_model_vs_selection_and_undo_redo():
    prj = Project()
    b1 = prj.add_building(box(0, 0, 10, 10), 6.0, base_z=0.0)
    b2 = prj.add_building(box(6, 2, 14, 8), 8.0, base_z=0.0)
    b3 = prj.add_building(box(20, 20, 24, 24), 4.0, base_z=0.0)

    # Intersect b1 With Selection (only b1 selected -> nothing to cut against)
    r_empty = prj.intersect_faces([b1.id], scope="selection")
    assert r_empty["modified"] == []

    # Intersect b1 With Model -> splits b1 against b2, keeps ALL 3 buildings intact
    r_model = prj.intersect_faces([b1.id], scope="model")
    assert b1.id in r_model["modified"]
    assert r_model["faces_added"] > 0
    assert len(prj.buildings) == 3  # non-destructive
    b1_split_faces = len(prj.building(b1.id).solid.faces)
    assert b1_split_faces > 6
    assert prj.building(b2.id).solid is None  # b2 was not a target

    # Undo restores original b1
    prj.undo()
    assert prj.building(b1.id).solid is None

    # Redo reapplies exact split
    prj.redo()
    assert len(prj.building(b1.id).solid.faces) == b1_split_faces

    # Undo, then Intersect [b1, b2] With Selection -> splits BOTH b1 and b2
    prj.undo()
    r_sel = prj.intersect_faces([b1.id, b2.id], scope="selection")
    assert set(r_sel["modified"]) == {b1.id, b2.id}
    assert len(prj.building(b1.id).solid.faces) > 6
    assert len(prj.building(b2.id).solid.faces) > 6
    assert prj.building(b3.id).solid is None


def test_context_menu_intersect_faces_with_model_and_selection(win, monkeypatch):
    b1 = win.project.add_building(box(0, 0, 10, 10), 6.0, base_z=0.0)
    b2 = win.project.add_building(box(6, 2, 14, 8), 8.0, base_z=0.0)
    win._after_model_change(select=[b1.id])
    monkeypatch.setattr(win, "_model_hit", lambda x, y: None)

    menu = win.view_menu_at(10, 10)
    inter = _menu_sub(menu, "Intersect Faces")
    assert inter is not None
    with_model = _menu_action(inter, "With Model")
    with_sel = _menu_action(inter, "With Selection")
    assert with_model is not None and with_sel is not None

    with_model.trigger()
    assert len(win.project.building(b1.id).solid.faces) > 6
    assert len(win.project.buildings) == 2


# ======================================================================
# 3. Reverse Faces & Orient Faces
# ======================================================================
def test_solid_reverse_face_and_reverse_faces():
    s = Solid.from_prism(box(0, 0, 6, 4), 0.0, 5.0)
    n0 = s.normal(0)
    s_one = reverse_face(s, 0)
    assert np.allclose(s_one.normal(0), -n0)
    for f in range(1, len(s.faces)):
        assert np.allclose(s_one.normal(f), s.normal(f))

    s_all = reverse_faces(s)
    assert s_all.volume() == pytest.approx(-s.volume(), rel=1e-6)
    for f in range(len(s.faces)):
        assert np.allclose(s_all.normal(f), -s.normal(f))


def test_solid_orient_faces_fixes_single_inverted_and_fully_inverted_solid():
    s = Solid.from_prism(box(0, 0, 8, 6), 0.0, 5.0)
    expected_vol = s.volume()
    assert expected_vol > 0 and s.is_closed()

    # Case A: single inverted face
    bad_one = reverse_face(s, 2)
    assert not bad_one.is_closed()
    fixed_one = orient_faces(bad_one)
    assert fixed_one.is_closed()
    assert fixed_one.volume() == pytest.approx(expected_vol, rel=1e-6)
    for f in range(len(s.faces)):
        assert np.allclose(fixed_one.normal(f), s.normal(f))

    # Case B: all faces inverted (inside-out solid)
    bad_all = reverse_faces(s)
    assert bad_all.volume() < 0
    fixed_all = orient_faces(bad_all)
    assert fixed_all.is_closed()
    assert fixed_all.volume() == pytest.approx(expected_vol, rel=1e-6)
    for f in range(len(s.faces)):
        assert np.allclose(fixed_all.normal(f), s.normal(f))


def test_project_reverse_and_orient_faces_undo_redo_and_context_menu(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 6, 4), 5.0, base_z=0.0)
    win._after_model_change(select=[b.id])
    orig_vol = _solid_of(win.project.building(b.id)).volume()

    # Right-click context menu on a single face (roof center) -> Reverse Faces reverses that picked face
    roof_hit = {"bid": b.id, "mid": None, "pos": np.array([3.0, 2.0, 5.0]), "normal": np.array([0.0, 0.0, 1.0]), "roof": False}
    monkeypatch.setattr(win, "_model_hit", lambda x, y: roof_hit)
    menu = win.view_menu_at(50, 50)
    rev_act = _menu_action(menu, "Reverse Faces")
    ori_act = _menu_action(menu, "Orient Faces")
    assert rev_act is not None and ori_act is not None

    rev_act.trigger()
    s_rev = win.project.building(b.id).solid
    assert not s_rev.is_closed()  # one face reversed

    # Orient Faces fixes it back to outward closed solid
    ori_act.trigger()
    s_ori = win.project.building(b.id).solid
    assert s_ori.is_closed()
    assert s_ori.volume() == pytest.approx(orig_vol, rel=1e-6)

    # Undo reverses Orient Faces, undo again restores pristine building
    win.undo()
    assert not win.project.building(b.id).solid.is_closed()
    win.undo()
    assert _solid_of(win.project.building(b.id)).is_closed()

    # Project.reverse_faces (whole building) + Project.orient_faces + redo
    win.project.reverse_faces([b.id])
    assert win.project.building(b.id).solid.volume() == pytest.approx(-orig_vol, rel=1e-6)
    win.project.orient_faces([b.id])
    assert win.project.building(b.id).solid.volume() == pytest.approx(orig_vol, rel=1e-6)


# ======================================================================
# 4. Rotate (Q) Click-Drag Custom 3D Fold Axis
# ======================================================================
def test_turning_fold_items_arbitrary_3d_axis():
    prj = Project()
    # Flat awning slab from x=0..4, y=0..2, z=3..3.5; fold 90° around its diagonal hinge along (1, 1, 0)
    b = prj.add_building(box(0, 0, 4, 2), 0.5, base_z=3.0)
    v = np.array([[x, y, z] for z in (3.0, 3.5) for y in (0.0, 2.0) for x in (0.0, 4.0)], float)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    m = prj._add_geo_model("Awning", [MeshPart(vertices=v, faces=f, name="awning")], "solid")

    pivot = np.array([0.0, 0.0, 3.0])
    axis = np.array([1.0, 0.0, 0.0])  # fold around the South bottom edge (y=0, z=3)
    turning.fold_items(prj, [b.id], [m.id], 90.0, axis, pivot, checkpoint=True)

    # Building vertices: point (0, 2, 3) rotated +90° about +X through (0, 0, 3) goes to (0, 0, 5)
    bv = prj.building(b.id).solid.vertices
    assert bv[:, 2].max() == pytest.approx(5.0, abs=1e-5)
    assert bv[:, 1].min() == pytest.approx(-0.5, abs=1e-5)

    # Model vertices rotated identically
    mv, _ = prj.model(m.id).world_mesh()
    assert mv[:, 2].max() == pytest.approx(5.0, abs=1e-5)

    # Undo restores original horizontal slab
    prj.undo()
    assert prj.building(b.id).base_z == pytest.approx(3.0)
    assert prj.building(b.id).roof_z == pytest.approx(3.5)
    mv0, _ = prj.model(m.id).world_mesh()
    assert mv0[:, 2].max() == pytest.approx(3.5, abs=1e-5)


def test_rotate_click_drag_custom_3d_fold_axis_two_clicks_and_gizmo(win, monkeypatch):
    # Awning building: x in [0, 4], y in [0, 2], z in [3, 3.5]
    b = win.project.add_building(box(0, 0, 4, 2), 0.5, base_z=3.0)
    win._after_model_change(select=[b.id])
    win.set_mode("rotatebld")

    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    monkeypatch.setattr(win, "_pick_tolerance", lambda xy: 0.2)

    # Phase 1: Press LMB on 3D corner (0, 0, 3) and drag to (4, 0, 3) along the 3D South bottom edge (+X)
    hits = {
        (10, 10): {"bid": b.id, "mid": None, "pos": np.array([0.0, 0.0, 3.0]), "normal": np.array([0.0, -1.0, 0.0])},
        (50, 10): {"bid": b.id, "mid": None, "pos": np.array([4.0, 0.0, 3.0]), "normal": np.array([0.0, -1.0, 0.0])},
    }
    monkeypatch.setattr(win, "_model_hit", lambda x, y: hits.get((int(x), int(y))))

    assert win._begin_drag(10, 10)
    assert win._drag["turn"] == "fold_axis"
    win._drag_update(50, 10)
    assert np.allclose(win._drag["axis_vec"], (1.0, 0.0, 0.0), atol=1e-6)
    # Protractor gizmo + custom 3D fold axis line rendered perpendicular to the dragged edge
    assert "pg_ring" in win.plotter.actors
    assert "pg_axis" in win.plotter.actors

    win._end_drag()
    assert win._drag is None
    assert win._fold_rot is not None
    assert np.allclose(win._fold_rot["axis"], (1.0, 0.0, 0.0), atol=1e-6)
    assert np.allclose(win._fold_rot["pivot"], (0.0, 0.0, 3.0), atol=1e-6)

    # Phase 2 & 3: Rays looking along -X onto the YZ rotation plane (x = 0)
    # (y, z) = (sx / 10, 3.0 + sy / 10)
    monkeypatch.setattr(win, "_display_ray",
                        lambda sx, sy: (np.array([20.0, sx / 10.0, 3.0 + sy / 10.0]), np.array([-1.0, 0.0, 0.0])))

    steps_before = len(win.project._undo)
    # Click 1: reference arm along +Y -> (0, 2, 3) => (sx=20, sy=0)
    assert win._begin_drag(20, 0)
    assert win._fold_rot is not None and np.allclose(win._fold_rot["ref_u"], (0.0, 1.0, 0.0), atol=1e-6)

    # Hover preview to +45° -> (0, 2, 5) => (sx=20, sy=20)
    win._pg_hover_move(20, 20)
    assert win._fold_rot["angle"] == pytest.approx(45.0, abs=1e-3)

    # Click 2: fold to +90° -> (0, 0, 5) => (sx=0, sy=20)
    assert win._begin_drag(0, 20)
    assert win._fold_rot is None
    assert len(win.project._undo) == steps_before + 1

    bv = win.project.building(b.id).solid.vertices
    assert bv[:, 2].max() == pytest.approx(5.0, abs=1e-4)

    # Undo restores exact pre-fold building
    win.undo()
    assert win.project.building(b.id).roof_z == pytest.approx(3.5, abs=1e-4)


def test_rotate_custom_3d_fold_axis_typed_angle_and_slope(win, monkeypatch):
    b = win.project.add_building(box(0, 0, 4, 2), 0.5, base_z=3.0)
    win._after_model_change(select=[b.id])
    win.set_mode("rotatebld")

    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_snap_step", lambda: 0.0)
    monkeypatch.setattr(win, "_pick_tolerance", lambda xy: 0.2)

    # Lock custom 3D fold axis along a pitched 3D diagonal edge from (0,0,3) to (4,0,3)
    hits = {
        (10, 10): {"bid": b.id, "mid": None, "pos": np.array([0.0, 0.0, 3.0]), "normal": np.array([0.0, -1.0, 0.0])},
        (50, 10): {"bid": b.id, "mid": None, "pos": np.array([4.0, 0.0, 3.0]), "normal": np.array([0.0, -1.0, 0.0])},
    }
    monkeypatch.setattr(win, "_model_hit", lambda x, y: hits.get((int(x), int(y))))

    assert win._begin_drag(10, 10)
    win._drag_update(50, 10)
    win._end_drag()
    assert win._fold_rot is not None

    # Type a classic architectural roof slope "4:12" directly!
    steps = len(win.project._undo)
    assert win._su_typed("4:12")
    assert win._fold_rot is None
    assert len(win.project._undo) == steps + 1
    expected_deg = math.degrees(math.atan2(4.0, 12.0))
    assert win._last_drag["angle"] == pytest.approx(expected_deg, abs=1e-4)

    # Immediately refine with an exact typed angle "30" in the same undo step
    assert win._typed_after_drag("30")
    assert len(win.project._undo) == steps + 1
    assert win._last_drag["angle"] == pytest.approx(30.0, abs=1e-4)
    # Check point (0, 2, 3) rotated 30° about +X through (0, 0, 3) reaches z = 3 + 2*sin(30°) = 4.0
    bv = win.project.building(b.id).solid.vertices
    # Top corner (0, 2, 3.5) goes to z = 3 + 2*sin(30°) + 0.5*cos(30°)
    assert bv[:, 2].max() == pytest.approx(3.0 + 2.0 * 0.5 + 0.5 * math.cos(math.radians(30.0)), abs=1e-4)
