"""Tests for arbitrary-angle editing of lines, drawn face shapes, and buildings (ui/angle_edit.py + ui/freerect.py)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import drawnshape as ds
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import FaceError, face_axes
from postterra_sketchmapper.ui import angle_edit as ae

FRONT = np.array([0.0, -1.0, 0.0])
WINDOW = [(3, 0, 2), (5, 0, 2), (5, 0, 4), (3, 0, 4)]  # 2 x 2 m on y = 0 wall, centre (4, 0, 3)


def _edge_lengths(pts_2d) -> list[float]:
    p = np.asarray(pts_2d, float)
    q = np.roll(p, -1, axis=0)
    return sorted(float(np.hypot(dx, dy)) for dx, dy in (q - p))


def _edge_angles_mod90(pts_2d) -> list[float]:
    p = np.asarray(pts_2d, float)
    q = np.roll(p, -1, axis=0)
    return sorted(round(math.degrees(math.atan2(dy, dx)) % 90.0, 4) for dx, dy in (q - p))


# =========================================================================== 1. Polar & angled size parsers
class TestParsersAnd2DGeometry:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("5.2 @35", (5.2, 35.0)),
            ("5.2 @ 35°", (5.2, 35.0)),
            ("3.0 @-22.5", (3.0, -22.5)),
            ("5 @-15", (5.0, -15.0)),
            ("3.5, 60°", (3.5, 60.0)),
            ("5.2, 35°", (5.2, 35.0)),
            ("5.2; -12.5deg", (5.2, -12.5)),
            ("5.2 <35", (5.2, 35.0)),
            ("520cm @45", (5.2, 45.0)),
            ("5.2", (5.2, None)),
            ("250cm", (2.5, None)),
        ],
    )
    def test_parse_line_angle_valid(self, text, expected):
        got = ae.parse_line_angle(text)
        assert got is not None
        assert got[0] == pytest.approx(expected[0])
        if expected[1] is None:
            assert got[1] is None
        else:
            assert got[1] == pytest.approx(expected[1])

    @pytest.mark.parametrize("text", ["", "   ", "abc", "@12,8", "4, 2", "0 @30", "-5 @30", "5 @xyz", "5x", "4x2"])
    def test_parse_line_angle_invalid(self, text):
        assert ae.parse_line_angle(text) is None

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("4,2 @30", (4.0, 2.0, 30.0)),
            ("4, 2 @30", (4.0, 2.0, 30.0)),
            ("4x2 @45.5", (4.0, 2.0, 45.5)),
            ("4 × 2 @ -18°", (4.0, 2.0, -18.0)),
            ("4,2,30°", (4.0, 2.0, 30.0)),
            ("4, 2, -22.5", (4.0, 2.0, -22.5)),
            ("4;2;67.3°", (4.0, 2.0, 67.3)),
            ("400cm x 200cm @15deg", (4.0, 2.0, 15.0)),
            ("4,2 <30", (4.0, 2.0, 30.0)),
            ("4,2", (4.0, 2.0, None)),
            ("4x2", (4.0, 2.0, None)),
            ("4 × 2", (4.0, 2.0, None)),
        ],
    )
    def test_parse_rect_angle_valid(self, text, expected):
        got = ae.parse_rect_angle(text)
        assert got is not None
        assert got[0] == pytest.approx(expected[0])
        assert got[1] == pytest.approx(expected[1])
        if expected[2] is None:
            assert got[2] is None
        else:
            assert got[2] == pytest.approx(expected[2])

    @pytest.mark.parametrize(
        "text",
        ["", "abc", "@12,8", "5x", "x5", "5.2", "3.5, 60°", "0,2 @30", "-4,2 @30", "4,2 @bad", "4,2,30,10"],
    )
    def test_parse_rect_angle_invalid(self, text):
        assert ae.parse_rect_angle(text) is None

    def test_rotated_rect_2d_corner_and_centred(self):
        pts = ae.rotated_rect_2d((1.0, 2.0), 4.0, 2.0, 30.0, centred=False)
        assert pts.shape == (4, 2)
        assert np.allclose(pts[0], (1.0, 2.0))
        assert _edge_lengths(pts) == pytest.approx([2.0, 2.0, 4.0, 4.0])
        assert _edge_angles_mod90(pts) == pytest.approx([30.0] * 4)

        pts_c = ae.rotated_rect_2d((5.0, 5.0), 4.0, 2.0, 90.0, centred=True)
        assert np.allclose(pts_c.mean(axis=0), (5.0, 5.0))
        # At 90°: width 4 runs along +Y, height 2 runs along -X
        assert (pts_c[:, 0].max() - pts_c[:, 0].min()) == pytest.approx(2.0)
        assert (pts_c[:, 1].max() - pts_c[:, 1].min()) == pytest.approx(4.0)

        with pytest.raises(ValueError):
            ae.rotated_rect_2d((0, 0), 0.0, 2.0, 30.0)

    def test_line_end_2d(self):
        end = ae.line_end_2d((1.0, 2.0), 5.0, 90.0)
        assert end.shape == (2,)
        assert np.allclose(end, (1.0, 7.0))
        end2 = ae.line_end_2d((0.0, 0.0), 10.0, 30.0)
        assert np.allclose(end2, (10.0 * math.cos(math.radians(30.0)), 5.0))


# =========================================================================== 2. Measure & edit drawn shapes on wall + 25° hip roof
class TestDrawnShapeEditing:
    def test_wall_shape_resize_and_arbitrary_angles_with_undo(self):
        prj = Project()
        b = prj.add_building(box(0, 0, 12, 6), 8.0, base_z=0.0)
        prj.draw_on_face(b.id, (4, 0, 3), FRONT, WINDOW)
        s0 = prj.view_solid(b.id)
        f0 = s0.face_at((4, 0, 3), FRONT)
        assert ds.is_drawn_shape(s0, f0)

        m0 = ae.measure_drawn_shape(s0, f0)
        assert m0["width"] == pytest.approx(2.0)
        assert m0["height"] == pytest.approx(2.0)
        assert m0["angle_deg"] == pytest.approx(0.0)

        # Resize to 4.2 x 1.8 and rotate to 33.5°
        undo_before = len(prj._undo)
        f1 = ae.edit_drawn_shape(prj, b.id, f0, width=4.2, height=1.8, angle_deg=33.5)
        assert len(prj._undo) == undo_before + 1
        s1 = prj.view_solid(b.id)
        assert s1.is_closed() and ds.is_drawn_shape(s1, f1)
        m1 = ae.measure_drawn_shape(s1, f1)
        assert m1["width"] == pytest.approx(4.2, abs=1e-4)
        assert m1["height"] == pytest.approx(1.8, abs=1e-4)
        assert m1["angle_deg"] == pytest.approx(33.5, abs=1e-4)
        assert m1["area"] == pytest.approx(4.2 * 1.8, abs=1e-4)

        # Rotate to 90° (4.2 m side now runs vertically, 1.8 m side horizontally)
        f2 = ae.edit_drawn_shape(prj, b.id, f1, angle_deg=90.0)
        s2 = prj.view_solid(b.id)
        assert s2.is_closed() and ds.is_drawn_shape(s2, f2)
        m2 = ae.measure_drawn_shape(s2, f2)
        assert sorted([m2["width"], m2["height"]]) == pytest.approx([1.8, 4.2], abs=1e-4)
        assert m2["width"] == pytest.approx(1.8, abs=1e-4)
        assert m2["height"] == pytest.approx(4.2, abs=1e-4)
        assert m2["angle_deg"] == pytest.approx(0.0, abs=1e-4)

        # Rotate to -18° and resize height to 2.5
        f3 = ae.edit_drawn_shape(prj, b.id, f2, width=3.0, height=2.5, angle_deg=-18.0)
        s3 = prj.view_solid(b.id)
        assert s3.is_closed() and ds.is_drawn_shape(s3, f3)
        m3 = ae.measure_drawn_shape(s3, f3)
        assert m3["width"] == pytest.approx(3.0, abs=1e-4)
        assert m3["height"] == pytest.approx(2.5, abs=1e-4)
        assert m3["angle_deg"] == pytest.approx(-18.0, abs=1e-4)

        # Undo restores step by step cleanly back to original 2x2 @ 0°
        assert prj.undo()
        assert prj.undo()
        assert prj.undo()
        s_back = prj.view_solid(b.id)
        f_back = s_back.face_at((4, 0, 3), FRONT)
        mb = ae.measure_drawn_shape(s_back, f_back)
        assert mb["width"] == pytest.approx(2.0, abs=1e-4)
        assert mb["height"] == pytest.approx(2.0, abs=1e-4)
        assert mb["angle_deg"] == pytest.approx(0.0, abs=1e-4)

    def test_sloped_25deg_hip_roof_shape_resize_and_rotate(self):
        prj = Project()
        b = prj.add_building(box(0, 0, 14, 10), 4.0, base_z=0.0)
        prj.set_roof(b.id, RoofSpec("hip", pitch=25.0))
        s = prj.view_solid(b.id)

        # Pick the largest sloped (~25°) hip roof face
        sloped_faces = []
        for idx in range(len(s.faces)):
            n = s.normal(idx)
            # Slope of 25° => nz = cos(25°) ≈ 0.9063
            if 0.85 < float(n[2]) < 0.95:
                sloped_faces.append((s.area(idx), idx))
        assert sloped_faces, "Expected 25° sloped hip roof faces"
        _area, roof_f = max(sloped_faces)
        n_roof = s.normal(roof_f)
        pitch_actual = math.degrees(math.acos(np.clip(float(n_roof[2]), -1.0, 1.0)))
        assert pitch_actual == pytest.approx(25.0, abs=0.5)

        # Draw a 2.0 x 1.2 m skylight rectangle centred on that sloped hip roof face
        poly, o, u, v = s.polygon2d(roof_f)
        rep = poly.centroid
        rect2 = ae.rotated_rect_2d((rep.x, rep.y), 2.0, 1.2, 0.0, centred=True)
        corners3 = [o + float(du) * u + float(dv) * v for du, dv in rect2]
        center3 = o + float(rep.x) * u + float(rep.y) * v

        prj.draw_on_face(b.id, center3, n_roof, corners3)
        s0 = prj.view_solid(b.id)
        f0 = s0.face_at(center3, n_roof, tol=0.05)
        assert f0 is not None and ds.is_drawn_shape(s0, f0)

        m0 = ae.measure_drawn_shape(s0, f0)
        assert m0["width"] == pytest.approx(2.0, abs=1e-3)
        assert m0["height"] == pytest.approx(1.2, abs=1e-3)
        assert m0["angle_deg"] == pytest.approx(0.0, abs=1e-3)

        undo_before = len(prj._undo)

        # 1) Edit to 2.6 x 1.4 @ 33.5° on the 25° sloped hip roof
        f1 = ae.edit_drawn_shape(prj, b.id, f0, width=2.6, height=1.4, angle_deg=33.5)
        assert len(prj._undo) == undo_before + 1
        s1 = prj.view_solid(b.id)
        assert prj.building(b.id).roof.solid.is_closed()
        m1 = ae.measure_drawn_shape(s1, f1)
        assert m1["width"] == pytest.approx(2.6, abs=1e-3)
        assert m1["height"] == pytest.approx(1.4, abs=1e-3)
        assert m1["angle_deg"] == pytest.approx(33.5, abs=1e-3)
        # All vertices remain strictly coplanar on the 25° roof slope
        pts1 = s1.loop_points(f1)
        assert np.allclose((pts1 - o) @ n_roof, 0.0, atol=1e-5)

        # 2) Rotate to 90°
        f2 = ae.edit_drawn_shape(prj, b.id, f1, angle_deg=90.0)
        s2 = prj.view_solid(b.id)
        assert prj.building(b.id).roof.solid.is_closed()
        m2 = ae.measure_drawn_shape(s2, f2)
        assert m2["width"] == pytest.approx(1.4, abs=1e-3)
        assert m2["height"] == pytest.approx(2.6, abs=1e-3)
        assert m2["angle_deg"] == pytest.approx(0.0, abs=1e-3)

        # 3) Rotate to -18°
        f3 = ae.edit_drawn_shape(prj, b.id, f2, width=2.2, height=1.5, angle_deg=-18.0)
        s3 = prj.view_solid(b.id)
        assert prj.building(b.id).roof.solid.is_closed()
        m3 = ae.measure_drawn_shape(s3, f3)
        assert m3["width"] == pytest.approx(2.2, abs=1e-3)
        assert m3["height"] == pytest.approx(1.5, abs=1e-3)
        assert m3["angle_deg"] == pytest.approx(-18.0, abs=1e-3)

        # Undo 3 times cleanly restores original 2.0 x 1.2 @ 0°
        assert prj.undo() and prj.undo() and prj.undo()
        s_back = prj.view_solid(b.id)
        f_back = s_back.face_at(center3, n_roof, tol=0.05)
        mb = ae.measure_drawn_shape(s_back, f_back)
        assert mb["width"] == pytest.approx(2.0, abs=1e-3)
        assert mb["height"] == pytest.approx(1.2, abs=1e-3)
        assert mb["angle_deg"] == pytest.approx(0.0, abs=1e-3)

    def test_edit_drawn_shape_refuses_off_face(self):
        prj = Project()
        b = prj.add_building(box(0, 0, 10, 4), 6.0, base_z=0.0)
        prj.draw_on_face(b.id, (4, 0, 3), FRONT, WINDOW)
        s0 = prj.view_solid(b.id)
        f0 = s0.face_at((4, 0, 3), FRONT)
        with pytest.raises(FaceError):
            ae.edit_drawn_shape(prj, b.id, f0, width=25.0, height=2.0, angle_deg=0.0)


# =========================================================================== 3. Edit building dimensions & angle
class TestBuildingDimensionsEdit:
    def test_edit_building_width_depth_height_and_angle(self):
        prj = Project()
        b = prj.add_building(box(0, 0, 10, 6), 5.0, base_z=1.0)
        m0 = ae.measure_building(prj, b.id)
        assert (m0["width"], m0["depth"], m0["height"], m0["angle_deg"]) == pytest.approx((10.0, 6.0, 5.0, 0.0))

        undo_before = len(prj._undo)
        b1 = ae.edit_building_dimensions(prj, b.id, width=14.0, depth=8.0, height=9.5, angle_deg=27.5)
        assert len(prj._undo) == undo_before + 1
        assert b1.base_z == pytest.approx(1.0)
        assert b1.roof_z == pytest.approx(10.5)

        m1 = ae.measure_building(prj, b.id)
        assert m1["width"] == pytest.approx(14.0, abs=1e-4)
        assert m1["depth"] == pytest.approx(8.0, abs=1e-4)
        assert m1["height"] == pytest.approx(9.5, abs=1e-4)
        assert m1["angle_deg"] == pytest.approx(27.5, abs=1e-4)
        assert np.allclose(m1["center_xy"], m0["center_xy"], atol=1e-4)

        # Single undo restores original building completely
        assert prj.undo()
        m_back = ae.measure_building(prj, b.id)
        assert (m_back["width"], m_back["depth"], m_back["height"], m_back["angle_deg"]) == pytest.approx(
            (10.0, 6.0, 5.0, 0.0), abs=1e-4
        )


# =========================================================================== 4. FreeRectangles typed angled placement & free-angle Rotate (Q)
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _front_view(w, monkeypatch, snap=0.0):
    monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(w, "_display_ray", lambda x, y: (np.array([x / 100.0, -50.0, y / 100.0]),
                                                         np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(w, "_model_hit", lambda x, y: {"bid": 1, "mid": None, "roof": False,
                                                       "pos": np.array([x / 100.0, 0.0, y / 100.0]),
                                                       "normal": FRONT.copy()})
    monkeypatch.setattr(w, "_edge_under", lambda x, y, bid: None)
    monkeypatch.setattr(w, "_snap_step", lambda: snap)


class TestFreeRectanglesAngled:
    def test_ground_typed_angled_rectangle(self, win):
        win.set_mode("rect")
        before = {b.id for b in win.project.buildings}
        assert win._rect_xy((2.0, 3.0))
        assert win._tool_typed("4, 2 @30")
        (new_b,) = [b for b in win.project.buildings if b.id not in before]
        assert new_b.polygon.area == pytest.approx(8.0, abs=1e-4)
        coords = np.asarray(new_b.polygon.exterior.coords)[:-1]
        assert _edge_lengths(coords) == pytest.approx([2.0, 2.0, 4.0, 4.0], abs=1e-4)
        assert _edge_angles_mod90(coords) == pytest.approx([30.0] * 4, abs=1e-3)

    def test_wall_face_typed_angled_rectangle(self, win, monkeypatch):
        _front_view(win, monkeypatch)
        b = win.project.add_building(box(0, 0, 12, 4), 8.0, base_z=0.0)
        win._after_model_change()
        win.set_mode("rect")
        assert win.click_at(400, 300)  # start at x=4, z=3 on front wall
        assert win._face_draw is not None and win._face_draw["mode"] == "rect"
        assert win._face_angle_typed("4, 2 @30")

        s = win.project.view_solid(b.id)
        # Find the newly drawn shape face on FRONT
        drawn_faces = [f for f in range(len(s.faces)) if ds.is_drawn_shape(s, f)]
        assert len(drawn_faces) == 1
        info = ae.measure_drawn_shape(s, drawn_faces[0])
        assert info["width"] == pytest.approx(4.0, abs=1e-3)
        assert info["height"] == pytest.approx(2.0, abs=1e-3)
        assert info["angle_deg"] == pytest.approx(30.0, abs=1e-3)
        assert s.is_closed()

    def test_rotate_drawn_shape_decimal_angle_and_alt_free_rotation(self, win, monkeypatch):
        _front_view(win, monkeypatch, snap=0.1)
        b = win.project.add_building(box(0, 0, 12, 4), 8.0, base_z=0.0)
        win.project.draw_on_face(b.id, (4, 0, 3), FRONT, WINDOW)
        win._after_model_change(select=[b.id])
        win.set_mode("rotatebld")

        # Hold Alt while dragging 22.3° -> NO 15° snapping!
        monkeypatch.setattr(win, "_shape_alt_held", lambda: True)
        ang_rad = math.radians(22.3)
        assert win._begin_drag(480, 300)
        win._drag_update(400 + 80 * math.cos(ang_rad), 300 + 80 * math.sin(ang_rad))
        win._end_drag()
        s = win.project.view_solid(b.id)
        f = s.face_at((4, 0, 3), FRONT)
        m = ae.measure_drawn_shape(s, f)
        assert m["angle_deg"] == pytest.approx(22.3, abs=0.15)

        # Typing decimal angle 27.5 makes it exact
        assert win._typed_after_drag("27.5")
        s2 = win.project.view_solid(b.id)
        f2 = s2.face_at((4, 0, 3), FRONT)
        m2 = ae.measure_drawn_shape(s2, f2)
        assert m2["angle_deg"] == pytest.approx(27.5, abs=1e-3)


# =========================================================================== 5. Offscreen ShapeAngleBar widget & screenshot
class TestShapeAngleBarUI:
    def test_widget_sync_quick_buttons_apply_and_screenshot(self, qapp):
        applied_calls = []
        live_calls = []
        bar = ae.ShapeAngleBar(
            width=4.0,
            height=2.0,
            angle_deg=0.0,
            title="Edit Shape Size & Angle",
            subtitle="Drawn face shape · Building #1",
            on_apply=lambda vals: applied_calls.append(vals),
        )
        bar.valuesChanged.connect(lambda w, h, a: live_calls.append((w, h, a)))
        bar.show()
        qapp.processEvents()

        # Spinbox -> slider sync (including decimal angle)
        bar.angle_spin.setValue(33.5)
        assert bar.angle_slider.value() == 335

        # Slider -> spinbox sync
        bar.angle_slider.setValue(-180)
        assert bar.angle_spin.value() == pytest.approx(-18.0)

        # Quick angle buttons (0°, 15°, 30°, 45°, 60°, 90°)
        assert sorted(bar.quick_angle_buttons.keys()) == [0.0, 15.0, 30.0, 45.0, 60.0, 90.0]
        bar.quick_angle_buttons[45.0].click()
        assert bar.angle_spin.value() == pytest.approx(45.0)
        assert bar.angle_slider.value() == 450

        # Edit width/height & decimal angle, apply
        bar.width_spin.setValue(5.25)
        bar.height_spin.setValue(2.40)
        bar.angle_spin.setValue(33.5)
        bar.apply_btn.click()
        assert len(applied_calls) == 1
        assert applied_calls[0]["width"] == pytest.approx(5.25)
        assert applied_calls[0]["height"] == pytest.approx(2.40)
        assert applied_calls[0]["angle_deg"] == pytest.approx(33.5)
        assert len(live_calls) >= 3

        # Save offscreen screenshot for visual inspection
        out_dir = Path(r"C:\Users\User\.gemini\antigravity\brain\9753d534-91e9-4a80-bdf6-e9bbe31a7fd4")
        out_dir.mkdir(parents=True, exist_ok=True)
        shot_path = out_dir / "shape_angle_bar.png"
        bar.adjustSize()
        qapp.processEvents()
        pm = bar.grab()
        assert pm.save(str(shot_path))
        assert shot_path.exists() and shot_path.stat().st_size > 1000

        # Reset restores initial values
        bar.reset_btn.click()
        assert bar.values()["width"] == pytest.approx(4.0)
        assert bar.values()["height"] == pytest.approx(2.0)
        assert bar.values()["angle_deg"] == pytest.approx(0.0)
        bar.close()

    def test_add_context_action_and_open_bar_on_window(self, win):
        b = win.project.add_building(box(0, 0, 10, 5), 6.0, base_z=0.0)
        win.project.draw_on_face(b.id, (4, 0, 3), FRONT, WINDOW)
        win._after_model_change(select=[b.id])

        menu = QtWidgets.QMenu()
        hit = {"bid": b.id, "mid": None, "pos": np.array([4.0, 0.0, 3.0]), "normal": FRONT.copy()}
        act = ae.add_context_action(menu, win, hit=hit)
        assert act is not None
        assert "Size & Angle" in act.text()
        act.trigger()
        assert win._shape_angle_bar is not None
        assert win._shape_angle_bar.values()["width"] == pytest.approx(2.0, abs=1e-3)
        win._shape_angle_bar.width_spin.setValue(3.5)
        win._shape_angle_bar.angle_spin.setValue(22.5)
        win._shape_angle_bar.apply_btn.click()

        s = win.project.view_solid(b.id)
        f = s.face_at((4, 0, 3), FRONT)
        m = ae.measure_drawn_shape(s, f)
        assert m["width"] == pytest.approx(3.5, abs=1e-3)
        assert m["angle_deg"] == pytest.approx(22.5, abs=1e-3)
        win._close_shape_angle_bar()
