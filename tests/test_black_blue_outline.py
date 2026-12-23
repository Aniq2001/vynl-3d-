"""Black unselected outlines and blue selected outlines across themes, buildings, roofs, flat faces and 3D models."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from PySide6 import QtGui
from shapely.geometry import box
from vtkmodules.vtkCommonCore import reference

from postterra_sketchmapper import depth_order
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import theme
from postterra_sketchmapper.ui.sketchtools import SketchTools


def _hex_rgb_f(hex_colour: str) -> tuple[float, float, float]:
    c = QtGui.QColor(hex_colour)
    return (c.redF(), c.greenF(), c.blueF())


def _is_blue_rgb_f(rgb: tuple[float, float, float]) -> bool:
    r, g, b = rgb
    return b > r and b > g and b >= 0.5


def _line_offset_units(actor) -> float:
    f, u = reference(0.0), reference(0.0)
    actor.GetMapper().GetRelativeCoincidentTopologyLineOffsetParameters(f, u)
    return float(u)


def test_view_styles_have_black_outline_and_blue_highlight():
    for name in ("light", "dark", "contrast"):
        vs = theme.VIEW_STYLES[name]
        assert vs.outline == "#000000", (name, vs.outline)
        rgb = _hex_rgb_f(vs.highlight)
        assert _is_blue_rgb_f(rgb), (name, vs.highlight, rgb)


def test_edge_colour_hex_is_black_for_unselected_and_hidden_modes():
    for style in ("textured", "shaded", "mono", "xray", "hidden"):
        for theme_name in ("light", "dark", "contrast"):
            vs = theme.view_style(theme_name)
            colour = SketchTools._edge_colour_hex(SimpleNamespace(face_style=style, theme_name=theme_name), vs.outline)
            assert colour == "#000000", (style, theme_name, colour)

    assert SketchTools._edge_colour_hex(SimpleNamespace(face_style="wire", theme_name="light"), "#000000") == "#000000"
    assert SketchTools._edge_colour_hex(SimpleNamespace(face_style="wire", theme_name="dark"), "#000000") == "#e6e8eb"
    assert SketchTools._edge_colour_hex(SimpleNamespace(face_style="wire", theme_name="contrast"), "#000000") == "#e6e8eb"


def test_saved_lines_mesh_defaults_to_black_when_color_missing():
    from postterra_sketchmapper.gui import saved_lines_mesh

    ln = SimpleNamespace(points=np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]), color=None, closed=False)
    mesh = saved_lines_mesh([ln], theme="dark")
    assert np.array_equal(mesh.cell_data["rgb"], np.array([[0, 0, 0]], dtype=np.uint8))


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def _apply_theme(win, name: str) -> None:
    win.apply_ui_theme(theme.contrast_theme() if name == "contrast" else ap.preset(name))


def _outline_rgb_array(win) -> np.ndarray:
    assert win.outline_actor is not None
    mapper = win.outline_actor.GetMapper()
    mapper.Update()
    mesh = pv.wrap(mapper.GetInput())
    return np.asarray(mesh["rgb"])


@pytest.mark.parametrize("theme_name", ["dark", "light", "contrast"])
def test_building_outline_is_black_when_unselected_and_blue_when_selected(win, theme_name):
    _apply_theme(win, theme_name)
    win.new_h.setValue(6.0)
    win._create_building(box(0, 0, 10, 6))
    bid = win.project.buildings[0].id

    # Deselect: outline is black (0, 0, 0) and no highlight actor exists
    win._set_selection(set(), set())
    rgb = _outline_rgb_array(win)
    assert len(rgb) > 0
    assert (rgb == (0, 0, 0)).all(), (theme_name, np.unique(rgb, axis=0))
    assert win.highlight_actor is None

    # Select building: blue highlight actor appears on top of black outline
    win._set_selection({bid}, set())
    assert win.highlight_actor is not None
    hl_rgb = tuple(win.highlight_actor.GetProperty().GetColor())
    assert hl_rgb == pytest.approx(_hex_rgb_f(win.view_style.highlight), abs=1e-3)
    assert _is_blue_rgb_f(hl_rgb)
    assert _line_offset_units(win.highlight_actor) < _line_offset_units(win.outline_actor)

    # Deselect again: returns to black outline only
    win._set_selection(set(), set())
    assert win.highlight_actor is None
    rgb_after = _outline_rgb_array(win)
    assert (rgb_after == (0, 0, 0)).all()


def test_selected_roof_renders_blue_highlight_on_dark_theme(win):
    _apply_theme(win, "dark")
    win.new_h.setValue(6.0)
    win._create_building(box(0, 0, 10, 6))
    bid = win.project.buildings[0].id
    win.project.set_roof(bid, RoofSpec(kind="gable"))
    win._after_model_change()

    win._set_selection(set(), set())
    assert win.highlight_actor is None
    assert (_outline_rgb_array(win) == (0, 0, 0)).all()

    assert win.select_roof(bid)
    assert win.highlight_actor is not None
    hl_rgb = tuple(win.highlight_actor.GetProperty().GetColor())
    assert hl_rgb == pytest.approx(_hex_rgb_f(win.view_style.highlight), abs=1e-3)
    assert _is_blue_rgb_f(hl_rgb)


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_drawn_flat_face_is_black_when_unselected_and_blue_when_selected(win, theme_name):
    _apply_theme(win, theme_name)
    win.new_h.setValue(0.0)  # creates a drawn flat face model
    win._create_building(box(0, 0, 8, 5))
    assert len(win.project.models) == 1
    mid = win.project.models[0].id

    # Unselected: style_edges is black and no model_highlight exists
    win._set_selection(set(), set())
    style_actor = win.plotter.actors.get("style_edges")
    assert style_actor is not None
    assert tuple(style_actor.GetProperty().GetColor()) == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)
    assert "model_highlight" not in win.plotter.actors

    # Selected: model_highlight renders in blue and sits nearer than style_edges
    win._set_selection(set(), {mid})
    mh = win.plotter.actors.get("model_highlight")
    assert mh is not None
    mh_rgb = tuple(mh.GetProperty().GetColor())
    assert mh_rgb == pytest.approx(_hex_rgb_f(win.view_style.highlight), abs=1e-3)
    assert _is_blue_rgb_f(mh_rgb)
    assert _line_offset_units(mh) == pytest.approx(depth_order.LINE_BACK - depth_order.CHOSEN, abs=1e-6)
    assert _line_offset_units(mh) < _line_offset_units(style_actor)

    # Deselected: model_highlight removed, black style_edges remains
    win._set_selection(set(), set())
    assert "model_highlight" not in win.plotter.actors
    assert tuple(win.plotter.actors["style_edges"].GetProperty().GetColor()) == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)


def _add_box_model(prj) -> ModelObject:
    v = np.array([
        [0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
        [0, 0, 2], [2, 0, 2], [2, 2, 2], [0, 2, 2],
    ], dtype=float)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int64)
    mid = max((m.id for m in prj.models), default=0) + 1
    m = ModelObject(
        id=mid,
        name="Cube",
        parts=[MeshPart(vertices=v, faces=f, color=(255, 255, 255))],
        matrix=np.eye(4),
        source="test",
    )
    prj.models.append(m)
    return m


def test_3d_model_outline_is_black_unselected_blue_selected_and_follows_theme_switch(win):
    _apply_theme(win, "dark")
    m = _add_box_model(win.project)
    win.set_face_style("hidden")
    win.render_model()

    # Unselected 3D model in Hidden Line mode: black edges, no highlight
    win._set_selection(set(), set())
    style_actor = win.plotter.actors.get("style_edges")
    assert style_actor is not None
    assert tuple(style_actor.GetProperty().GetColor()) == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)
    assert "model_highlight" not in win.plotter.actors

    # Select 3D model in Dark theme: blue highlight (#378ADD)
    win._set_selection(set(), {m.id})
    mh = win.plotter.actors.get("model_highlight")
    assert mh is not None
    assert tuple(mh.GetProperty().GetColor()) == pytest.approx(_hex_rgb_f(theme.VIEW_STYLES["dark"].highlight), abs=1e-3)
    assert _is_blue_rgb_f(tuple(mh.GetProperty().GetColor()))

    # Switch to Light theme while selected: highlight updates to Light theme blue (#185FA5), edges stay black
    _apply_theme(win, "light")
    mh_light = win.plotter.actors.get("model_highlight")
    assert mh_light is not None
    assert tuple(mh_light.GetProperty().GetColor()) == pytest.approx(
        _hex_rgb_f(theme.VIEW_STYLES["light"].highlight), abs=1e-3
    )
    assert tuple(win.plotter.actors["style_edges"].GetProperty().GetColor()) == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)

    # Deselect: highlight disappears
    win._set_selection(set(), set())
    assert "model_highlight" not in win.plotter.actors
