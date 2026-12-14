"""A building's lines (its outline, and the blue highlight when it is selected) lie on its edges, 1:1, with no gap
(owner's feedback of 14 Dec: the blue line sat above the roof edge). A plain building's lines were drawn 8 cm above
its roof and base, a shaped building's 2 cm out from its faces; the 3D view draws a line in front of a face it lies
on anyway (vtkMapper's coincident topology: lines are pulled 4 units nearer)."""
import numpy as np
import pytest
from shapely.geometry import box


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


def _on_edges(points, corners_xy, z_levels):
    """Every point is a corner of the footprint at one of the heights (or on a corner line between them)."""
    for p in np.asarray(points, float):
        assert min(np.hypot(*(np.asarray(corners_xy) - p[:2]).T)) < 1e-9, p
        assert min(z_levels) - 1e-9 <= p[2] <= max(z_levels) + 1e-9, p


def test_a_plain_buildings_lines_are_on_its_edges(win):
    b = win.project.add_building(box(0, 0, 6, 4), 3.0)
    lines = win._outline_polylines([b])
    pts = np.vstack(lines)
    _on_edges(pts, [(0, 0), (6, 0), (6, 4), (0, 4)], (b.base_z, b.roof_z))
    assert set(np.round(pts[:, 2], 9)) == {round(b.base_z, 9), round(b.roof_z, 9)}  # rings at the roof and base


def test_the_selection_highlight_is_on_the_edges(win):
    b = win.project.add_building(box(0, 0, 6, 4), 3.0)
    win._after_model_change()
    win._select_building(b.id)
    pts = np.asarray(win.plotter.actors["highlight"].GetMapper().GetInput().GetPoints().GetData())
    _on_edges(pts, [(0, 0), (6, 0), (6, 4), (0, 4)], (b.base_z, b.roof_z))
    assert pts[:, 2].max() == pytest.approx(b.roof_z)


def test_a_shaped_buildings_lines_are_on_its_edges(win):
    b = win.project.add_building(box(0, 0, 6, 4), 3.0)
    win.project.split_face(b.id, (3.0, 0.0, 1.5), (0.0, -1.0, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, 3.0))  # a line drawn
    b = win.project.building(b.id)
    assert win._live_solid(b) is not None
    pts = np.vstack(win._outline_polylines([b]))
    verts = win._live_solid(b).vertices
    gap = max(float(np.min(np.linalg.norm(verts - p, axis=1))) for p in pts)
    assert gap < 1e-9
