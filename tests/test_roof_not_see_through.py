"""An unpainted roof hides the painted walls under it from far away too (the owner's video of 22 December: a red roof
over stone walls, seen from 40 m the walls, the windows and the air conditioner showed through it). The plain roof was
drawn "a hair" behind the paint, and that hair was half a metre and more from afar (depth_order.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from test_erase_edges import win  # noqa: F401
from test_shared_wall_paint import ORANGE

import pyvista as pv


@pytest.fixture
def actors(win):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 14, 9), 5.0)
    win._after_model_change()
    prj.set_surface_texture("walls", np.full((8, 8, 3), ORANGE, np.uint8), 1, 1, "Stone", building_ids=[b.id])
    win.render_model()
    return win.model_actors


@pytest.mark.parametrize("dist, near", [(15, .5), (40, .5), (80, .5), (40, .05), (80, .05)])
def test_walls_do_not_show_through_a_plain_roof(actors, dist, near):
    """The far wall is a hand's breadth behind these places on the roof."""
    pl = pv.Plotter(off_screen=True, window_size=(900, 700))
    pl.set_background("black")
    try:
        for a in actors:
            pl.renderer.AddActor(a)
        pl.camera_position = [(7, 4.5 - dist * .75, 5 + dist * .66), (7, 4.5, 5), (0, 0, 1)]
        pl.camera.clipping_range = (near, 600.0)
        pl.render()
        im = pl.screenshot(return_img=True).astype(int)
        seen = []
        for x in np.linspace(1, 13, 25):
            pl.renderer.SetWorldPoint(x, 8.8, 5.0, 1.0)
            pl.renderer.WorldToDisplay()
            u, v, _ = pl.renderer.GetDisplayPoint()
            seen.append(im[699 - int(v), int(u)])
    finally:
        for a in actors:
            pl.renderer.RemoveActor(a)
        pl.close()
    seen = np.array(seen)
    assert seen.max(axis=1).min() > 60  # the roof is there
    assert not (seen[:, 0] - seen[:, 2] > 60).any()  # and no wall through it


def _offset(actor):
    from vtkmodules.vtkCommonCore import reference

    f, u = reference(0.0), reference(0.0)
    actor.GetMapper().GetRelativeCoincidentTopologyLineOffsetParameters(f, u)
    return float(f), float(u)


@pytest.mark.parametrize("dist", [40, 110, 250])
def test_the_wall_edges_under_a_roof_do_not_show_on_it(win, dist):  # noqa: F811
    """"fix the thin outline on the roof too": from far the outline of the wall tops was drawn over the roof."""
    from postterra_sketchmapper.roofs import RoofSpec

    prj = win.project
    b = prj.add_building(box(0, 0, 14, 9), 3.2)
    prj.set_roof(b.id, RoofSpec(kind="gable", overhang=.6))
    win.show_outlines.setChecked(True)
    win._after_model_change()
    win._set_selection({b.id}, set())  # the blue lines of a selected building too
    win._render_outlines_now()
    lines = [win.outline_actor, win.highlight_actor]
    assert all(a is not None for a in lines)
    pl = pv.Plotter(off_screen=True, window_size=(900, 700))
    pl.set_background("black")
    try:
        for a in [*win.model_actors, *lines]:
            pl.renderer.AddActor(a)
        pl.camera_position = [(7 - dist * .45, 4.5 - dist * .5, 3 + dist * .74), (7, 4.5, 4), (0, 0, 1)]
        pl.camera.view_angle = 1300 / dist  # the house as large from everywhere
        pl.camera.clipping_range = (.46, 600.0)
        ims = []
        for on in (True, False):
            for a in lines:
                a.SetVisibility(on)
            pl.render()
            ims.append(pl.screenshot(return_img=True).astype(int))
        drawn = np.abs(ims[0] - ims[1]).max(axis=2) > 18

        def at(p):
            pl.renderer.SetWorldPoint(*p, 1.0)
            pl.renderer.WorldToDisplay()
            u, v, _ = pl.renderer.GetDisplayPoint()
            return drawn[699 - int(v) - 2:699 - int(v) + 3, int(u) - 2:int(u) + 3].any()

        assert drawn.sum() > 1000  # the outline is there
        hidden = [(x, 0.0, 3.2) for x in np.linspace(1, 13, 25)]  # the top of the near wall, under the eaves
        assert not any(at(p) for p in hidden)
    finally:
        for a in [*win.model_actors, *lines]:
            a.SetVisibility(True)
            pl.renderer.RemoveActor(a)
        pl.close()


def test_every_kind_of_edge_is_drawn_as_near_its_face(win):  # noqa: F811
    """The edges of 3D models, the thick outer edges and the dashed ones, as a building's own."""
    from test_model_texture import _add_model, _unit_box_part

    from postterra_sketchmapper import depth_order, edge_looks

    _add_model(win.project, "Crate", [_unit_box_part(0.0)])
    win._after_model_change()
    win.set_face_style("hidden")
    want = (0.0, depth_order.LINE_BACK)
    assert _offset(win.plotter.actors["style_edges"]) == want
    V = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 1)], float)
    F = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
    assert _offset(edge_looks.OutlineActor(edge_looks.OuterEdges(V, F), (0, 0, 0), 3.0).actor) == want
    win._tag_dash_edges = [("Dashed", (V[:1], V[1:2]), (0, 0, 0))]
    win._make_tag_dashes()
    assert _offset(win.plotter.actors["tag_dashes"]) == want
