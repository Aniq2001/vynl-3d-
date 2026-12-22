"""A design kilometres from 0,0 is drawn as one at 0,0. The card's numbers are too coarse for coordinates that big: the
paint of a wall was lost to a plain block standing against it from about 1 km on, and outlines came out broken."""
import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import box

from test_erase_edges import win  # noqa: F401
from test_shared_wall_paint import ORANGE

from postterra_sketchmapper.roofs import RoofSpec

VIEWS = ((-90, 10, 15), (-60, 25, 25), (-120, 35, 40), (-80, 20, 70), (-105, 5, 40), (-45, 40, 110))  # turn, up, metres
FAR = (1000.0, 3900.0, 10000.0)


def house(win, off):  # noqa: F811
    """A painted house with a plain roof and a plain block against the inside of its wall, *off* metres from 0,0."""
    prj = win.project
    prj.remove_buildings([b.id for b in prj.buildings])
    x, y = off, off * .73
    a = prj.add_building(box(x, y, x + 14, y + 9), 3.2)
    b = prj.add_building(box(x + 4, y, x + 9, y + 6), 2.5)
    prj.set_roof(a.id, RoofSpec(kind="gable", overhang=.6))
    prj.set_surface_texture("walls", np.full((8, 8, 3), ORANGE, np.uint8), 1, 1, "Stone", building_ids=[a.id])
    win.show_outlines.setChecked(True)
    win._after_model_change(select=[])
    win._select_building(a.id)
    return a, b


def lines_of(win):  # noqa: F811
    return [win.outline_actor, win.highlight_actor]


def pictures(actors, off, near=.11, views=VIEWS):
    pl = pv.Plotter(off_screen=True, window_size=(700, 500))
    pl.set_background("black")
    pl.render_window.SetMultiSamples(0)
    out = []
    try:
        for a in actors:
            pl.renderer.AddActor(a)
        at = np.array([off + 6.5, off * .73, 1.5])
        for turn, up, dist in views:
            t, u = np.radians(turn), np.radians(up)
            eye = at + dist * np.array([np.cos(t) * np.cos(u), np.sin(t) * np.cos(u), np.sin(u)])
            pl.camera_position = [tuple(eye), tuple(at), (0, 0, 1)]
            pl.camera.view_angle = min(60.0, 1100 / dist)
            pl.camera.clipping_range = (near, dist * 2.5 + 60)
            pl.render()  # (a screenshot alone gives the last picture drawn)
            out.append(pl.screenshot(return_img=True).astype(int))
    finally:
        for a in actors:
            pl.renderer.RemoveActor(a)
        pl.close()
    return out


def differ(ones, others):
    """The largest share of a picture's drawn pixels that are clearly another colour in its twin."""
    return max(float((np.abs(a - b).max(2) > 60).sum() / max(1, (a.max(2) > 0).sum())) for a, b in zip(ones, others))


@pytest.mark.parametrize("lines", (False, True))
def test_a_house_far_away_is_drawn_as_one_at_the_centre(win, lines):  # noqa: F811
    def shot(off):
        house(win, off)
        return pictures(win.model_actors + (lines_of(win) if lines else []), off)

    centre = shot(0.0)
    assert all(((p[..., 0] - p[..., 2]) > 60).sum() > 500 for p in centre)  # the paint is there
    got = {off: round(differ(centre, shot(off)), 4) for off in FAR}
    assert max(got.values()) < .01, got


def test_also_while_a_building_is_dragged(win):  # noqa: F811
    from postterra_sketchmapper.ui.smooth_drag import GpuDragSession

    def shot(off):
        _a, b = house(win, off)
        win._select_building(b.id)
        c = b.polygon.centroid
        win.click_mode = "movebld"
        assert win._begin_item_drag({"bid": b.id, "mid": None, "pos": np.array([c.x, c.y, 0.0])})
        try:
            win._drag["_gpu_session"] = win._active_gpu_drag = sess = GpuDragSession(win, win._drag)
            assert sess.activate() and sess._proxy_actors
            return pictures([a for a in (*win.model_actors, *sess._proxy_actors) if a.GetVisibility()], off)
        finally:
            win.set_mode("select")

    assert differ(shot(0.0), shot(3900.0)) < .01


def test_also_when_its_surfaces_are_drawn_as_one(win, monkeypatch):  # noqa: F811
    from postterra_sketchmapper.ui import batch

    monkeypatch.setattr(batch, "MIN_ACTORS", 1)

    def shot(off):
        house(win, off)
        b = batch.MovingBatch(win.plotter.renderer)
        b.moving(win.model_actors)
        assert b.shown
        try:
            return pictures([m for m, _group in b._groups], off)
        finally:
            b.stopped()

    assert differ(shot(0.0), shot(3900.0)) < .01


@pytest.mark.parametrize("parallel", (True, False))
def test_the_paint_is_unmixed_in_a_picture_on_a_sheet(win, parallel):  # noqa: F811
    """Its edges are smoothed with several samples a pixel: a plain wall must lose in every one of them."""
    from postterra_sketchmapper.sheets import view3d
    from postterra_sketchmapper.sheets.model import ViewSpec

    def shot(off):
        house(win, off)
        to = np.array([off + 6.5, off * .73, 1.3])
        eye = to + (6.0, -28.0, 9.0)
        spec = ViewSpec("view3d", 100, options={
            "camera": {"position": list(map(float, eye)), "focal_point": list(map(float, to)), "up": [0, 0, 1.0],
                       "parallel": parallel, "parallel_scale": 4.0, "view_angle": 15.0},
            "projection": "parallel" if parallel else "perspective", "draw": "picture"})
        cam = view3d.camera_for(win.project, spec, None)
        v = cam.to_view([to + (x, 0, z) for x in (-2.2, 2.2) for z in (-1.0, 1.0)])
        img = view3d.render(win.project, spec, cam, (*v.min(0), *v.max(0)), (set(), set(), set()), None, 200.0)
        h, w = img.shape[:2]
        return img[h // 6:-h // 6, w // 6:-w // 6].reshape(-1, 3).astype(int)

    for off in (0.0, 3900.0):
        c = shot(off)  # the paint itself, lit or not, and not half of the plain wall behind it
        assert ((c[:, 0] - c[:, 2]) > .6 * np.maximum(c[:, 0], 1)).mean() > .999, (off, c.mean(0))


@pytest.mark.parametrize("off", (0.0, 3900.0))
def test_the_lines_of_the_selected_building_win_over_others_in_the_same_place(win, off):  # noqa: F811
    """The block stands on the bottom edge of the house's wall: selected, that part of it is blue, not half yellow."""
    _a, b = house(win, off)
    win._select_building(b.id)
    alone, both = (pictures([*win.model_actors, *lines], off, views=VIEWS[:5])
                   for lines in ([win.highlight_actor], lines_of(win)))
    for one, two in zip(alone, both):
        line = (one[..., 2] - one[..., 0]) > 60  # where the selected building's lines are when there are no others
        assert line.sum() > 50
        assert (np.abs(one - two).max(2)[line] < 40).mean() > .97
