"""A window or door on a wall behind the roof stays hidden from every angle (the owner's video of 22 December: the far
windows of a house were drawn over its red roof, and came and went as the view turned). Plain walls and roofs are drawn
a little further back than a painted wall in the same place (depth_order.py): that must be millimetres, not metres."""
import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import box
from vtkmodules.vtkCommonCore import vtkOutputWindow, vtkStringOutputWindow
from vtkmodules.vtkRenderingCore import vtkMapper

from test_erase_edges import win  # noqa: F401
from test_shared_wall_paint import WALL, at, orange, scene  # noqa: F401

from postterra_sketchmapper import depth_order

RED = (1.0, 0.0, 0.0)
FAR_OFF = ((20.0, 0.01, 1000.0), (50.0, 0.1, 1000.0), (100.0, 0.5, 500.0))  # metres away, near and far clipping


@pytest.fixture
def by_offset():
    was = vtkMapper.GetResolveCoincidentTopology()
    vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()  # as the app's view has it
    yield
    vtkMapper.SetResolveCoincidentTopology(was)


def shows_through(back, away, near, far, tilt=0.0, parallel=False, **how):
    """How many metres behind a surface drawn *back* steps back a thing can be and still be seen in front of it."""
    pl = pv.Plotter(off_screen=True, window_size=(120, 90))
    pl.set_background("black")
    try:
        wall = pl.add_mesh(pv.Plane(i_size=60, j_size=60), color="white", lighting=False, **how)
        depth_order.place(wall, back)
        thing = pl.add_mesh(pv.Plane(i_size=400, j_size=400), color="red", lighting=False)
        t = np.radians(tilt)
        pl.camera.position, pl.camera.focal_point = (0, -away * np.sin(t), away * np.cos(t)), (0, 0, 0)
        pl.camera.up = (0, 1, 0)
        if parallel:
            pl.enable_parallel_projection()
            pl.camera.parallel_scale = away / 3

        def seen(m):
            thing.position = (0, 0, -m)
            pl.camera.clipping_range = (near, far)
            pl.render()  # (a screenshot alone gives the last picture drawn)
            r, g, _b = pl.screenshot(return_img=True)[45, 60].astype(int)
            return r > 100 and g < 100

        lo, hi = 0.0, 10.0
        for _ in range(14):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if seen(mid) else (lo, mid)
        return hi
    finally:
        pl.close()


@pytest.mark.parametrize("away, near, far", FAR_OFF)
@pytest.mark.parametrize("tilt", (0.0, 60.0))
def test_a_plain_wall_is_drawn_back_by_millimetres_from_any_distance(by_offset, away, near, far, tilt):
    assert shows_through(depth_order.PAINTS, away, near, far, tilt) < 0.1


def test_and_in_a_view_without_perspective(by_offset):
    assert shows_through(depth_order.PAINTS, 50.0, 0.1, 1000.0, parallel=True) < 0.1


def test_a_house_with_no_paint_is_not_drawn_back_at_all(scene):  # noqa: F811
    """Nothing is in the same place as its walls in another look, so nothing can flicker; and each paint is one step."""
    win, house, block = scene  # noqa: F811
    prj = win.project
    assert {o.back for o in prj._building_mesh_objects()} == {0, 1, 2}  # orange walls, orange roof, plain
    for i, rgb in enumerate(((40, 70, 220), (40, 160, 60)), 2):
        prj.set_surface_texture("walls", np.full((8, 8, 3), rgb, np.uint8), 1, 1, f"P{i}",
                                building_ids=[prj.add_building(box(40 * i, 0, 40 * i + 5, 5), 3.0).id])
    win._after_model_change()
    backs = [o.back for o in prj._building_mesh_objects()]
    assert max(backs) == depth_order.plain_back(len(set(backs)) - 1) > 1
    assert [depth_order.plain_back(n) for n in (0, 1, 3, 4, 9)] == [0, 1, 3, 4, 4]
    plain_house(win)
    for b in prj.buildings:
        prj.building_textures.pop(b.id, None)
    win._after_model_change()
    win.render_model()
    assert {o.back for o in prj._building_mesh_objects()} == {0}
    assert all(depth_order.offset(a) == [0.0, 0.0] for a in win.model_actors)


def far_window_pixels(actors, near, extra=()):
    """How much of a red window on the far wall is drawn, over all the views where the roof is in front of it."""
    glass = pv.Plane(center=at(9, 10.05, 5.6), direction=(at(0, 1, 0)[0] - at(0, 0, 0)[0], at(0, 1, 0)[1] - at(0, 0, 0)[1], 0),
                     i_size=1.2, j_size=1.4)
    pl = pv.Plotter(off_screen=True, window_size=(600, 450))
    pl.set_background("black")
    got = 0
    try:
        for a in (*actors, *extra):
            pl.renderer.AddActor(a)
        pl.add_mesh(glass, color=RED, lighting=False)
        for i in range(12):
            turn, high = -0.9 + 0.15 * i, (14.0, 22.0, 34.0)[i % 3]
            pl.camera_position = [at(9 + 40 * np.sin(turn), 5 - 40 * np.cos(turn), high + 7), at(9, 5, 6), (0, 0, 1)]
            pl.camera.clipping_range = (near, 1000.0)
            pl.render()
            im = pl.screenshot(return_img=True).astype(int)
            got += int(((im[..., 0] > 200) & (im[..., 1] < 40) & (im[..., 2] < 40)).sum())
    finally:
        for a in (*actors, *extra):
            pl.renderer.RemoveActor(a)
        pl.close()
    return got


def plain_house(win):  # noqa: F811
    for b in win.project.buildings:
        win.project.building_textures.pop(b.id, None)
    win._after_model_change()
    win.render_model()


def many_paints(win):  # noqa: F811
    """The house plain again, in a design with so many paints that its roof is as far back as it can be."""
    plain_house(win)
    for i in range(5):
        b = win.project.add_building(box(300 + 9 * i, 0, 305 + 9 * i, 5), 3.0)
        win.project.set_surface_texture("walls", np.full((8, 8, 3), 40 * i, np.uint8), 1, 1, f"P{i}", building_ids=[b.id])
    win._after_model_change()
    win.render_model()
    assert depth_order.PAINTS in {depth_order.kind(a) for a in win.model_actors}


@pytest.mark.parametrize("house", (plain_house, many_paints))
@pytest.mark.parametrize("near", (1.0, 0.1, 0.02))
def test_a_window_on_the_far_wall_is_not_seen_through_the_roof(scene, near, house):  # noqa: F811
    win, _house, _block = scene  # noqa: F811
    house(win)
    assert all(a.GetVisibility() for a in win.model_actors)
    assert far_window_pixels(win.model_actors, near) == 0


def test_nor_while_the_camera_moves(scene, monkeypatch):  # noqa: F811
    from postterra_sketchmapper.ui import batch

    win, _house, _block = scene  # noqa: F811
    many_paints(win)
    monkeypatch.setattr(batch, "MIN_ACTORS", 1)
    b = batch.MovingBatch(win.plotter.renderer)
    b.moving(win.model_actors)
    assert b.shown
    try:
        assert far_window_pixels([m for m, _group in b._groups], 0.05) == 0
    finally:
        b.stopped()


def paint_seen(actors, near, n=10):
    """Whether the paint is seen all over the shared wall in each of *n* views near and far."""
    pl = pv.Plotter(off_screen=True, window_size=(700, 540))
    pl.set_background("black")
    pl.render_window.SetMultiSamples(0)
    try:
        for a in actors:
            pl.renderer.AddActor(a)
        for i in range(n):
            far = (1.0, 2.5, 6.0)[i % 3]  # through the open corner of the block, from further and further away
            eye = np.array([-3 * np.sin(i * .37), -14 - 6 * np.cos(i * .23), 2.6]) - (9, 0, 1.5)
            pl.camera_position = [at(*(np.array([9, 0, 1.5]) + far * eye)), at(9, 0, 1.5), (0, 0, 1)]
            pl.camera.clipping_range = (near, 1200.0)
            pl.render()
            im = pl.screenshot(return_img=True).astype(int)
            got = []
            for p in WALL:
                pl.renderer.SetWorldPoint(*p, 1.0)
                pl.renderer.WorldToDisplay()
                x, y, _ = pl.renderer.GetDisplayPoint()
                got.append(im[539 - int(y), int(x)])
            yield orange(np.array(got)).all()
    finally:
        for a in actors:
            pl.renderer.RemoveActor(a)
        pl.close()


@pytest.mark.parametrize("near", (1.0, 0.1, 0.02))
def test_the_paint_is_still_what_is_seen_near_and_far(scene, near):  # noqa: F811
    win, _house, _block = scene  # noqa: F811
    assert all(paint_seen(win.model_actors, near))


def test_with_sun_shadows_or_fog_both_still_hold(scene):  # noqa: F811
    """Then all surfaces share one program on the card (view_shade.py): what a surface had of its own is not used."""
    from postterra_sketchmapper.view_shade import ViewShade

    win, _house, _block = scene  # noqa: F811

    def one_program(actors):
        shade = ViewShade(win.plotter.render_window)
        shade.set_fog(500.0, 5000.0, (1, 1, 1))
        for a in actors:
            a.SetShaderProperty(shade._prop)
        return shade

    own = [(a, a.GetShaderProperty()) for a in win.model_actors]
    shade = one_program(win.model_actors)
    try:
        assert all(paint_seen(win.model_actors, 0.1, 6))
        many_paints(win)
        shade.sync()
        for a in win.model_actors:
            a.SetShaderProperty(shade._prop)
        assert far_window_pixels(win.model_actors, 0.1) == 0
    finally:
        shade.off()
        for a, prop in own:
            a.SetShaderProperty(prop)


def test_every_kind_of_surface_takes_it_without_a_word_from_the_card(by_offset):
    said, was = vtkStringOutputWindow(), vtkOutputWindow.GetInstance()
    vtkOutputWindow.SetInstance(said)
    try:
        for how in ({}, {"show_edges": True}, {"opacity": 0.5}, {"smooth_shading": True}, {"pbr": True, "metallic": .5}):
            assert shows_through(depth_order.PAINTS, 50.0, 0.1, 1000.0, **how) < (10.1 if "opacity" in how else 0.1), how
    finally:
        vtkOutputWindow.SetInstance(was)
    assert not (said.GetOutput() or "").strip()


def test_surfaces_drawn_as_one_keep_how_far_back_they_are(by_offset):
    """Plain walls near and far from 0,0 are one while the camera moves; a photo on the ground keeps its own offset."""
    from postterra_sketchmapper.ui import batch

    def surface(x):
        pl.add_mesh(pv.Plane(center=(x, 0, 0)), color="white", name=str(x))
        return pl.actors[str(x)]

    pl = pv.Plotter(off_screen=True)
    try:
        near, far, photo = surface(0), surface(3000), surface(7)
        depth_order.place(near, 4)
        depth_order.place(far, 4)
        photo.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 8.0)
        assert batch._look(near) == batch._look(far) != batch._look(photo)
        whole = surface(1500)
        depth_order.like(whole, near)
        assert depth_order.kind(whole) == 4 and depth_order.offset(whole)[0] > depth_order.offset(near)[0]
        depth_order.like(whole, photo)
        assert depth_order.offset(whole) == [2.0, 8.0]
        depth_order.place(near, 0)
        assert depth_order.offset(near) == [0.0, 0.0]
    finally:
        pl.close()
