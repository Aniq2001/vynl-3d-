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
from test_shared_wall_paint import BLUE, ORANGE, WALL, at, scene  # noqa: F401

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
        depth_order.place(wall, back, 30.0)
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
    assert shows_through(depth_order.PLAIN, away, near, far, tilt) < 0.1


def test_and_in_a_view_without_perspective(by_offset):
    assert shows_through(depth_order.PLAIN, 50.0, 0.1, 1000.0, parallel=True) < 0.1


def drawn(pl, objs):
    """Actors of the surfaces *objs* in the plotter *pl*, as the app draws them."""
    out = []
    for i, o in enumerate(objs):
        mesh = pv.PolyData.from_regular_faces(np.asarray(o.vertices, float), np.asarray(o.faces, np.int64).reshape(-1, 3))
        rgb = tuple(c / 255 for c in (ORANGE if o.image is not None else (160, 160, 160)))
        a = pl.add_mesh(mesh, color=rgb, ambient=1.0, diffuse=0.0, name=f"s{len(pl.actors)}_{i}")
        depth_order.place(a, o.back, o.reach)
        out.append(a)
    return out


@pytest.mark.parametrize("moving", ("block", "house"))
def test_a_building_drawn_on_its_own_while_it_moves_keeps_the_order(scene, moving):  # noqa: F811
    """Dragged or pushed, a building is worked out apart from the others: it must be as far back as with them."""
    win, house, block = scene  # noqa: F811
    prj = win.project
    ids = {b.id for b in prj.buildings}
    one = {"block": block.id, "house": house.id}[moving]
    pl = pv.Plotter(off_screen=True)
    try:
        bm = prj.building_mesh
        own = np.asarray(bm.building_ids) == one
        pushed = prj.preview_objects(one, bm.vertices, bm.faces[own], np.asarray(bm.kinds)[own])
        for alone in (prj._building_mesh_objects(hidden=ids - {one}), pushed):
            pl.clear_actors()
            assert alone and all(paint_seen(drawn(pl, prj._building_mesh_objects(hidden={one}) + alone), 0.1, 6))
    finally:
        pl.close()


def test_a_paint_also_used_far_away_is_still_seen_here(scene):  # noqa: F811
    win, house, _block = scene  # noqa: F811
    prj = win.project
    far = [prj.add_building(box(x, 0, x + 9, 9), 4.0) for x in (1500, 60)]
    for kind in ("walls", "roof"):
        prj.set_surface_texture(kind, np.full((8, 8, 3), ORANGE, np.uint8), 1, 1, "Orange", building_ids=[house.id, far[0].id])
    prj.set_surface_texture("walls", np.full((8, 8, 3), BLUE, np.uint8), 1, 1, "Blue", building_ids=[far[1].id])
    win._after_model_change()
    win.render_model()
    assert all(paint_seen(win.model_actors, 0.1))


def test_a_coloured_face_on_a_plain_wall_is_seen_in_a_design_with_no_paint(scene):  # noqa: F811
    win, _house, _block = scene  # noqa: F811
    plain_house(win)
    pl = pv.Plotter(off_screen=True)
    try:
        pts = np.array([at(x, 0, z) for x, z in ((6.2, 0.1), (12, 0.1), (12, 3.1), (8, 3.3), (6.2, 2.9))])
        face = pl.add_mesh(pv.PolyData.from_regular_faces(pts, [[0, 1, 2], [0, 2, 3], [0, 3, 4]]),
                           color=tuple(c / 255 for c in ORANGE), ambient=1.0, diffuse=0.0)
        assert all(paint_seen([*win.model_actors, face], 0.1))
    finally:
        pl.close()


@pytest.mark.parametrize("parallel", (True, False))
@pytest.mark.parametrize("turn", (15, 40, 65))
def test_a_picture_on_a_sheet_shows_the_paint_unmixed(scene, turn, parallel):  # noqa: F811
    """Its edges are smoothed with several samples a pixel: a plain wall must lose in every one of them."""
    from postterra_sketchmapper.sheets import view3d
    from postterra_sketchmapper.sheets.model import ViewSpec

    win, house, _block = scene  # noqa: F811
    prj = win.project
    prj.building_textures[house.id].pop("roof")  # the walls' paint is the last one: nearest
    a = -np.radians(turn) * 0.4
    eye, to = at(9 + 30 * np.sin(a), -30 * np.cos(a), 1.5 + 30 * np.sin(np.radians(turn)) * .05), at(9, 0, 1.5)
    spec = ViewSpec("view3d", 100, options={
        "camera": {"position": list(map(float, eye)), "focal_point": list(map(float, to)), "up": [0, 0, 1.0],
                   "parallel": parallel, "parallel_scale": 4.0, "view_angle": 15.0},
        "projection": "parallel" if parallel else "perspective", "draw": "picture"})
    cam = view3d.camera_for(prj, spec, None)
    v = cam.to_view([at(x, 0, z) for x in (7.5, 11.0) for z in (.4, 2.2)])
    img = view3d.render(prj, spec, cam, (*v.min(0), *v.max(0)), (set(), set(), set()), None, 200.0)
    h, w = img.shape[:2]
    inside = img[h // 6:-h // 6, w // 6:-w // 6].reshape(-1, 3).astype(int)
    assert unmixed(inside).mean() > 0.999


def test_far_from_the_origin_in_a_shallow_view_without_perspective(by_offset):
    """3.9 km from 0,0 and only 22 m from the near to the far end, as a sheet or a view with no ground can be."""
    off = np.array([3137.31, 2291.77, 0.0])

    def wall(x0, x1, high, cut, color):
        pts = np.array([at(x, 0, z) for x in (x0, x1) for z in (0, high)]) + off
        return pl.add_mesh(pv.PolyData.from_regular_faces(pts, np.array(cut)), color=color, lighting=False)

    pl = pv.Plotter(off_screen=True, window_size=(700, 540))
    pl.set_background("black")
    pl.render_window.SetMultiSamples(0)
    try:
        wall(0, 17.5, 7, ((0, 2, 3), (0, 3, 1)), "red")
        depth_order.place(wall(6.03, 12.11, 4, ((0, 2, 1), (2, 3, 1)), "blue"), 1, 3150.0)
        pl.enable_parallel_projection()
        for turn in (33, 45, 47, 49, 61):
            a = np.radians(turn)
            eye, to = np.array(at(9 + 20 * np.sin(a), -20 * np.cos(a), 3.6)) + off, np.array(at(9, 0, 2)) + off
            pl.camera_position = [eye, to, (0, 0, 1)]
            pl.camera.parallel_scale, pl.camera.clipping_range = 20 * np.tan(np.radians(15)), (10.0, 32.0)
            pl.render()
            im = pl.screenshot(return_img=True).astype(int)
            plain = int((im[..., 2] > 25).sum())
            assert (im[..., 0] > 200).sum() > 1000 and plain <= 3, (turn, plain)  # (3: on the walls' own outline)
    finally:
        pl.close()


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


def unmixed(c):
    """Which of the (k, 3) colours are the orange paint itself, lit or not, and not half of what is behind it."""
    return (c[:, 0] - c[:, 2]) > 0.6 * np.maximum(c[:, 0], 1)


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
            yield unmixed(np.array(got)).all()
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
    """(If a new VTK words its program differently nothing would be drawn back at all: this and the paint tests tell.)"""
    said, was = vtkStringOutputWindow(), vtkOutputWindow.GetInstance()
    vtkOutputWindow.SetInstance(said)
    try:
        for how in ({}, {"show_edges": True}, {"smooth_shading": True}, {"pbr": True, "metallic": .5}):
            assert 0.002 < shows_through(depth_order.PLAIN, 50.0, 0.1, 1000.0, **how) < 0.1, how
    finally:
        vtkOutputWindow.SetInstance(was)
    assert not (said.GetOutput() or "").strip()


def test_surfaces_drawn_as_one_keep_how_far_back_they_are(by_offset):
    """While the camera moves plain walls are one, a photo on the ground is not one of them, and each keeps its own."""
    from postterra_sketchmapper.ui import batch

    pl = pv.Plotter(off_screen=True)
    try:
        for i in range(6):
            pl.add_mesh(pv.Plane(center=(2 * i, 0, 0)), color="white", name=str(i))
        acts = [pl.actors[str(i)] for i in range(6)]
        for a in acts[:3]:
            depth_order.place(a, depth_order.PLAIN, 300.0)
        for a in acts[3:]:
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 8.0)
        kinds = {tuple(depth_order.offset(a)) for a in acts}
        assert len(kinds) == 2 and len({batch._look(a) for a in acts}) == 2
        batch.MIN_ACTORS, was = 1, batch.MIN_ACTORS
        try:
            b = batch.MovingBatch(pl.renderer)
            b.moving(acts)
            assert {tuple(depth_order.offset(m)) for m, _group in b._groups} == kinds
            b.stopped()
        finally:
            batch.MIN_ACTORS = was
    finally:
        pl.close()
