"""Two walls in the same place never flicker (the owner's video of 19 December: a plain block drawn against an orange
house and opened with the Eraser; the wall they share was a speckle of orange and grey that changed as the camera
moved). The paint is what is seen, and what is seen is what a click finds (depth_order.py)."""
import numpy as np
import pytest
import pyvista as pv
from shapely import affinity
from shapely.geometry import box

from test_erase_edges import aim, px, win  # noqa: F401

from postterra_sketchmapper import depth_order

A, AT = np.radians(33.7), np.array([3.137, 8.291])  # the house stands at an angle: square to the axes hides the fault
ORANGE, BLUE = (235, 135, 45), (40, 70, 220)


def turned(g):
    return affinity.translate(affinity.rotate(g, 33.7, origin=(0, 0)), *AT)


def at(x, y, z):
    return (x * np.cos(A) - y * np.sin(A) + AT[0], x * np.sin(A) + y * np.cos(A) + AT[1], z)


def paint(prj, bid, rgb, name):
    for kind in ("walls", "roof"):
        prj.set_surface_texture(kind, np.full((8, 8, 3), rgb, np.uint8), 1, 1, name, building_ids=[bid])


@pytest.fixture
def scene(win):  # noqa: F811
    prj = win.project
    house = prj.add_building(turned(box(0, 0, 17.5, 10)), 7.0)
    block = prj.add_building(turned(box(6.03, -6, 12.11, 0)), 4.0)
    win._after_model_change()
    paint(prj, house.id, ORANGE, "Orange")
    aim(win, at(-2, -16, 9), at(9, -3, 1.5))
    win.set_mode("eraser")
    assert win.click_at(*px(win, at(6.03, -6, 2)))  # the block's near corner goes with its two walls
    assert prj.building(block.id).exploded
    win._after_model_change()
    win.render_model()
    return win, house, block


def views(actors, points, n=16):
    """The (k, 3) colours drawn at *points* in each of *n* views from outside the open block."""
    pl = pv.Plotter(off_screen=True, window_size=(700, 540))
    pl.set_background("black")
    try:
        for a in actors:
            pl.renderer.AddActor(a)
        for i in range(n):
            cam = at(-3 * np.sin(i * .37), -14 - 6 * np.cos(i * .23), 2.6 + .9 * np.sin(i * .51))  # below its roof
            pl.camera_position = [cam, at(9, -2, 1.5), (0, 0, 1)]
            pl.camera.clipping_range = (1.0, 120.0)
            pl.render()
            im = pl.screenshot(return_img=True).astype(int)
            got = []
            for p in points:
                pl.renderer.SetWorldPoint(*p, 1.0)
                pl.renderer.WorldToDisplay()
                x, y, _ = pl.renderer.GetDisplayPoint()
                assert 0 < x < 699 and 0 < y < 539
                got.append(im[539 - int(y), int(x)])
            yield np.array(got)
    finally:
        for a in actors:
            pl.renderer.RemoveActor(a)
        pl.close()


WALL = [at(x, 0, z) for x in np.linspace(7, 11, 24) for z in np.linspace(.4, 2.4, 14)]


def orange(c):
    return (c[:, 0] - c[:, 2]) > 30


def test_the_painted_wall_is_seen_steadily_from_every_side(scene):
    win, _house, _block = scene  # noqa: F811
    assert all(orange(c).all() for c in views(win.model_actors, WALL))


def test_without_the_order_the_two_walls_flicker(scene):
    """The fault itself, so the test above is known to see it."""
    win, _house, _block = scene  # noqa: F811
    for a in win.model_actors:
        depth_order.place(a, 0)
    assert any(not orange(c).all() for c in views(win.model_actors, WALL))


def test_the_copy_drawn_while_the_camera_moves_keeps_the_order(scene, monkeypatch):
    from postterra_sketchmapper.ui import batch

    win, _house, _block = scene  # noqa: F811
    monkeypatch.setattr(batch, "MIN_ACTORS", 1)
    b = batch.MovingBatch(win.plotter.renderer)
    b.moving(win.model_actors)
    assert b.shown
    merged = [m for m, _group in b._groups]
    assert all(orange(c).all() for c in views(merged, WALL, 8))
    b.stopped()


def test_of_two_paints_the_later_one_is_seen_and_the_order_goes_when_the_paint_does(scene):
    win, _house, block = scene  # noqa: F811
    prj = win.project
    paint(prj, block.id, BLUE, "Blue")
    win.render_model()
    assert all((c[:, 2] > c[:, 0] + 30).all() for c in views(win.model_actors, WALL, 8))
    win.undo()
    win.undo()
    win.render_model()
    assert all(orange(c).all() for c in views(win.model_actors, WALL, 8))


def test_a_plain_floor_still_hides_the_ground_under_it(scene):
    win, _house, _block = scene  # noqa: F811
    win.render_ground()
    win.show_ground.setChecked(True)  # off at the start
    ground = win.plotter.actors["ground"]
    ground.prop.color = "red"
    floor = [at(x, y, 0) for x in np.linspace(7, 11, 12) for y in np.linspace(-5, -1.5, 8)]
    for c in views([*win.model_actors, ground], floor, 8):
        assert (np.ptp(c, axis=1) < 30).all()  # grey, no red through it


def test_a_click_finds_the_wall_that_is_seen(scene):
    win, house, _block = scene  # noqa: F811
    aim(win, at(-2, -16, 3), at(9, -3, 1.5))
    for p in WALL[::23]:
        hit = win._model_hit(*px(win, p))
        assert hit["bid"] == house.id and np.allclose(hit["pos"], p, atol=0.05)
