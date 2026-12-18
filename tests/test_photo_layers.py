"""Ground photos at the same height don't flicker through each other: the biggest is drawn at the back, smaller ones
in front of it, all just behind faces drawn on them (ui/photo_layers.py)."""
import numpy as np
import pyvista as pv
import vtk

from test_single_face_paint import _make_window


def _photo(prj, rgb, x0, y0, x1, y1, name):
    img = np.zeros((8, 8, 3), np.uint8)
    img[:] = rgb
    return prj.add_photo_ground(name, image=img, local_corners=[(x0, y1), (x1, y1), (x1, y0), (x0, y0)])


def test_the_smaller_photo_is_in_front_of_the_bigger_one_at_the_same_height(qapp):
    win = _make_window(qapp)
    prj = win.project
    big = _photo(prj, (220, 30, 30), -1000, -1000, 1000, 1000, "city.png")  # a big red city photo
    small = _photo(prj, (30, 200, 30), -100, -100, 100, 100, "ortho.png")  # a sharper green one on it
    win._after_model_change()
    assert win.order_ground_photos() == [big.id, small.id]
    offs = {}
    for a, mid in zip(win.model_actors, win._model_mids):
        if mid is not None:
            f, u = vtk.reference(0.0), vtk.reference(0.0)
            a.GetMapper().GetRelativeCoincidentTopologyPolygonOffsetParameters(f, u)
            offs[mid] = (float(f), float(u))
    assert offs[small.id][1] < offs[big.id][1] < 8.0  # in front of the big one, both in front of the online map
    assert offs[small.id][1] > 0.0  # behind a face drawn on the photo

    # seen from far with a deep view (a big map scene), where the two fought: the small photo shows clean
    pl = pv.Plotter(off_screen=True, window_size=(400, 300))
    for a in win.model_actors:
        pl.add_actor(a)
    pl.camera_position = [(0, -1800, 400), (0, 0, 0), (0, 0, 1)]
    pl.camera.clipping_range = (0.05, 1.0e7)
    img = pl.screenshot(return_img=True)
    pl.close()
    px = img[146:154, 185:215].reshape(-1, 3).astype(int)
    assert (px[:, 1] > px[:, 0] + 60).mean() > 0.95  # green, not striped with red
