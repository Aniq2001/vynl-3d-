"""The owner's two videos of 18 December: after the Eraser opens a block (an edge with its two faces), the Line follows
the mouse to the block's corners in 3D (not on the ground at the start's height, not held on the face it started on),
and a line from corner to corner fills the flat shapes it closes with faces again, as SketchUp."""
import numpy as np
from shapely.geometry import box

from test_erase_edges import aim, px, win  # noqa: F401


def _faces(win, bid):
    from postterra_sketchmapper.project import _solid_of

    return len(_solid_of(win.project.building(bid)).faces)


def _opened(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (-14, -16, 9), (5, 3, 1.5))
    win.set_mode("eraser")
    x, y = px(win, (0, 0, 2))
    assert win.click_at(x, y)  # the front-left corner goes with its two walls
    assert prj.building(b.id).exploded and _faces(win, b.id) == 4
    return b


def test_a_line_from_corner_to_corner_fills_the_open_block_again(win):  # noqa: F811
    prj = win.project
    b = _opened(win)
    win.set_mode("line")
    steps = len(prj._undo)
    for p in ((0, 0, 0), (0, 0, 4)):  # the corner's foot, then its top: the erased edge drawn again
        x, y = px(win, p)
        win._su_draw_move(x, y) if win._il is not None else None
        assert win.click_at(x, y), p
    assert _faces(win, b.id) == 6 and len(prj._undo) == steps + 1
    assert "closed again" in win.statusBar().currentMessage()
    win.undo()
    assert _faces(win, b.id) == 4


def test_the_line_from_a_corner_up_on_the_block_follows_the_mouse_in_3d(win):  # noqa: F811
    _opened(win)
    win.set_mode("line")
    assert win.click_at(*px(win, (0, 6, 4)))  # the back-left top corner (on the back wall and the roof)
    win._update_preview(*px(win, (10, 0, 0)))  # the mouse on the front-right foot (as a mouse move)
    il = win._il
    assert il is not None and np.allclose(il["pts"][0], (0, 6, 4), atol=0.05)
    p, _axis, _closes = win._il_point(*px(win, (10, 0, 0)))
    assert np.allclose(p, (10, 0, 0), atol=0.05)  # the corner the mouse is on, not a point at 4 m high


def test_a_line_from_a_corner_seen_through_the_opening_snaps_to_that_corner(win):  # noqa: F811
    """The owner's picture: clicked a few pixels off the top corner of the opening, the mouse sees the ground behind it,
    and the line started 80 m away; it snaps to the corner now, so corner to corner fills the walls in again."""
    prj = win.project
    b = prj.add_building(box(-3, -3, 3, 3), 12.0)
    win._after_model_change()
    aim(win, (-14, -26, 16), (0, 0, 5))
    win.set_mode("eraser")
    x, y = px(win, (3, -3, 6))
    assert win.click_at(x + 2, y) and _faces(win, b.id) == 4
    win.set_mode("line")
    x, y = px(win, (3, -3, 12))
    assert win.click_at(x + 4, y + 3)
    assert win._il is not None and np.allclose(win._il["pts"][0], (3, -3, 12), atol=0.02)
    x, y = px(win, (3, -3, 0))
    win._su_draw_move(x - 3, y + 4)
    assert win.click_at(x - 3, y + 4)
    assert _faces(win, b.id) == 6
