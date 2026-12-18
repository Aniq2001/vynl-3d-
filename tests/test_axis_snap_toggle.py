"""The owner, 18 December: axis snapping can be turned off and on (AXIS on the status row, F6). Off, a line drawn
near the red/green/blue direction goes where the mouse is; on, it snaps onto the axis as before. Arrow keys still hold
an axis either way."""
import numpy as np

from test_erase_edges import aim, px, win  # noqa: F401


def test_the_axis_switch_turns_axis_snapping_off_and_on(win):  # noqa: F811
    assert win._toggle_state("AXIS") is True and "AXIS" in win.cmd_bar.buttons
    aim(win, (5, -18, 8), (5, 0, 2))
    base = np.array([0.0, 0.0, 3.0])
    x, y = px(win, (6.0, 0.0, 3.0))  # just beside the red axis through the base, a few pixels off it
    y += 4
    on = win._md_point(x, y, base, [base])
    assert on is not None and on[1] == "x"  # snapped onto the red axis
    win._set_toggle("AXIS", False)
    assert win.axis_snap_on is False and not win.cmd_bar.buttons["AXIS"].isChecked()
    assert "AXIS off" in win.statusBar().currentMessage()
    off = win._md_point(x, y, base, [base])
    assert off is None or off[1] is None  # no axis snap
    win._set_toggle("AXIS", True)
    assert win._md_point(x, y, base, [base])[1] == "x"
