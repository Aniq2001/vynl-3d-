"""Each tool has its own mouse pointer over the 3D view (ui/tool_cursors.py), as in SketchUp."""
import pytest
from PySide6.QtCore import Qt


def _readable(cur) -> bool:
    """A drawn pointer has dark ink and a light rim, so it shows on a white wall and on a dark photo."""
    img = cur.pixmap().toImage()
    dark = light = 0
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() < 200:
                continue
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            dark += lum < 80
            light += lum > 200
    return dark >= 8 and light >= 8


# ---------------------------------------------------------------------------------------------- the table itself
def test_built_in_shapes_where_they_fit(qapp):
    from postterra_sketchmapper.ui import tool_cursors as tc

    assert tc.cursor_for("select").shape() == Qt.ArrowCursor
    assert tc.cursor_for("movebld").shape() == Qt.SizeAllCursor
    assert tc.cursor_for("pushpull").shape() == Qt.SizeVerCursor
    assert tc.cursor_for("scalebld").shape() in (Qt.SizeFDiagCursor, Qt.SizeBDiagCursor)
    assert tc.cursor_for("pan").shape() == Qt.OpenHandCursor


def test_a_tool_missing_from_the_table_gets_the_arrow(qapp):
    from postterra_sketchmapper.ui import tool_cursors as tc

    assert "no-such-tool" not in tc.TOOL_CURSORS
    assert tc.cursor_for("no-such-tool").shape() == Qt.ArrowCursor


@pytest.mark.parametrize("mode", ["line", "rect", "circle", "poly", "eraser", "paint", "tape", "rotatebld",
                                  "protractor", "text", "section", "place", "orbit", "zoom", "dimension"])
def test_drawn_pointers_have_a_hotspot_inside_and_read_on_light_and_dark(qapp, mode):
    from postterra_sketchmapper.ui import tool_cursors as tc

    cur = tc.cursor_for(mode)
    assert cur.shape() == Qt.BitmapCursor, mode
    pm = cur.pixmap()
    assert pm.width() == pm.height() == tc.SIZE
    hs = cur.hotSpot()
    assert 0 <= hs.x() < pm.width() and 0 <= hs.y() < pm.height()
    img = pm.toImage()
    near = [img.pixelColor(x, y).alpha() for x in range(max(hs.x() - 2, 0), min(hs.x() + 3, tc.SIZE))
            for y in range(max(hs.y() - 2, 0), min(hs.y() + 3, tc.SIZE))]
    assert max(near) > 200, f"{mode}: nothing is drawn at the hotspot"
    assert _readable(cur), mode


def test_tools_get_different_pointers(qapp):
    from postterra_sketchmapper.ui import tool_cursors as tc

    keys = {m: tc.cursor_for(m).pixmap().toImage() for m in ("line", "eraser", "paint", "tape", "rotatebld", "orbit")}
    imgs = list(keys.values())
    assert all(imgs[i] != imgs[j] for i in range(len(imgs)) for j in range(i + 1, len(imgs)))
    assert tc.cursor_for("line").pixmap().toImage() == tc.cursor_for("rect").pixmap().toImage()  # all pencils


# ---------------------------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True


def test_every_toolbar_tool_has_an_entry(win):
    from postterra_sketchmapper.ui import tool_cursors as tc

    missing = sorted(set(win.tool_actions) - set(tc.TOOL_CURSORS))
    assert not missing, f"tools with no cursor in ui/tool_cursors.py TOOL_CURSORS: {missing}"


def test_the_3d_view_pointer_follows_the_tool(win):
    it = win.plotter.interactor
    win.set_mode("movebld")
    assert it.cursor().shape() == Qt.SizeAllCursor
    win.set_mode("line")
    assert it.cursor().shape() == Qt.BitmapCursor
    line = it.cursor().pixmap().toImage()
    win.set_mode("eraser")
    assert it.cursor().pixmap().toImage() != line
    win.set_mode("pan")
    assert it.cursor().shape() == Qt.OpenHandCursor
    win.set_mode("select")
    assert it.cursor().shape() == Qt.ArrowCursor


def test_a_short_cursor_of_its_own_gives_way_to_the_tools_again(win):
    """A pan drag, a label under the mouse or VTK's own pointer change only last a moment."""
    it = win.plotter.interactor
    win.set_mode("eraser")
    eraser = it.cursor().pixmap().toImage()
    nav = {}
    win._nav_set_pan_cursor(nav, True)  # right-drag pan
    assert it.cursor().shape() == Qt.ClosedHandCursor
    win._nav_set_pan_cursor(nav, False)
    assert it.cursor().shape() == Qt.BitmapCursor and it.cursor().pixmap().toImage() == eraser
    it.setCursor(Qt.PointingHandCursor)  # a label under the mouse (ui/labelpick.py)
    it.unsetCursor()
    assert it.cursor().pixmap().toImage() == eraser
    it.ShowCursor()  # VTK asks for its default pointer
    assert it.cursor().shape() == Qt.BitmapCursor and it.cursor().pixmap().toImage() == eraser
    win.set_mode("movebld")
    it.setCursor(Qt.ClosedHandCursor)
    it.unsetCursor()
    assert it.cursor().shape() == Qt.SizeAllCursor
