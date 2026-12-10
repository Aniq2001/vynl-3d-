"""The ☰ menu panel (ui/menupanel.py) and the top bar without its step bar."""
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import menupanel
from postterra_sketchmapper.ui.menupanel import MenuPanel, plain, read_menu
from postterra_sketchmapper.ui.topbar import TopBar


def _menu(owner):
    """A small window menu like the app's: sections, a submenu, a switch, a one-of-two choice, a shortcut."""
    mb = QtWidgets.QMenu(owner)
    ran = []
    f = mb.addMenu("&File")
    for text in ("New empty scene", "Open project…", "Save project…", "Import 3D model…"):
        f.addAction(text, lambda t=text: ran.append(t))
    f.addSeparator()
    exp = f.addAction("Export 3D model…", lambda: ran.append("export"))
    exp.setShortcut(QtGui.QKeySequence("Ctrl+E"))
    maps = f.addMenu("Export for maps")
    maps.addAction("Google Earth, KMZ…", lambda: ran.append("kmz"))
    v = mb.addMenu("&View")
    ground = QtGui.QAction("Ground and grid", owner, checkable=True, checked=True)
    v.addAction(ground)
    split = v.addMenu("Split view")
    group = QtGui.QActionGroup(owner)
    for label in ("One view", "Two views"):
        a = QtGui.QAction(label, owner, checkable=True)
        group.addAction(a)
        split.addAction(a)
    group.actions()[0].setChecked(True)
    off = v.addAction("Clear measurements", lambda: ran.append("clear"))
    off.setEnabled(False)
    return mb, ran, ground


def test_the_menu_becomes_sections_with_groups(qapp):
    owner = QtWidgets.QWidget()
    mb, _ran, _g = _menu(owner)
    sections = read_menu(mb)
    assert [s.title for s in sections] == ["File", "View"]
    kinds = [k for k, _v in sections[0].entries]
    assert kinds == ["item"] * 4 + ["gap", "item", "header", "item"]
    assert sections[0].entries[6] == ("header", "Export for maps")
    assert sections[0].items[-1].group == "Export for maps"
    assert sections[1].items[1].exclusive and not sections[1].items[0].exclusive
    assert plain("Save && &Close") == "Save & Close"
    assert menupanel.icon_name("Open project…") == "folder-open"


def test_the_panel_shows_a_section_searches_and_runs(qapp):
    owner = QtWidgets.QWidget()
    mb, ran, ground = _menu(owner)
    panel = MenuPanel(mb, owner)
    panel.popup(owner)
    try:
        assert panel.isVisible() and [b.text() for b in panel.section_buttons] == ["File", "View"]
        # File starts with four tiles; the list holds the rest
        assert [r.item.text for r in panel.rows] == ["Export 3D model…", "Google Earth, KMZ…"]
        panel.show_section(1)
        assert [r.item.text for r in panel.rows] == ["Ground and grid", "One view", "Two views", "Clear measurements"]
        # a switch flips and the panel stays open
        panel.run(panel.rows[0].item)
        assert not ground.isChecked() and panel.isVisible()
        # typing searches every section; ↓ skips commands that are greyed out; Enter runs the chosen one
        QTest.keyClicks(panel.search, "export")
        assert [r.item.text for r in panel.rows] == ["Export 3D model…", "Google Earth, KMZ…"]
        assert panel.rows[1].tag == "File › Export for maps"
        assert panel.hot is panel.rows[0]
        QTest.keyClick(panel.search, Qt.Key_Down)
        assert panel.hot is panel.rows[1]
        QTest.keyClick(panel.search, Qt.Key_Return)
        assert not panel.isVisible()
        QTest.qWait(20)
        assert ran == ["kmz"]
    finally:
        panel.hide()


def test_greyed_out_commands_never_run_and_esc_clears_then_closes(qapp):
    owner = QtWidgets.QWidget()
    mb, ran, _g = _menu(owner)
    panel = MenuPanel(mb, owner)
    panel.popup(owner, "clear")
    assert [r.item.text for r in panel.rows] == ["Clear measurements"] and panel.hot is None
    QTest.keyClick(panel.search, Qt.Key_Return)
    QTest.qWait(20)
    assert ran == [] and panel.isVisible()
    QTest.keyClick(panel.search, Qt.Key_Escape)
    assert panel.search.text() == "" and panel.isVisible()
    QTest.keyClick(panel.search, Qt.Key_Escape)
    assert not panel.isVisible()


def test_the_top_bar_opens_the_panel_and_has_no_step_bar_showing(qapp):
    owner = QtWidgets.QWidget()
    mb, _ran, _g = _menu(owner)
    top = TopBar(mb, QtGui.QAction("Undo"), QtGui.QAction("Redo"), ["Start", "Model", "Stickers", "Export"])
    top.show()
    try:
        assert not top.step_bar.isVisible()  # hidden, but still there and still following the steps
        top.step_bar.set_state({0}, 1)
        assert top.step_bar.step_state(0) == "done"
        top.retint("dark")
        top.menu_btn.click()
        panel = top.menu_panel
        assert panel is not None and panel.isVisible()
        assert panel.colours == menupanel.th.palette("dark")
        top.menu_btn.click()  # ☰ again closes it
        assert not panel.isVisible()
        top.menu_btn.click()  # ... and the click right after closing doesn't bounce it open again
        assert not panel.isVisible()
        top.open_menu(force=True)  # Ctrl+K always opens it
        assert panel.isVisible()
        panel.hide()
    finally:
        top.hide()


def test_pointing_at_a_long_section_never_squashes_its_rows(qapp):
    """Seen in a recording: going from a short section (Workflow) to a long one (View) drew the long list squeezed
    into the short list's height for a moment, rows on top of each other. The rows must be laid out at once."""
    owner = QtWidgets.QWidget()
    mb = QtWidgets.QMenu(owner)
    short = mb.addMenu("Workflow")
    for i in range(3):
        short.addAction(f"step {i}")
    long_ = mb.addMenu("View")
    for i in range(40):
        long_.addAction(f"view command {i}")
    panel = MenuPanel(mb, owner)
    panel.popup(owner)
    try:
        for i in (1, 0, 1, 0, 1):  # back and forth, like a mouse running down the side list
            panel.show_section(i)
            ys = [r.geometry().y() for r in panel.rows]  # laid out before any event runs, so no frame is drawn squashed
            assert all(r.isVisible() for r in panel.rows)
            assert all(b - a >= menupanel.ROW_H for a, b in zip(ys, ys[1:])), (i, ys[:6])
            QtWidgets.QApplication.processEvents()
            ys = [r.geometry().y() for r in panel.rows]
            assert all(b - a >= menupanel.ROW_H for a, b in zip(ys, ys[1:])), (i, ys[:6])
            assert panel.page.height() >= panel.page_lay.sizeHint().height()
        panel._search_changed("view command")  # a search that turns a short list long
        QtWidgets.QApplication.processEvents()
        ys = [r.geometry().y() for r in panel.rows]
        assert len(ys) > 10 and all(b - a >= menupanel.ROW_H for a, b in zip(ys, ys[1:])), ys[:6]
    finally:
        panel.hide()


def test_a_section_seen_once_is_not_built_again_while_the_panel_is_open(qapp):
    """Pointing down the side list rebuilt every row each time (Python made and destroyed ~30 widgets per hover, and
    the app's event filters saw thousands of events): the menu lagged. A section's list is built once per opening."""
    owner = QtWidgets.QWidget()
    mb, _ran, _g = _menu(owner)
    panel = MenuPanel(mb, owner)
    panel.popup(owner)
    try:
        file_rows = list(panel.rows)
        panel.show_section(1)
        view_rows = list(panel.rows)
        assert view_rows and not set(map(id, view_rows)) & set(map(id, file_rows))
        panel.show_section(0)
        assert panel.rows == file_rows and all(r.isVisible() for r in file_rows)
        assert not any(r.isVisible() for r in view_rows)  # the other list is put away, not drawn under this one
        panel.show_section(1)
        assert panel.rows == view_rows
        panel.search.setText("google")  # a search is its own list, and clearing it brings the section back
        assert [r.item.text for r in panel.rows] == ["Google Earth, KMZ…"]
        assert not any(r.isVisible() for r in view_rows)
        panel.search.clear()
        assert panel.rows == view_rows and all(r.isVisible() for r in view_rows)
    finally:
        panel.hide()
    panel.popup(owner)  # opened again: the menu is read afresh, so the lists are new
    try:
        assert panel.rows and panel.rows[0] not in view_rows + file_rows
    finally:
        panel.hide()
