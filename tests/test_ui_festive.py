"""Christmas extras: falling snow, the string of lights, snow caps; one clock, drawn by Qt only."""
from PySide6 import QtCore, QtGui, QtWidgets
from postterra_sketchmapper.ui import appearance as ap, festive, theme

def test_flakes_are_the_same_for_the_same_time():
    assert festive.flakes(800, 600, 3.0) == festive.flakes(800, 600, 3.0)

def test_flakes_fall():
    a, b = festive.flakes(800, 600, 3.0), festive.flakes(800, 600, 3.1)
    assert sum(1 for p, q in zip(a, b) if q[1] > p[1]) > 0.9 * len(a)

def test_flake_count_scales_with_area():
    assert len(festive.flakes(900, 900, 0)) == 90 and len(festive.flakes(900, 900, 0, density=2)) == 180

def test_clock_runs_only_with_snow_and_motion(qapp, monkeypatch):
    from postterra_sketchmapper.ui import motion
    c = festive.clock(); w = QtWidgets.QWidget(); w.show()
    monkeypatch.setattr(c, "_active", lambda: True)
    try:
        theme.set_active(ap.preset("christmas")); c.register(w)
        monkeypatch.setattr(motion, "enabled", lambda: False); c.sync(); assert not c.running()
        monkeypatch.setattr(motion, "enabled", lambda: True); c.sync(); assert c.running()
        theme.set_active(ap.preset("light")); c.sync(); assert not c.running()
    finally:
        c.unregister(w); theme.set_active(ap.preset("light")); c.sync()

def test_one_clock_for_many_switches(qapp):
    for pid in ap.PRESET_ORDER * 3:
        theme.set_active(ap.preset(pid)); festive.clock().sync()
    assert festive.clock() is festive.clock() and len(festive.clock().findChildren(QtCore.QTimer)) == 1
    theme.set_active(ap.preset("light")); festive.clock().sync()

def test_lights_strip_paints_bulbs(qapp):
    host = QtWidgets.QWidget(); host.resize(400, 40)
    s = festive.LightsStrip(host); s.setGeometry(0, 30, 400, 10)
    img = s.grab().toImage()
    px = [img.pixelColor(x, y) for x in range(400) for y in range(10)]
    assert any(c.red() > c.green() + 60 and c.red() > c.blue() + 60 for c in px)  # a red bulb, however dim


def test_clock_runs_for_decorations_and_the_dragon(qapp, monkeypatch):
    from dataclasses import replace
    c = festive.clock(); w = QtWidgets.QWidget(); w.show()
    monkeypatch.setattr(c, "_active", lambda: True)
    try:
        c.register(w)
        for pid in ap.FESTIVE_ORDER:
            theme.set_active(ap.preset(pid)); c.sync(); assert c.running(), pid
        theme.set_active(replace(ap.preset("light"), dragon=True)); c.sync(); assert c.running()
        theme.set_active(ap.preset("light")); c.sync(); assert not c.running()
    finally:
        c.unregister(w); theme.set_active(ap.preset("light")); c.sync()


def test_snow_only_widgets_are_not_repainted_for_decorations(qapp, monkeypatch):
    c = festive.clock(); dlg = QtWidgets.QWidget(); dlg.show(); other = QtWidgets.QWidget(); other.show()
    monkeypatch.setattr(c, "_active", lambda: True)
    calls = []
    dlg.update = lambda *a: calls.append("dlg")
    try:
        c.register(dlg, needs="snow"); c.register(other)
        theme.set_active(ap.preset("cny")); c.sync(); c._tick()
        assert c.running() and calls == []  # decorations alone never repaint a dialog 20 times a second
        theme.set_active(ap.preset("christmas")); c.sync(); c._tick()
        assert calls == ["dlg"]
    finally:
        c.unregister(dlg); c.unregister(other); theme.set_active(ap.preset("light")); c.sync()


def _fake_window(qapp):
    from postterra_sketchmapper.ui.topbar import TopBar
    win = QtWidgets.QMainWindow()
    win.top_bar = TopBar(QtWidgets.QMenu(), QtGui.QAction("u"), QtGui.QAction("r"), ["One", "Two"])
    holder = QtWidgets.QToolBar(); holder.addWidget(win.top_bar); win.addToolBar(holder)
    central = QtWidgets.QWidget(); lay = QtWidgets.QVBoxLayout(central)
    win.view_bar_widget, win.view_bar = QtWidgets.QWidget(), QtWidgets.QWidget()
    win.view_bar_widget.setFixedHeight(40); win.view_bar.setFixedHeight(30)
    win.plotter = type("P", (), {})(); win.plotter.interactor = QtWidgets.QWidget()
    for w in (win.view_bar_widget, win.view_bar, win.plotter.interactor):
        lay.addWidget(w)
    win.setCentralWidget(central); win.resize(1300, 800); win.show(); qapp.processEvents()
    return win


def test_retheme_makes_one_stage_however_often(qapp):
    from postterra_sketchmapper.ui.festive_stage import FestiveStage, GroundProps
    win = _fake_window(qapp)
    try:
        for pid in (*ap.FESTIVE_ORDER, "light") * 2:
            theme.set_active(ap.preset(pid)); festive.retheme(win)
            assert len(win.findChildren(FestiveStage)) == 1 and len(win.findChildren(GroundProps)) == 1
            assert len(festive.clock().findChildren(QtCore.QTimer)) == 1
            assert win.top_bar.moon.isVisibleTo(win) == (pid == "raya")
            beads = [w for w in win.top_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "beads"]
            assert any(b.isVisibleTo(win) for b in beads) == (pid == "gawai")
        assert not win._festive_stage.isVisibleTo(win) and not win._festive_props.isVisibleTo(win)
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()
