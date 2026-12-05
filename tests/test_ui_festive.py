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
