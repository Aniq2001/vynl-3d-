"""Christmas extras: falling snow, the string of lights, snow caps; one clock, drawn by Qt only."""
import math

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


def test_the_bead_strip_is_drawn_once_per_size(qapp, monkeypatch):
    """A whole bar's beadwork is hundreds of beads: drawn once for a size, then shown again as it is."""
    import numpy as np
    from postterra_sketchmapper.ui import festive_art

    calls = []
    real = festive_art.paint
    monkeypatch.setattr(festive_art, "paint", lambda p, kind, rect, t=0.0: (calls.append(kind), real(p, kind, rect, t))[1])
    host = QtWidgets.QWidget()
    host.resize(800, 40)
    strip = festive.BeadStrip(host)
    strip.setGeometry(0, 30, 800, festive.BeadStrip.HEIGHT)

    def shown(width):
        img = QtGui.QImage(width, festive.BeadStrip.HEIGHT, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        strip.render(img, QtCore.QPoint(0, 0), QtGui.QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
        a = img.convertToFormat(QtGui.QImage.Format_ARGB32)
        return np.frombuffer(a.constBits(), np.uint8).reshape(a.height(), a.bytesPerLine() // 4, 4)[:, :, 3].copy()

    first = shown(800)
    for _ in range(3):
        assert np.array_equal(shown(800), first)
    assert calls.count("beads") == 1 and first.max() > 0
    strip.resize(900, festive.BeadStrip.HEIGHT)
    assert shown(900)[:, 820:].max() > 0 and calls.count("beads") == 2


def test_the_raya_moon_is_sharp_on_any_screen(qapp):
    """Drawn as it paints: on a 200 % screen (also after the window moves there) it matches the moon drawn at 2x."""
    import numpy as np
    from postterra_sketchmapper.ui import festive_art
    from postterra_sketchmapper.ui.topbar import TopBar

    top = TopBar(QtWidgets.QMenu(), QtGui.QAction("u"), QtGui.QAction("r"), ["One", "Two"])
    top.set_moon(True)
    img = QtGui.QImage(60, 44, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    img.setDevicePixelRatio(2.0)
    top.moon.render(img, QtCore.QPoint(0, 0), QtGui.QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    want = festive_art.picture("moon_star", QtCore.QSize(30, 22), 2.0)

    def alpha(i):
        i = i.convertToFormat(QtGui.QImage.Format_ARGB32)
        return np.frombuffer(i.constBits(), np.uint8).reshape(i.height(), i.bytesPerLine() // 4, 4)[:, :, 3].copy()

    got, ref = alpha(img), alpha(want)
    assert got.shape == ref.shape and ref.max() > 0
    assert np.abs(got.astype(int) - ref.astype(int)).mean() < 2.0


def _over_controls(win):
    """(kind, control rect) for every hanging item over a visible control of the bars."""
    stage = win._festive_stage
    host = stage.parentWidget()
    controls = [QtCore.QRect(w.mapTo(host, QtCore.QPoint(0, 0)), w.size())
                for bar in (win.top_bar, win.view_bar_widget, win.view_bar) for w in bar.findChildren(QtWidgets.QWidget)
                if w.isVisibleTo(host) and not w.property("festive")
                and not any(k.isVisibleTo(host) for k in w.findChildren(QtWidgets.QWidget,
                                                                         options=QtCore.Qt.FindDirectChildrenOnly))]
    return [(k, c) for k, r in stage.items() for c in controls if r.translated(stage.pos()).intersects(c)]


def test_decorations_move_when_a_view_row_is_rebuilt(qapp):
    """Plan + 3D / 3 views rebuild the per-view row: the new segments show by a queued call and the band itself does
    not move. The hanging items are placed again once the row has settled."""
    win = _fake_window(qapp)
    lay = win.centralWidget().layout()
    lay.setSpacing(0); lay.setContentsMargins(0, 0, 0, 0)  # the rows touch, as in the app: the jack-o'-lanterns
    qapp.processEvents()                                    # reach into the per-view row
    try:
        theme.set_active(ap.preset("halloween")); festive.retheme(win); qapp.processEvents()
        assert win._festive_stage.items() and not _over_controls(win)
        row = QtWidgets.QHBoxLayout(win.view_bar); row.setContentsMargins(0, 0, 0, 0)
        for _ in range(3):  # three views, built as gui._build_view_bar builds them
            seg = QtWidgets.QFrame(); h = QtWidgets.QHBoxLayout(seg); h.setContentsMargins(6, 1, 4, 1)
            combo = QtWidgets.QComboBox(); combo.setFixedWidth(110); h.addWidget(combo); h.addStretch(1)
            for text in ("<", ">", "Fit"):
                b = QtWidgets.QToolButton(text=text); b.setFixedWidth(26); h.addWidget(b)
            row.addWidget(seg, 1)
        festive.relayout(win)  # straight after, as choose_layout does
        for _ in range(3):
            qapp.processEvents()
        assert not _over_controls(win)
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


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
            songket = [w for w in win.top_bar.findChildren(QtWidgets.QWidget) if w.property("festive") == "songket"]
            assert any(b.isVisibleTo(win) for b in songket) == (pid == "raya") and len(songket) <= 1
        assert not win._festive_stage.isVisibleTo(win) and not win._festive_props.isVisibleTo(win)
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


# ------------------------------------------------------------------ Sakura: falling petals
def test_petals_are_the_same_for_the_same_time():
    assert festive.petals(800, 600, 3.0) == festive.petals(800, 600, 3.0)
    assert festive.petals(800, 600, 3.0) is festive.petals(800, 600, 3.0)  # one list per frame, as the flakes


def test_petals_fall_and_turn():
    a, b = festive.petals(800, 600, 3.0), festive.petals(800, 600, 3.1)
    assert sum(1 for p, q in zip(a, b) if q[1] > p[1]) > 0.9 * len(a)
    assert sum(1 for p, q in zip(a, b) if q[3] != p[3]) > 0.9 * len(a)  # each turns as it falls


def test_petal_count_scales_with_area():
    n = len(festive.petals(900, 900, 0))
    assert 40 <= n <= 120 and len(festive.petals(900, 900, 0, density=2)) == 2 * n


def test_petals_show_on_light_and_dark(qapp):
    for back in ("#ffffff", "#101010"):
        img = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor(back))
        p = QtGui.QPainter(img)
        festive.paint_petals(p, img.rect(), QtCore.QPoint(0, 0), img.size(), 2.0, back == "#ffffff")
        p.end()
        pink = [c for c in (img.pixelColor(x, y) for x in range(0, 400, 2) for y in range(0, 300, 2))
                if c.red() > c.green() + 25 and c.blue() > c.green() - 10]
        assert len(pink) > 30, back


def test_the_clock_serves_petals(qapp):
    from dataclasses import replace
    light = ap.preset("light")
    assert not festive.wants_motion(light) and festive.wants_motion(replace(light, petals=True))
    c = festive.clock(); w = QtWidgets.QWidget()
    try:
        c.register(w, needs=("snow", "petals"))
        assert c._serves(w, replace(light, petals=True)) and c._serves(w, replace(light, snow=True))
        assert not c._serves(w, light)
    finally:
        c.unregister(w)


def _falling_picture(monkeypatch, now):
    monkeypatch.setattr(festive.time, "perf_counter", lambda: now)
    img = QtGui.QImage(300, 200, QtGui.QImage.Format_ARGB32)
    img.fill(QtGui.QColor("#ffffff"))
    p = QtGui.QPainter(img)
    try:
        festive.paint_falling(p, img.rect(), QtCore.QPoint(0, 0), img.size())
    finally:
        p.end()
    return img


def test_falling_things_hold_still_while_the_clock_is_stopped(qapp, monkeypatch):
    """A part of the window repainting (a hovered button) while the clock is stopped (animations off, Low graphics,
    app in the back) draws the same frame, so no petals or flakes are cut or doubled at the part's edge."""
    from dataclasses import replace
    c = festive.FestiveClock()
    monkeypatch.setattr(festive, "_clock", c)
    theme.set_active(replace(ap.preset("light"), petals=True, snow=True))
    try:
        assert not c.running()
        first = _falling_picture(monkeypatch, 100.0)
        assert _falling_picture(monkeypatch, 107.3) == first
        monkeypatch.setattr(c, "_wanted", lambda: True)
        c._tick()  # a frame of the running clock moves them on
        assert _falling_picture(monkeypatch, 107.3) != first
        assert _falling_picture(monkeypatch, 107.35) == _falling_picture(monkeypatch, 107.3)
    finally:
        theme.set_active(ap.preset("light"))


def test_leaves_are_the_same_for_the_same_time():
    assert festive.leaves(800, 600, 3.0) is festive.leaves(800, 600, 3.0)  # one list per frame


def test_leaves_fall_and_turn():
    a, b = festive.leaves(800, 600, 3.0), festive.leaves(800, 600, 3.1)
    assert sum(1 for p, q in zip(a, b) if q[1] > p[1]) > 0.9 * len(a)
    assert sum(1 for p, q in zip(a, b) if q[3] != p[3]) > 0.9 * len(a)
    assert {tone for *_rest, tone in a} == set(range(len(festive.LEAF_TONES)))


def test_leaf_count_scales_with_area():
    n = len(festive.leaves(900, 900, 0))
    assert 30 <= n <= 100 and len(festive.leaves(900, 900, 0, density=2)) == 2 * n


def test_leaves_show_on_light_and_dark(qapp):
    for back in ("#ffffff", "#101010"):
        img = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor(back))
        p = QtGui.QPainter(img)
        festive.paint_leaves(p, img.rect(), QtCore.QPoint(0, 0), img.size(), 2.0, back == "#ffffff")
        p.end()
        warm = [c for c in (img.pixelColor(x, y) for x in range(0, 400, 2) for y in range(0, 300, 2))
                if c.red() > c.blue() + 60 and c.red() > 120]
        assert len(warm) > 30, back


def test_the_clock_serves_leaves(qapp):
    from dataclasses import replace
    light = ap.preset("light")
    assert "leaves" in festive.FALLING and festive.wants_motion(replace(light, leaves=True))
    c = festive.clock(); w = QtWidgets.QWidget()
    try:
        c.register(w, needs=festive.FALLING)
        assert c._serves(w, replace(light, leaves=True)) and not c._serves(w, light)
    finally:
        c.unregister(w)


def test_wind_is_smooth_and_bounded():
    ts = [i * 0.05 for i in range(12000)]  # ten minutes
    w = [festive.wind_x(t) for t in ts]
    assert max(abs(v) for v in w) <= festive.WIND_MAX
    assert max(abs(b - a) for a, b in zip(w, w[1:])) < 3.0  # no jumps from frame to frame
    assert max(w) - min(w) > 40  # it does change now and then


def test_a_gust_moves_them_sideways_and_settles(monkeypatch):
    monkeypatch.setattr(festive, "_gusts", [])
    monkeypatch.setattr(festive, "_gust_base", 0.0)
    assert festive.gust_offset(10.0) == (0.0, 0.0)
    festive.gust(10.0)
    mid, end, later = festive.gust_offset(10.0 + festive.GUST_S / 2), festive.gust_offset(10.0 + festive.GUST_S), \
        festive.gust_offset(30.0)
    assert 0 < mid[0] < end[0] and mid[1] < 0  # sideways, lifting a little on the way
    assert later[1] == 0.0 and abs(later[0] - festive.GUST_PX) < 1e-9  # then it settles
    assert abs(end[0] - later[0]) < 1e-6 and abs(end[1]) < 1e-6


def test_push_moves_things_away_from_the_pointer():
    assert festive.push(100, 100, 100 + 2 * festive.SWIRL_R, 100) == (0.0, 0.0)
    dx, dy = festive.push(110, 100, 100, 100)  # 10 px right of the pointer
    assert dx > 5 and abs(dy) > 1  # away, and partly sideways: a swirl
    far = festive.push(100 + festive.SWIRL_R * 0.8, 100, 100, 100)
    assert 0 < math.hypot(*far) < math.hypot(dx, dy)  # strongest near the pointer


def test_the_pointer_swirls_the_snow(qapp, monkeypatch):
    from dataclasses import replace
    c = festive.FestiveClock()
    monkeypatch.setattr(festive, "_clock", c)
    theme.set_active(replace(ap.preset("light"), snow=True))
    try:
        def picture(pointer):
            img = QtGui.QImage(300, 200, QtGui.QImage.Format_ARGB32)
            img.fill(QtGui.QColor("#202020"))
            p = QtGui.QPainter(img)
            try:
                festive.paint_falling(p, img.rect(), QtCore.QPoint(0, 0), img.size(), pointer)
            finally:
                p.end()
            return img
        still = picture(None)
        spots = [QtCore.QPointF(x, y) for x in (50, 150, 250) for y in (50, 150)]
        assert any(picture(at) != still for at in spots)  # flakes near the pointer move aside
        assert picture(QtCore.QPointF(5000, 5000)) == still  # far away: nothing moves
    finally:
        theme.set_active(ap.preset("light"))


def test_pointer_and_wind_are_per_frame(qapp, monkeypatch):
    c = festive.FestiveClock()
    assert c.pointer() is None  # stopped: no pointer, nothing swirls
    monkeypatch.setattr(festive, "_cursor_pos", lambda: QtCore.QPoint(40, 50))
    monkeypatch.setattr(c, "_wanted", lambda: True)
    c._tick()
    assert c.pointer() == QtCore.QPoint(40, 50)
    monkeypatch.setattr(festive, "_cursor_pos", lambda: QtCore.QPoint(90, 90))
    assert c.pointer() == QtCore.QPoint(40, 50)  # read once per frame, the same for every part repainted
    monkeypatch.setattr(c, "_wanted", lambda: False)
    c._timer.start(); c.sync()
    assert c.pointer() is None and not c.running()
    c.stop()


def test_flurry_adds_snow_then_ends(monkeypatch):
    monkeypatch.setattr(festive, "_flurry_t0", None)
    assert festive.flurry_k(5.0) == 0.0
    festive.flurry(5.0)
    assert festive.flurry_k(5.0 + festive.FLURRY_S / 2) > 0.9
    assert festive.flurry_k(5.0 + festive.FLURRY_S + 0.01) == 0.0


def test_near_flakes_are_bigger_and_softer():
    near = festive.near_flakes(1200, 800, 2.0)
    far = festive.flakes(1200, 800, 2.0)
    assert 4 <= len(near) <= len(far) // 8
    assert min(r for _x, _y, r, _a in near) > max(r for _x, _y, r, _a in far)
    assert max(a for *_r, a in near) < 0.6  # soft: see-through
    assert festive.near_flakes(1200, 800, 2.0) is near


def test_lights_chase_and_beads_shimmer_then_stop(qapp):
    host = QtWidgets.QWidget(); host.resize(600, 40)
    lights, beads = festive.LightsStrip(host), festive.BeadStrip(host)
    assert not lights.chasing(1.0) and not beads.shimmering(1.0)
    lights.chase(1.0); beads.shimmer(1.0)
    assert lights.chasing(1.5) and beads.shimmering(1.5)
    levels = [lights.level(i, 1.5) for i in range(12)]
    assert max(levels) - min(levels) > 0.3  # a bright run along the string
    end = 1.0 + max(festive.CHASE_S, festive.SHIMMER_S) + 0.05
    assert not lights.chasing(end) and not beads.shimmering(end)


def test_celebrate_does_each_themes_effect(qapp, monkeypatch):
    monkeypatch.setattr(festive, "reacts", lambda: True)
    monkeypatch.setattr(festive, "_gusts", []); monkeypatch.setattr(festive, "_gust_base", 0.0)
    monkeypatch.setattr(festive, "_flurry_t0", None)
    win = _fake_window(qapp)
    try:
        for pid in ("christmas", "sakura", "autumn", "gawai", "halloween", "cny", "raya"):
            theme.set_active(ap.preset(pid)); festive.retheme(win)
            now = festive.clock().time()
            festive.celebrate(win, now)
            top = win.top_bar
            lights = [w for w in top.findChildren(festive.LightsStrip) if not w.isHidden()]
            beads = [w for w in top.findChildren(festive.BeadStrip) if not w.isHidden()]
            if pid == "christmas":
                assert lights[0].chasing(now + 0.5) and festive.flurry_k(now + 0.5) > 0
            if pid in ("sakura", "autumn"):
                assert festive.gust_offset(now + festive.GUST_S)[0] != festive.gust_offset(now)[0]
            if pid == "gawai":
                assert beads[0].shimmering(now + 0.5)
            if pid == "halloween":
                assert win._festive_stage.flyer_rects(now + 1.0)
            if pid in ("cny", "raya", "halloween", "sakura", "autumn"):
                assert win._festive_stage.bursts(), pid
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


def test_celebrate_does_nothing_without_motion(qapp, monkeypatch):
    monkeypatch.setattr(festive, "reacts", lambda: False)
    monkeypatch.setattr(festive, "_flurry_t0", None)
    win = _fake_window(qapp)
    try:
        theme.set_active(ap.preset("christmas")); festive.retheme(win)
        festive.celebrate(win, festive.clock().time())
        assert festive.flurry_k(festive.clock().time() + 0.5) == 0.0
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


def test_welcome_plays_once_per_theme_change(qapp, monkeypatch):
    monkeypatch.setattr(festive, "reacts", lambda: True)
    monkeypatch.setattr(festive, "_gusts", []); monkeypatch.setattr(festive, "_gust_base", 0.0)
    win = _fake_window(qapp)
    try:
        theme.set_active(ap.preset("cny")); festive.retheme(win)
        styles = [b[0] for b in win._festive_stage.bursts()]
        assert "fireworks" in styles and "sparks" in styles  # fireworks with the dragon, the lanterns sparkle
        win._festive_stage._bursts.clear()
        festive.retheme(win)  # the same theme again (a layout change ...): no second welcome
        assert win._festive_stage.bursts() == []
        theme.set_active(ap.preset("autumn")); festive.retheme(win)
        assert [b[0] for b in win._festive_stage.bursts()] and festive.gust_offset(1e6)[0] != 0.0
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


def test_no_welcome_without_motion(qapp, monkeypatch):
    monkeypatch.setattr(festive, "reacts", lambda: False)
    win = _fake_window(qapp)
    try:
        theme.set_active(ap.preset("cny")); festive.retheme(win)
        assert win._festive_stage.bursts() == []
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


def test_ghosts_fade_in_and_out_and_turn_up_elsewhere():
    samples = [festive.ghosts(1200, 800, i * 0.1) for i in range(400)]  # 40 s
    first = [g[0] for g in samples]  # one ghost over time: (x, y, size, alpha, tilt)
    alphas = [g[3] for g in first]
    assert min(alphas) == 0.0 and 0.6 <= max(alphas) <= 0.9  # hidden for a while, never solid
    starts = [i for i in range(1, len(alphas)) if alphas[i - 1] == 0.0 and alphas[i] > 0.0]
    assert len(starts) >= 2  # it comes back
    rising = alphas[starts[0]:starts[0] + 8]
    assert rising == sorted(rising)  # fades in, not on at once
    a, b = first[starts[0] + 5], first[starts[1] + 5]
    assert math.hypot(a[0] - b[0], a[1] - b[1]) > 30  # somewhere else next time
    assert festive.ghosts(1200, 800, 3.0) is festive.ghosts(1200, 800, 3.0)


def test_ghost_count_scales_with_area():
    n = len(festive.ghosts(1200, 800, 0.0))
    assert 4 <= n <= 20 and len(festive.ghosts(2400, 1600, 0.0)) >= 3 * n


def test_ghosts_are_shy_near_the_pointer():
    assert festive.shy(0.8, 100, 100, None) == 0.8
    assert festive.shy(0.8, 100, 100, QtCore.QPointF(400, 400)) == 0.8
    assert festive.shy(0.8, 100, 100, QtCore.QPointF(105, 100)) < 0.25


def test_ghosts_show_on_dark_and_light(qapp):
    t = next(i * 0.5 for i in range(200) if sum(g[3] > 0.5 for g in festive.ghosts(400, 300, i * 0.5)) >= 2)
    for back in ("#101010", "#fbe9d4"):
        img = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor(back))
        p = QtGui.QPainter(img)
        try:
            festive.paint_ghosts(p, img.rect(), QtCore.QPoint(0, 0), img.size(), t, back != "#101010")
        finally:
            p.end()
        changed = sum(1 for x in range(0, 400, 2) for y in range(0, 300, 2)
                      if img.pixelColor(x, y) != QtGui.QColor(back))
        assert changed > 40, back


def test_the_clock_serves_ghosts():
    from dataclasses import replace
    assert "ghosts" in festive.FALLING and festive.wants_motion(replace(ap.preset("light"), ghosts=True))


def test_the_status_row_keeps_its_height_through_theme_changes(qapp, monkeypatch):
    """The props never make the status row creep taller: changing festive themes over and over gives the row (and so
    the 3D view) the same height every time the props show, and the height it always had when they don't."""
    monkeypatch.setattr(festive, "reacts", lambda: False)
    win = _fake_window(qapp)
    try:
        win.statusBar().showMessage("Ready")
        theme.set_active(ap.preset("light")); festive.retheme(win)
        qapp.processEvents()
        heights = {False: (win.statusBar().height(), win.plotter.interactor.height())}
        for pid in ("christmas", "cny", "christmas", "halloween", "autumn", "raya", "gawai", "sakura", "light", "cny",
                    "christmas", "ocean"):
            theme.set_active(ap.preset(pid)); festive.retheme(win)
            for _ in range(3):
                qapp.processEvents()
            props = win._festive_props
            now = (win.statusBar().height(), win.plotter.interactor.height())
            assert heights.setdefault(props.isVisible(), now) == now, pid
            if props.isVisible():
                assert props.height() < now[0] and all(r.height() == props.height() for _k, r in props.prop_rects())
    finally:
        theme.set_active(ap.preset("light")); festive.retheme(win); win.close()


def test_ghosts_are_big_enough_to_see():
    sizes = [g[2] for g in festive.ghosts(1500, 950, 0.0)]
    assert min(sizes) >= 26 and max(sizes) <= 38 and sum(sizes) / len(sizes) >= 30


def test_rising_lights_rise_and_fade_at_both_ends():
    a, b = festive.rising_lights(900, 700, 3.0), festive.rising_lights(900, 700, 3.2)
    assert festive.rising_lights(900, 700, 3.0) is a  # one list per frame
    assert sum(1 for p, q in zip(a, b) if q[1] < p[1]) > 0.8 * len(a)  # going up
    low = [al for x, y, r, al in a if y > 700 - 15]
    high = [al for x, y, r, al in a if y < 15]
    middle = [al for x, y, r, al in a if 250 < y < 450]
    assert middle and max(middle) > 0.6 and all(al < 0.35 for al in low + high)
    n = len(festive.rising_lights(900, 900, 0))
    assert 15 <= n <= 70 and len(festive.rising_lights(1800, 1800, 0)) >= 3 * n


def test_rising_lights_show_on_light_and_dark(qapp):
    for back in ("#eaf1ff", "#101010"):
        img = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor(back))
        p = QtGui.QPainter(img)
        try:
            festive.paint_rising_lights(p, img.rect(), QtCore.QPoint(0, 0), img.size(), 2.0, back != "#101010")
        finally:
            p.end()
        warm = [c for c in (img.pixelColor(x, y) for x in range(400) for y in range(0, 300, 2))
                if c.red() > c.blue() + 40]
        assert len(warm) > 40, back


def test_the_pointer_pushes_the_rising_lights(qapp):
    def picture(pointer):
        img = QtGui.QImage(300, 300, QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor("#101010"))
        p = QtGui.QPainter(img)
        try:
            festive.paint_rising_lights(p, img.rect(), QtCore.QPoint(0, 0), img.size(), 4.0, False, pointer)
        finally:
            p.end()
        return img
    still = picture(None)
    assert any(picture(QtCore.QPointF(x, y)) != still for x in range(30, 300, 60) for y in range(30, 300, 60))


def test_the_clock_serves_rising_lights():
    from dataclasses import replace
    assert "rising_lights" in festive.FALLING
    assert festive.wants_motion(replace(ap.preset("light"), rising_lights=True))


def test_the_songket_trim_is_gold(qapp):
    host = QtWidgets.QWidget()
    host.resize(600, 60)
    strip = festive.SongketStrip(host)
    strip.setGeometry(0, 54, 600, festive.SongketStrip.HEIGHT)
    img = QtGui.QImage(600, festive.SongketStrip.HEIGHT, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    strip.render(img)
    gold = [c for c in (img.pixelColor(x, y) for x in range(600) for y in range(img.height()))
            if c.alpha() > 200 and c.red() > 170 and c.green() > 110 and c.blue() < 110]
    assert len(gold) > 300 and strip.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)  # clicks go through


def test_feathers_fall_and_rock():
    a, b = festive.feathers(900, 700, 3.0), festive.feathers(900, 700, 3.3)
    assert festive.feathers(900, 700, 3.0) is a
    assert sum(1 for p, q in zip(a, b) if q[1] > p[1]) > 0.85 * len(a)  # going down
    assert sum(1 for p, q in zip(a, b) if q[3] != p[3]) > 0.9 * len(a)  # rocking
    assert all(-50.0 <= f[3] <= 50.0 for f in a) and all(14.0 <= f[2] <= 22.0 for f in a)
    assert {f[4] for f in a} == set(range(len(festive.FEATHER_TONES)))
    n = len(festive.feathers(900, 900, 0))
    assert 12 <= n <= 60 and len(festive.feathers(1800, 1800, 0)) >= 3 * n


def test_feathers_show_on_dark_and_light(qapp):
    for back in ("#2a1712", "#ffffff"):
        img = QtGui.QImage(400, 300, QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor(back))
        p = QtGui.QPainter(img)
        try:
            festive.paint_feathers(p, img.rect(), QtCore.QPoint(0, 0), img.size(), 2.0, back == "#ffffff")
        finally:
            p.end()
        bg = QtGui.QColor(back)
        changed = [c for c in (img.pixelColor(x, y) for x in range(400) for y in range(0, 300, 2))
                   if abs(c.lightness() - bg.lightness()) > 60]
        assert len(changed) > 60, back


def test_the_clock_serves_feathers():
    from dataclasses import replace
    assert "feathers" in festive.FALLING and festive.wants_motion(replace(ap.preset("light"), feathers=True))
