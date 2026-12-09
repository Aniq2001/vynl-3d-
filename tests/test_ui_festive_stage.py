"""The festive stage over the top band and the props in the status row: never on a control or the 3D view."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import festive_stage as fs


def _window(qapp, width, decor_theme="cny"):
    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)

    def bar(height, *names):
        w = QtWidgets.QWidget()
        w.setFixedHeight(height)
        h = QtWidgets.QHBoxLayout(w)
        for n in names:
            h.addStretch(1) if n is None else h.addWidget(QtWidgets.QLabel(n[1:]) if n[0] == "~" else
                                                          QtWidgets.QPushButton(n))
        return w

    top = bar(54, "Menu", "~PostTerra SketchMapper", None, "Design", "Present", "Export")
    row = bar(40, "3D", "Plan + 3D", "3 views", "~Scenes", "+", None, "Fit", "Show")
    row2 = bar(30, "3D view", None, "Fit")
    view = QtWidgets.QWidget()
    for w in (top, row, row2):
        lay.addWidget(w)
    lay.addWidget(view, 1)
    host.resize(width, 700)
    host.show()
    qapp.processEvents()
    stage = fs.FestiveStage(host, top, (row, row2), view)
    stage.set_theme(ap.preset(decor_theme))
    stage.show()
    return host, top, (row, row2), view, stage


def _controls(host, bars):
    return [w.geometry().translated(w.parentWidget().mapTo(host, QtCore.QPoint(0, 0)))
            for b in bars for w in b.findChildren(QtWidgets.QWidget) if w.isVisible()]


def test_free_spans_and_place():
    assert fs.free_spans(0, 100, [(10, 20), (15, 30), (60, 70)]) == [(0, 10), (30, 60), (70, 100)]
    assert fs.place([30, 30], [(0, 10), (30, 200)]) == [72, 128]
    assert fs.place([30, 30, 30], [(0, 70)]) == [20]


@pytest.mark.parametrize("width", (900, 1300, 1800))
def test_lanterns_hang_in_free_space(qapp, width):
    host, top, rows, view, stage = _window(qapp, width)
    band = stage.band()
    assert band.bottom() == view.mapTo(host, QtCore.QPoint(0, 0)).y() - 1 and stage.geometry() == band
    assert [k for k, _r in stage.items()] == ["lantern", "lantern"]
    for _k, r in stage.items():
        r = r.translated(stage.pos())
        assert band.contains(r) and not any(r.intersects(c) for c in _controls(host, (top, *rows)))


@pytest.mark.parametrize("width", (900, 1300, 1800))
def test_jack_o_lanterns_hang_in_free_space_for_halloween(qapp, width):
    host, top, rows, view, stage = _window(qapp, width, "halloween")
    assert [k for k, _r in stage.items()] == ["jack_lantern", "jack_lantern"]
    for _k, r in stage.items():
        r = r.translated(stage.pos())
        assert stage.band().contains(r) and not any(r.intersects(c) for c in _controls(host, (top, *rows)))


def test_spin_boxes_combo_boxes_and_text_boxes_count_whole(qapp):
    """Their arrows, drop-down button and clear button are theirs: the stage keeps clear of all of them."""
    host, top, rows, view, stage = _window(qapp, 1300)
    spin, combo, edit = QtWidgets.QSpinBox(), QtWidgets.QComboBox(), QtWidgets.QLineEdit()
    combo.setEditable(True)
    edit.setClearButtonEnabled(True)
    edit.setText("x")
    for i, w in enumerate((spin, combo, edit)):
        rows[1].layout().insertWidget(1 + i, w)
    qapp.processEvents()
    controls = stage._controls(QtCore.QPoint(0, 0))
    for w in (spin, combo, edit):
        whole = QtCore.QRect(w.mapTo(host, QtCore.QPoint(0, 0)), w.size())
        assert whole in controls, type(w).__name__
        assert not [c for c in controls if c != whole and whole.contains(c)], type(w).__name__


def test_the_stage_never_draws_over_khubaibs_speech_bubble(qapp):
    """His bubble can rise into the bars (zoomed in close): what it covers stays the bubble's."""
    from PySide6 import QtGui

    host, top, rows, view, stage = _window(qapp, 1300)
    _kind, r = stage.items()[0]
    bubble = QtWidgets.QWidget(host)
    bubble.setGeometry(r.translated(stage.pos()).adjusted(-4, 12, 4, 60))  # over the lower part of a lantern
    bubble.show()
    host._khubaib_bubble = bubble
    img = QtGui.QImage(stage.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    stage.render(img, QtCore.QPoint(0, 0), QtGui.QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    a = img.convertToFormat(QtGui.QImage.Format_ARGB32)
    alpha = np.frombuffer(a.constBits(), np.uint8).reshape(a.height(), a.bytesPerLine() // 4, 4)[:, :, 3].copy()
    under = bubble.geometry().translated(-stage.pos()).intersected(stage.rect())
    assert alpha[under.top():under.bottom() + 1, under.left():under.right() + 1].max() == 0
    assert alpha[r.top():r.top() + 12, r.left():r.right() + 1].max() > 0  # the lantern above it still shows
    bubble.hide()
    img.fill(0)
    stage.render(img, QtCore.QPoint(0, 0), QtGui.QRegion(), QtWidgets.QWidget.RenderFlag.DrawChildren)
    a = img.convertToFormat(QtGui.QImage.Format_ARGB32)
    alpha = np.frombuffer(a.constBits(), np.uint8).reshape(a.height(), a.bytesPerLine() // 4, 4)[:, :, 3].copy()
    assert alpha[under.top():under.bottom() + 1, under.left():under.right() + 1].max() > 0  # gone: all of it again


def test_items_follow_controls_that_move_inside_a_bar_that_stays_put(qapp):
    """A bar can lay its controls out again a few passes after a change (the tool rail swapping sides), while the band
    itself stays put: the stage places the items again for the controls as they end up."""
    host, top, rows, view, stage = _window(qapp, 1800)
    stage.show()
    qapp.processEvents()
    band = stage.band()
    first = stage.items()[0][1].translated(stage.pos())
    wide = QtWidgets.QPushButton("Wide")
    wide.setFixedWidth(first.right() + 1)  # from the row's left edge to past the first lantern
    rows[0].layout().insertWidget(0, wide)
    timer = QtCore.QElapsedTimer()
    timer.start()
    while timer.elapsed() < 300:  # the bar's own queued layout and show, then the repaints
        qapp.processEvents()
        QtCore.QThread.msleep(10)
    assert stage.band() == band
    covered = QtCore.QRect(wide.mapTo(host, QtCore.QPoint(0, 0)), wide.size())
    assert wide.isVisible() and covered.intersects(first)  # the button stands where the lantern hung
    assert stage.items(), "no room left at all"
    for _k, r in stage.items():
        assert not r.translated(stage.pos()).intersects(covered), f"a lantern at {r} hangs on the moved controls"


def test_no_free_space_no_lanterns(qapp):
    host, top, rows, view, stage = _window(qapp, 900)
    rows[0].layout().insertWidget(5, QtWidgets.QLineEdit(), 100)  # the row's middle is a field now
    qapp.processEvents()
    stage.relayout()
    assert stage.items() == []


def test_present_band_is_the_top_bar(qapp):
    host, top, rows, view, stage = _window(qapp, 1300)
    for r in rows:
        r.hide()
    qapp.processEvents()
    stage.relayout()
    assert stage.band().height() == 54
    assert stage.items() and all(stage.band().contains(r.translated(stage.pos())) for _k, r in stage.items())


def test_click_through_and_never_over_the_view(qapp):
    host, top, rows, view, stage = _window(qapp, 1300)
    assert stage.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
    stage.start_dragon(0.0)
    view_in_stage = view.geometry().translated(-stage.pos())
    for now in (0.0, 0.5, 2.5, 4.5, 9.0):
        assert not stage.dirty_region(now).intersects(view_in_stage)


def test_bats_stay_in_free_space(qapp):
    host, top, rows, view, stage = _window(qapp, 1300, "halloween")
    stage.relayout()
    seen = 0
    for now in np.linspace(0.0, 20.0, 81):
        for r in stage.flyer_rects(float(now)):
            seen += 1
            r = r.translated(stage.pos())
            assert stage.band().contains(r) and not any(r.intersects(c) for c in _controls(host, (top, *rows)))
    assert seen > 0


def test_ground_props(qapp):
    g = fs.GroundProps()
    for decor in ("cny", "raya", "gawai", "halloween", "christmas"):
        g.set_decor(decor)
        assert not g.isHidden() and g.sizeHint().width() > 20 and g.sizeHint().height() == fs.PROP_TALL
    g.set_decor("")
    assert g.isHidden()


@pytest.fixture
def reacting(monkeypatch):
    from postterra_sketchmapper.ui import festive
    monkeypatch.setattr(festive, "reacts", lambda: True)
    monkeypatch.setattr(festive, "_gusts", [])
    monkeypatch.setattr(festive, "_gust_base", 0.0)
    return festive


def _centre(stage, i=0):
    return stage.items()[i][1].center()


def test_hover_pokes_an_item(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300)
    stage.hover(_centre(stage), 1.0)
    assert stage.swing_at(0, 1.25) != 0.0 and stage.swing_at(1, 1.25) == 0.0
    assert stage.swing_at(0, 1.0 + fs.SWING_S + 0.1) == 0.0  # it settles
    stage.hover(_centre(stage), 1.5)  # still over it: no new push
    assert stage.swing_at(0, 1.0 + fs.SWING_S + 0.1) == 0.0
    assert stage.dirty_region(1.25).contains(_centre(stage))


@pytest.mark.parametrize("decor, style", (("cny", "sparks"), ("raya", "sparkles"), ("halloween", "glow"),
                                          ("sakura", "petals"), ("autumn", "leaves")))
def test_click_on_an_item_bursts(qapp, reacting, decor, style):
    host, top, rows, view, stage = _window(qapp, 1300, decor)
    assert stage.click_at(_centre(stage), 2.0)
    assert [b[0] for b in stage.bursts()] == [style] and stage.swing_at(0, 2.2) != 0.0
    assert not stage.effects_region(2.3).isEmpty()
    if decor in ("sakura", "autumn"):
        assert reacting.gust_offset(2.0 + reacting.GUST_S)[0] != 0.0  # a gust of petals or leaves


def test_bursts_end(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300)
    stage.click_at(_centre(stage), 2.0)
    after = 2.0 + fs.EFFECT_S + 0.05
    assert stage.effects_region(after).isEmpty()
    stage.dirty_region(after)
    assert stage.bursts() == []  # forgotten once over


def test_bursts_never_draw_on_a_control(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300)
    stage.click_at(_centre(stage), 2.0)
    controls = QtGui.QRegion()
    for c in _controls(host, (top, *rows)):
        controls += QtGui.QRegion(c.translated(-stage.pos()))
    assert not stage.effects_region(2.4).intersects(controls)


def _press(stage, widget, at_stage):
    from PySide6 import QtGui as G
    g = stage.mapToGlobal(at_stage)
    return G.QMouseEvent(QtCore.QEvent.MouseButtonPress, QtCore.QPointF(widget.mapFromGlobal(g)), QtCore.QPointF(g),
                         QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)


def test_clicks_off_the_items_pass_through(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300)
    button = next(b for b in rows[0].findChildren(QtWidgets.QPushButton) if b.text() == "Fit")
    on_button = button.mapTo(stage, button.rect().center())
    assert not stage.click_at(on_button, 2.0) and stage.bursts() == []
    assert not stage.eventFilter(rows[0], _press(stage, rows[0], on_button))  # the button's press goes on
    assert stage.eventFilter(top, _press(stage, top, _centre(stage)))  # a press on a lantern stops there
    assert stage.bursts()


def test_no_reactions_without_motion(qapp, monkeypatch):
    from postterra_sketchmapper.ui import festive
    monkeypatch.setattr(festive, "reacts", lambda: False)
    host, top, rows, view, stage = _window(qapp, 1300)
    stage.hover(_centre(stage), 1.0)
    assert stage.swing_at(0, 1.25) == 0.0
    assert not stage.click_at(_centre(stage), 2.0) and stage.bursts() == []
    assert not stage.eventFilter(top, _press(stage, top, _centre(stage)))  # the click falls through, as before


def test_halloween_click_lets_the_bats_out(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300, "halloween")
    stage.relayout()
    assert stage.flyer_rects(11.0) == []  # 11 s into the 20 s round: no bats
    stage.click_at(_centre(stage), 10.0)
    assert stage.flyer_rects(11.0)


def test_props_take_clicks(qapp, reacting, monkeypatch):
    from PySide6 import QtGui as G
    seen = []
    monkeypatch.setattr(reacting, "celebrate", lambda win, now, big=False: seen.append(big))
    g = fs.GroundProps()
    g.set_decor("christmas"); g.show(); qapp.processEvents()
    assert not g.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
    at = QtCore.QPointF(g.prop_rects()[0][1].center())
    ev = G.QMouseEvent(QtCore.QEvent.MouseButtonPress, at, QtCore.QPointF(g.mapToGlobal(at.toPoint())),
                       QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(g, ev)
    assert seen == [False] and ev.isAccepted() and g.swing_at(0, reacting.clock().time() + 0.2) != 0.0
    monkeypatch.setattr(reacting, "reacts", lambda: False)
    ev2 = G.QMouseEvent(QtCore.QEvent.MouseButtonPress, at, QtCore.QPointF(g.mapToGlobal(at.toPoint())),
                        QtCore.Qt.LeftButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(g, ev2)
    assert seen == [False]  # no motion: nothing happens


def test_props_fill_the_row(qapp):
    g = fs.GroundProps()
    g.set_decor("christmas")  # shown: taller than they used to be, and wider to match
    assert g.height() == fs.PROP_TALL == 28 and g.sizeHint().height() == 28
    assert all(r.height() == 28 for _k, r in g.prop_rects())
    assert g.sizeHint().width() > sum(fs.art.SIZES[k][0] for k in fs.GROUND["christmas"])
    g.set_decor("")  # hidden: they keep the room they always kept, so everyday themes have the row they had
    assert g.height() == fs.PROP_HEIGHT == 22


def test_raya_hangs_three_ketupat_of_different_sizes(qapp):
    host, top, rows, view, stage = _window(qapp, 1300, "raya")
    kinds = [k for k, _r in stage.items()]
    assert sorted(kinds) == sorted(fs.HANGING["raya"]) and len(kinds) == 3
    assert len({r.height() for _k, r in stage.items()}) == 3


def test_a_click_spins_a_ketupat(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300, "raya")
    assert stage.twirl_at(0, 2.0) == 1.0
    assert stage.click_at(_centre(stage), 2.0)
    turns = [stage.twirl_at(0, 2.0 + k * 0.05) for k in range(1, int(fs.TWIRL_S / 0.05))]
    assert min(turns) < -0.5 and all(-1.0 <= v <= 1.0 for v in turns)  # it turns right round
    assert stage.twirl_at(0, 2.0 + fs.TWIRL_S + 0.05) == 1.0 and stage.twirl_at(1, 2.3) == 1.0
    assert [b[0] for b in stage.bursts()] == ["sparkles"]
    assert stage.dirty_region(2.4).contains(_centre(stage))


def test_the_welcome_spins_every_ketupat(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300, "raya")
    stage.celebrate(5.0, big=True)
    assert all(min(stage.twirl_at(i, 5.0 + k * 0.05) for k in range(1, 40)) < 0.0 for i in range(len(stage.items())))


def test_gawai_hangs_tassels_and_has_a_sape(qapp):
    host, top, rows, view, stage = _window(qapp, 1300, "gawai")
    assert [k for k, _r in stage.items()] == ["tassel", "tassel", "tassel"]
    assert fs.GROUND["gawai"] == ("rice", "sape", "tajau") and fs.FLYERS["gawai"] == ("hornbill",)


def test_a_click_on_a_tassel_lets_the_hornbill_out_and_shimmers_the_beads(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300, "gawai")
    beads = reacting.BeadStrip(top)
    beads.setGeometry(0, top.height() - beads.HEIGHT, top.width(), beads.HEIGHT)
    beads.show()
    now = 10.0  # between the hornbill's own rounds
    assert stage.flyer_rects(now + 1.0) == []
    assert stage.click_at(_centre(stage), now)
    flying = stage.flyers(now + 1.5)
    assert [k for k, _r in flying] == ["hornbill"]
    assert flying[0][1].size() == QtCore.QSize(*fs.art.SIZES["hornbill"])
    assert beads.shimmering(now + 0.3) and [b[0] for b in stage.bursts()] == ["sparkles"]
    assert stage.dirty_region(now + 1.5).intersects(flying[0][1])


def test_the_welcome_lets_the_hornbill_out(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300, "gawai")
    stage.celebrate(30.0, big=True)
    assert [k for k, _r in stage.flyers(31.5)] == ["hornbill"]


def test_the_sape_rings_when_it_wobbles(qapp, reacting):
    g = fs.GroundProps()
    g.set_decor("gawai")
    i = [k for k, _r in g.prop_rects()].index("sape")
    assert g.pluck_at(i, 5.0) == 0.0
    g.celebrate(5.0)
    assert g.pluck_at(i, 5.2) > 0.5 and g.pluck_at(i, 5.0 + fs.SWING_S + 0.1) == 0.0


class _StillClock:
    """The festive clock held at 2 s: inside the flyers' own 20 s round."""
    def time(self):
        return 2.0

    def pointer(self):
        return None

    def sync(self):
        pass


def test_nothing_moves_on_low_graphics(qapp, monkeypatch):
    """Graphics Low (or Balanced) with animations on: the band and the props draw as with animations off, never a
    hornbill or a dragon caught mid-flight."""
    from postterra_sketchmapper.ui import festive, motion
    host, top, rows, view, stage = _window(qapp, 1300, "gawai")
    g = fs.GroundProps()
    g.set_decor("gawai")
    g.resize(g.sizeHint())
    monkeypatch.setattr(fs, "_clock", lambda: _StillClock())
    assert stage.flyers(2.0)  # the hornbill would be out
    monkeypatch.setattr(festive, "reacts", lambda: False)
    was = motion.enabled()
    try:
        motion.set_enabled(True, remember=False)
        low = stage.grab().toImage(), g.grab().toImage()
        motion.set_enabled(False, remember=False)
        off = stage.grab().toImage(), g.grab().toImage()
    finally:
        motion.set_enabled(was, remember=False)
    assert low[0] == off[0] and low[1] == off[1]


def test_more_clicks_never_send_the_hornbill_back(qapp, reacting):
    host, top, rows, view, stage = _window(qapp, 1300, "gawai")
    stage.click_at(_centre(stage), 10.0)
    first = stage.flyers(10.5)[0][1].x()
    stage.click_at(_centre(stage, 1), 11.0)  # while it is still flying
    stage.celebrate(11.2)
    assert stage.flyers(11.5)[0][1].x() > first  # it flies on
    assert stage.flyers(10.0 + fs.BAT_PASS_S + 0.1) == []
    stage.click_at(_centre(stage), 17.0)  # gone: a click sends it again
    assert stage.flyers(17.5)


def test_the_hornbill_is_outlined_on_a_dark_backdrop(qapp, reacting, monkeypatch):
    host, top, rows, view, stage = _window(qapp, 1300, "gawai")
    stage.relayout()
    monkeypatch.setattr(fs, "_clock", lambda: _StillClock())
    assert stage.flyers(2.0)
    seen, real = [], fs.art.paint

    def paint(p, kind, rect, t, **kw):
        seen.append((kind, bool(kw.get("glow"))))
        real(p, kind, rect, t, **kw)

    monkeypatch.setattr(fs.art, "paint", paint)
    for dark in (True, False):
        monkeypatch.setattr(fs, "_dark", lambda d=dark: d)
        seen.clear()
        stage.grab()
        assert [g for k, g in seen if k == "hornbill"] == [dark]
