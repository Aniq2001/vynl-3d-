"""The festive stage over the top band and the props in the status row: never on a control or the 3D view."""
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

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
        assert not g.isHidden() and g.sizeHint().width() > 20 and g.sizeHint().height() == 22
    g.set_decor("")
    assert g.isHidden()
