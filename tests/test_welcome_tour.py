"""The welcome tour (ui/welcome_tour.py): shown once to a new user only, Khubaib's card walks through the basics, it
never covers the work or takes the keyboard, it can be skipped and opened again from Help."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import welcome_tour as wt


# ---------------------------------------------------------------------------------------------- who is new
def _ini(tmp_path, name="settings.ini", **values):
    s = QtCore.QSettings(str(tmp_path / name), QtCore.QSettings.IniFormat)
    for k, v in values.items():
        s.setValue(k.replace("__", "/"), v)
    s.sync()
    return s


def test_a_fresh_profile_is_new_and_that_is_remembered(tmp_path):
    s = _ini(tmp_path)
    assert wt.judge(s, old=None, data_dirs=[tmp_path / "data"]) == wt.NEW
    assert s.value(wt.STATE_KEY) == wt.NEW
    assert wt.should_pop(s)


def test_the_key_every_first_start_writes_does_not_count(tmp_path):
    s = _ini(tmp_path, migrated_from_old_name=True)  # store.settings() writes it on its first call (the start card)
    assert wt.judge(s, old=None, data_dirs=[]) == wt.NEW


@pytest.mark.parametrize("key", ["recent", "panels__left_open", "ui_theme", "khubaib__new_designs", "theme"])
def test_any_earlier_setting_means_an_existing_user(tmp_path, key):
    s = _ini(tmp_path, migrated_from_old_name=True, **{key: "x"})
    assert wt.judge(s, old=None, data_dirs=[]) == wt.EXISTING
    assert not wt.should_pop(s)


def test_the_old_vynl_3d_settings_mean_an_existing_user(tmp_path):
    old = _ini(tmp_path, "old.ini", recent="C:/x.ptsm")
    assert wt.judge(_ini(tmp_path), old=old, data_dirs=[]) == wt.EXISTING


def test_app_data_from_before_means_an_existing_user(tmp_path):
    data = tmp_path / "data"
    (data / "stickers").mkdir(parents=True)
    assert wt.judge(_ini(tmp_path, "a.ini"), old=None, data_dirs=[data]) == wt.EXISTING


def test_an_app_data_folder_with_only_the_rename_marker_is_still_new(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / ".migrated").write_text("copied\n")
    old_data = tmp_path / "Vynl 3D"  # never there
    assert wt.judge(_ini(tmp_path), old=None, data_dirs=[data, old_data]) == wt.NEW


def test_the_old_app_data_folder_means_an_existing_user(tmp_path):
    old_data = tmp_path / "Vynl 3D"
    old_data.mkdir()
    (old_data / "library.json").write_text("{}")
    assert wt.judge(_ini(tmp_path), old=None, data_dirs=[tmp_path / "none", old_data]) == wt.EXISTING


@pytest.mark.parametrize("kept", [wt.NEW, wt.SHOWN, wt.DONE, wt.SKIPPED, wt.EXISTING])
def test_the_judgement_is_made_once(tmp_path, kept):
    s = _ini(tmp_path, **{"welcome__state": kept})
    s.setValue("recent", "C:/later.ptsm")  # used since: changes nothing
    assert wt.judge(s, old=None, data_dirs=[]) == kept
    assert wt.should_pop(s) == (kept == wt.NEW)


def test_the_profile_folders_follow_postterra_home(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    assert wt.data_dirs() == [tmp_path / "home" / "data"]
    assert wt.old_settings() is None  # a test profile never looks at the real old one
    assert not (tmp_path / "home" / "data").exists(), "judging must not make the folder it looks at"


# ---------------------------------------------------------------------------------------------- the steps
def test_the_steps_cover_what_a_newcomer_needs():
    steps = wt.steps()
    words = " ".join(f"{s.title} {s.words} {s.try_text}" for s in steps)
    for must in ("wheel", "orbit", "Right-drag", "Rectangle", "scan", "3D model", "Push/Pull", "material", "Sticker",
                 "map", "Ctrl+S", "PTSM", "GDB", "SLPK", "OBJ", "KMZ", "DAE", "SKP", "Help › Welcome tour"):
        assert must.lower() in words.lower(), must
    assert 6 <= len(steps) <= 10
    assert steps[0].key == "hello" and steps[-1].key == "ready"
    assert "Skip" in steps[0].words or "skip" in steps[0].words
    assert len({s.key for s in steps}) == len(steps)
    for s in steps:  # short enough to read at a glance
        assert len(s.words) <= 330, (s.key, len(s.words))


# ---------------------------------------------------------------------------------------------- a stand-in window
class Host(QtWidgets.QMainWindow):
    """What the tour uses of the main window: the 3D view (a plain widget here), its free middle, the tool rail and
    the tray buttons, the top bar's ☰ and palette buttons, the Workflow card and the project."""

    def __init__(self, size=(1366, 768), cover=(330, 260)):
        super().__init__()
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        lay = QtWidgets.QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        self.rail = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(self.rail)
        self.tool_actions, self.tray_actions = {}, {}
        self.chosen = []
        for mode in ("select", "rect", "pushpull", "paint"):
            act = QtGui.QAction(mode, self, checkable=True)
            act.triggered.connect(lambda _=False, m=mode: self._choose(m))
            self.tool_actions[mode] = act
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            rl.addWidget(b)
        view = QtWidgets.QWidget()
        view.setMinimumSize(200, 200)
        lay.addWidget(self.rail)
        lay.addWidget(view, 1)
        self.tray = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(self.tray)
        self.opened = []
        for key in ("designs", "materials", "modelinfo"):
            act = QtGui.QAction(key, self, checkable=True)
            self.tray_actions[key] = act
            b = QtWidgets.QToolButton()
            b.setDefaultAction(act)
            tl.addWidget(b)
        lay.addWidget(self.tray)
        self.top_bar = SimpleNamespace(menu_btn=QtWidgets.QToolButton(self), theme_btn=QtWidgets.QToolButton(self))
        self.top_bar.menu_btn.setGeometry(4, 4, 30, 30)
        self.top_bar.theme_btn.setGeometry(size[0] - 120, 4, 30, 30)
        self.dock = QtWidgets.QWidget(view)  # the Workflow card floats over the view
        dl = QtWidgets.QVBoxLayout(self.dock)
        dl.addWidget(QtWidgets.QPushButton("Import 3D model…"))
        dl.addWidget(QtWidgets.QPushButton("Open a scan… (LAS, LAZ, BIN, OBJ)"))
        self.dock.setGeometry(10, 10, cover[0] - 20, 300)
        self.plotter = SimpleNamespace(interactor=view, camera=SimpleNamespace(position=(10.0, -20.0, 12.0),
                                                                               focal_point=(0.0, 0.0, 0.0)))
        self.project = SimpleNamespace(buildings=[], models=[], _undo=[],
                                       location=SimpleNamespace(is_set=lambda: False))
        self.click_mode = "select"
        self.is_presenting = False
        self._cover = cover
        self.located = self.saved = 0
        self.resize(*size)

    def _choose(self, mode):
        self.chosen.append(mode)
        self.click_mode = mode

    def free_view_rect(self):
        g = self.plotter.interactor.geometry()
        left, right = self._cover
        return QtCore.QRect(g.left() + left, g.top(), max(1, g.width() - left - right), g.height())

    def open_panel(self, key, toggle=False):
        self.opened.append(key)
        self.tray_actions[key].setChecked(True)

    def ask_location(self):
        self.located += 1

    def save_project(self):
        self.saved += 1

    def _outfit(self):
        return ""

    def resizeEvent(self, e):
        super().resizeEvent(e)
        wt.relayout(self)


def settle(ms=30):
    app = QtWidgets.QApplication.instance()
    end = QtCore.QDeadlineTimer(ms)
    while not end.hasExpired():
        app.processEvents()
        QtCore.QThread.msleep(5)


@pytest.fixture
def host(qapp):
    made = []

    def make(**kw):
        h = Host(**kw)
        h.show()
        settle()
        made.append(h)
        return h

    yield make
    for h in made:
        t = getattr(h, "_welcome_tour", None)
        if t is not None:
            t.close()
        h.close()
        h.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    qapp.processEvents()


def _tour(h):
    return h._welcome_tour


# ---------------------------------------------------------------------------------------------- pop-up or not
def test_a_new_user_gets_the_tour_and_it_is_remembered_as_shown(host):
    h = host()
    assert wt.state() == wt.NEW or wt.judge() == wt.NEW  # the test profile is fresh
    assert wt.welcome_new_user(h, wt.NEW)
    settle()
    t = _tour(h)
    assert t.is_open and t.index == 0 and t.card.isVisible()
    assert wt.state() == wt.SHOWN, "closing the app mid-tour must not bring it back next time"


@pytest.mark.parametrize("judged", [wt.EXISTING, wt.SHOWN, wt.DONE, wt.SKIPPED])
def test_nobody_else_gets_the_pop_up(host, judged):
    h = host()
    assert not wt.welcome_new_user(h, judged)
    assert getattr(h, "_welcome_tour", None) is None or not h._welcome_tour.is_open


def test_help_opens_it_for_anyone_from_the_start(host):
    h = host()
    wt.set_state(wt.DONE)
    wt.open_tour(h)
    t = _tour(h)
    assert t.is_open and t.index == 0
    t.go(4)
    wt.open_tour(h)  # again: from the first step
    assert t.index == 0


def test_skip_closes_everything_and_is_remembered(host):
    h = host()
    wt.welcome_new_user(h, wt.NEW)
    t = _tour(h)
    t.next()
    t.card.skip_btn.click()
    settle()
    assert not t.is_open and not t.card.isVisible() and not t.ring.isVisible()
    assert wt.state() == wt.SKIPPED


def test_walking_to_the_end_finishes_it(host):
    h = host()
    wt.welcome_new_user(h, wt.NEW)
    t = _tour(h)
    seen = []
    while t.is_open:
        seen.append(t.step.key)
        t.card.next_btn.click()
        settle(5)
    assert seen == [s.key for s in wt.steps()]
    assert wt.state() == wt.DONE


def test_back_goes_back_and_the_first_step_has_no_back(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    assert not t.card.back_btn.isVisible()
    t.next()
    t.next()
    t.card.back_btn.click()
    assert t.index == 1


# ---------------------------------------------------------------------------------------------- never in the way
@pytest.mark.parametrize("size", [(1366, 768), (1280, 720), (1920, 1080), (1100, 650)])
def test_the_card_sits_in_a_corner_of_the_free_view_and_inside_the_window(host, size):
    h = host(size=size)
    wt.open_tour(h)
    t = _tour(h)
    parent = t.card.parentWidget()
    for i in range(len(wt.steps())):
        t.go(i)
        settle(5)
        card = t.card.geometry()
        assert parent.rect().contains(card), (size, i, card)
        free = h.free_view_rect()
        assert not card.contains(free.center()), "the card must never cover the middle of the view"
        assert card.top() <= free.top() + wt.MARGIN, "a top corner: drawing happens lower down"
        if size == (1920, 1080):  # room enough: the top-right corner of the free view
            assert free.contains(card), (size, i, card, free)
            assert card.right() == free.right() - wt.MARGIN, (card, free)


def test_the_card_follows_a_resize(host):
    h = host(size=(1600, 900))
    wt.open_tour(h)
    t = _tour(h)
    h.resize(1300, 760)
    settle()
    assert h.free_view_rect().contains(t.card.geometry())


def test_the_tour_never_takes_the_keyboard_or_blocks_the_window(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    assert not t.card.isWindow() and t.card.windowModality() == Qt.NonModal
    for b in t.card.findChildren(QtWidgets.QAbstractButton):
        assert b.focusPolicy() == Qt.NoFocus, b.text()
    assert t.ring.testAttribute(Qt.WA_TransparentForMouseEvents)
    assert QtWidgets.QApplication.activeModalWidget() is None


def test_the_card_can_be_dragged_out_of_the_way_and_stays_in_the_window(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    start = t.card.pos()
    QtWidgets.QApplication.sendEvent(t.card, QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress, QtCore.QPointF(20, 60), t.card.mapToGlobal(QtCore.QPointF(20, 60)),
        Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    QtWidgets.QApplication.sendEvent(t.card, QtGui.QMouseEvent(
        QtCore.QEvent.MouseMove, QtCore.QPointF(-5000, 60), t.card.mapToGlobal(QtCore.QPointF(-5000, 60)),
        Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    QtWidgets.QApplication.sendEvent(t.card, QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease, QtCore.QPointF(-5000, 60), t.card.mapToGlobal(QtCore.QPointF(-5000, 60)),
        Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
    assert t.card.x() < start.x() and t.card.x() >= 0
    t.next()  # the next step leaves it where it was put
    assert t.card.x() < start.x()


def test_present_hides_the_tour_and_leaving_brings_it_back(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    t.go(2)
    h.is_presenting = True
    t.poll()
    assert not t.card.isVisible() and not t.ring.isVisible()
    h.is_presenting = False
    t.poll()
    assert t.card.isVisible() and t.ring.isVisible()


# ---------------------------------------------------------------------------------------------- pointing and doing
def _index(key):
    return [s.key for s in wt.steps()].index(key)


def _button_for(h, act):
    return next(b for b in h.findChildren(QtWidgets.QToolButton) if b.defaultAction() is act)


def test_the_ring_shows_the_button_being_talked_about(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    t.go(_index("draw"))
    settle()
    b = _button_for(h, h.tool_actions["rect"])
    at = QtCore.QRect(b.mapTo(h, QtCore.QPoint(0, 0)), b.size())
    assert t.ring.isVisible() and t.ring.geometry().contains(at)
    assert t.ring.geometry().width() < at.width() + 40, "the ring hugs the button, it is no overlay"
    t.go(_index("push"))
    settle()
    b = _button_for(h, h.tool_actions["pushpull"])
    assert t.ring.geometry().contains(QtCore.QRect(b.mapTo(h, QtCore.QPoint(0, 0)), b.size()))


def test_the_open_step_points_at_the_workflow_cards_scan_button(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    t.go(_index("open"))
    settle()
    scan = next(b for b in h.dock.findChildren(QtWidgets.QPushButton) if b.text().startswith("Open a scan"))
    assert t.ring.geometry().contains(QtCore.QRect(scan.mapTo(h, QtCore.QPoint(0, 0)), scan.size()))
    h.dock.hide()  # the Workflow card folded away: no ring round nothing
    t.poll()
    assert not t.ring.isVisible()


def test_steps_with_no_target_show_no_ring(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    t.go(_index("look"))
    settle()
    assert not t.ring.isVisible()


def test_the_step_buttons_do_the_thing(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    t.go(_index("draw"))
    t.card.act_btn.click()
    settle()
    assert h.chosen[-1] == "rect"
    t.go(_index("push"))
    t.card.act_btn.click()
    settle()
    assert h.chosen[-1] == "pushpull"
    t.go(_index("decorate"))
    t.card.act_btn.click()
    settle()
    assert h.opened[-1] == "materials"
    t.go(_index("map"))
    t.card.act_btn.click()
    settle()
    assert h.located == 1
    t.go(_index("save"))
    t.card.act_btn.click()
    settle()
    assert h.saved == 1
    t.go(_index("look"))
    assert not t.card.act_btn.isVisible()


def test_try_it_ticks_when_the_user_does_it(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    t.go(_index("look"))
    assert not t.tried
    h.plotter.camera.position = (30.0, -5.0, 9.0)  # the user turned the view
    t.poll()
    assert t.tried and "✓" in t.card.try_label.text()
    t.go(_index("draw"))
    assert not t.tried
    h.project.buildings.append(object())
    t.poll()
    assert t.tried
    t.go(_index("push"))
    h.project._undo.append({})  # a change, but not with Push/Pull
    t.poll()
    assert not t.tried
    h.click_mode = "pushpull"
    h.project._undo.append({})
    t.poll()
    assert t.tried
    t.go(_index("map"))
    h.project.location = SimpleNamespace(is_set=lambda: True)
    t.poll()
    assert t.tried


def test_khubaib_leads_it_from_the_card(host):
    h = host()
    wt.open_tour(h)
    t = _tour(h)
    pic = t.card.picture.pixmap()
    assert pic is not None and not pic.isNull()
    img = pic.toImage()
    assert img.hasAlphaChannel() and img.pixelColor(0, 0).alpha() == 0, "his cut-out, not a white box"
    assert "Khubaib" in t.card.title.text()


def test_the_card_reads_well_in_every_theme(host):
    from postterra_sketchmapper.ui import appearance as ap
    from postterra_sketchmapper.ui import theme as th

    h = host()
    wt.open_tour(h)
    t = _tour(h)
    was = th.active()
    try:
        for pid in ("light", "dark", "contrast", "christmas", "cny", "halloween", "raya", "gawai", "sakura", "autumn"):
            th.set_active(th.contrast_theme() if pid == "contrast" else ap.preset(pid))
            t.retint()
            fill, text = t.card.colours()
            assert ap.contrast(fill.name(), text.name()) >= 4.5, pid
    finally:
        th.set_active(was)


def test_the_longest_step_fits_a_small_screen(host):
    h = host(size=(1280, 720))
    wt.open_tour(h)
    t = _tour(h)
    free = h.free_view_rect()
    for i in range(len(wt.steps())):
        t.go(i)
        settle(5)
        assert t.card.height() <= free.height() * 0.75, (i, t.card.height(), free.height())
        for label in (t.card.title, t.card.words, t.card.try_label):  # no line cut off at the width it has
            if label.isVisible():
                assert label.height() >= label.heightForWidth(label.width()) - 1, (i, label.objectName())


# ---------------------------------------------------------------------------------------------- the real start
_START = textwrap.dedent("""
    import os, sys
    from PySide6 import QtCore, QtWidgets
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui import welcome_tour as wt

    def fake_exec(*_a):
        app = QtWidgets.QApplication.instance()
        for _ in range(60):
            app.processEvents()
            QtCore.QThread.msleep(10)
        win = next(w for w in app.topLevelWidgets() if isinstance(w, gui.MainWindow))
        t = getattr(win, "_welcome_tour", None)
        acts = [a.text() for a in win.main_menu.actions() if a.menu() is not None and "Help" in a.text()]
        help_menu = next(a.menu() for a in win.main_menu.actions() if a.menu() is not None and "Help" in a.text())
        names = [a.text() for a in help_menu.actions()]
        bubble = getattr(win, "_khubaib_bubble", None)
        print("RESULT", bool(t and t.is_open), wt.state(), any("Welcome tour" in n for n in names),
              bool(bubble and bubble.speaking), flush=True)
        win._may_close = lambda: True
        win.close()
        return 0

    QtWidgets.QApplication.exec = fake_exec
    gui.main(["postterra"])
""")


def _start(home: Path, settings: dict | None = None) -> list:
    home.mkdir(parents=True, exist_ok=True)
    if settings:
        s = QtCore.QSettings(str(home / "settings.ini"), QtCore.QSettings.IniFormat)
        for k, v in settings.items():
            s.setValue(k, v)
        s.sync()
        del s
    env = dict(os.environ, POSTTERRA_HOME=str(home), QT_QPA_PLATFORM="offscreen", POSTTERRA_TODAY="2027-07-15")
    out = subprocess.run([sys.executable, "-c", _START], capture_output=True, text=True, timeout=240, env=env,
                         cwd=str(Path(__file__).resolve().parent.parent))
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
    assert lines, out.stdout[-2000:] + out.stderr[-3000:]
    return lines[-1].split()[1:]


def test_a_fresh_profile_sees_the_tour_at_its_first_start_only(tmp_path):
    home = tmp_path / "fresh"
    assert _start(home) == ["True", wt.SHOWN, "True", "False"]  # the card speaks for Khubaib: no second bubble
    assert _start(home) == ["False", wt.SHOWN, "True", "True"]  # the next start: Khubaib's usual hello, no tour


def test_an_existing_user_never_sees_it_pop_up_after_the_update(tmp_path):
    got = _start(tmp_path / "old", {"recent": ["C:/designs/house.ptsm"], "panels/left_open": True})
    assert got == ["False", wt.EXISTING, "True", "True"]
