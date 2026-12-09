"""Festive themes follow the calendar: the theme picker's tick, and the window wearing the theme of the day."""
from PySide6 import QtGui

from postterra_sketchmapper.ui import appearance as ap


def test_the_theme_picker_has_the_follow_the_festivals_tick(qapp):
    from postterra_sketchmapper.ui.theme_picker import ThemePicker

    picker = ThemePicker(None, ap.preset("light"), following=False)
    try:
        act = picker.findChild(QtGui.QAction, "FollowFestivals")
        assert act is not None and act.isCheckable() and not act.isChecked()
        assert act.text() == "Follow the festivals" and "Hari Raya" in act.toolTip()
        names = [a.text() for a in picker.actions()]
        assert names.index("Follow the festivals") < names.index("Customize theme…")
        seen = []
        picker.followToggled.connect(seen.append)
        act.trigger()
        assert seen == [True]
    finally:
        picker.deleteLater()


# ------------------------------------------------------------------ the window wears the theme of the day
class _Win:
    """MainWindow's calendar methods on a stand-in that records the themes it wears (building the real window needs
    the 3D view; the self-test checks that one)."""

    def __init__(self):
        from postterra_sketchmapper import gui

        cls = gui.MainWindow
        self._remember = cls._remember_theme.__get__(self)
        self.follow_calendar = cls.follow_calendar.__get__(self)
        self.set_follow_festivals = cls.set_follow_festivals.__get__(self)
        self.worn = []
        theme, self._calendar_pid = ap.theme_now()  # as MainWindow.__init__ starts
        self.apply_ui_theme(theme, by_calendar=self._calendar_pid is not None)

    def _remember_theme(self, theme, by_calendar):
        return self._remember(theme, by_calendar)

    def apply_ui_theme(self, theme, by_calendar=False):
        self.worn.append(theme)
        self._remember_theme(theme, by_calendar)


def _opened_on(monkeypatch, day, own="ocean"):
    monkeypatch.setenv("POSTTERRA_TODAY", day)
    ap.save_active(ap.preset(own))
    return _Win()


def test_a_window_opened_in_december_wears_christmas(monkeypatch):
    w = _opened_on(monkeypatch, "2026-12-09")
    assert w.worn == [ap.preset("christmas")] and w._calendar_pid == "christmas"


def test_the_calendar_theme_is_never_saved_as_their_own(monkeypatch):
    _opened_on(monkeypatch, "2026-12-09")
    assert ap.load_active() == ap.preset("ocean")


def test_a_window_left_open_follows_the_new_month(monkeypatch):
    w = _opened_on(monkeypatch, "2026-12-31")
    monkeypatch.setenv("POSTTERRA_TODAY", "2027-01-02")
    w.follow_calendar()
    assert w.worn[-1] == ap.preset("ocean") and w._calendar_pid is None
    w.follow_calendar()  # the same day again: nothing to change
    assert len(w.worn) == 2
    monkeypatch.setenv("POSTTERRA_TODAY", "2027-02-01")
    w.follow_calendar()
    assert w.worn[-1] == ap.preset("cny")


def test_a_hand_picked_theme_stays_this_month(monkeypatch):
    w = _opened_on(monkeypatch, "2026-12-09")
    w.apply_ui_theme(ap.preset("dark"))
    w.follow_calendar()
    assert w.worn[-1] == ap.preset("dark") and ap.load_active() == ap.preset("dark") and w._calendar_pid is None
    monkeypatch.setenv("POSTTERRA_TODAY", "2027-02-01")  # the next festival
    w.follow_calendar()
    assert w.worn[-1] == ap.preset("cny")


def test_picking_the_shown_festival_changes_nothing(monkeypatch):
    """In the picker, or put back by the Theme studio's Undo changes: Christmas never becomes their own theme."""
    w = _opened_on(monkeypatch, "2026-12-09")
    w.apply_ui_theme(ap.preset("christmas"))
    assert ap.load_active() == ap.preset("ocean") and w._calendar_pid == "christmas"
    monkeypatch.setenv("POSTTERRA_TODAY", "2027-01-02")
    w.follow_calendar()
    assert w.worn[-1] == ap.preset("ocean")


def test_turning_the_tick_off_brings_their_own_theme_back(monkeypatch):
    w = _opened_on(monkeypatch, "2026-12-09")
    w.set_follow_festivals(False)
    assert w.worn[-1] == ap.preset("ocean") and not ap.follows_festivals()
    w.set_follow_festivals(True)
    assert w.worn[-1] == ap.preset("christmas")
