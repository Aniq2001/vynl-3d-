"""The theme to wear today: the festival's in its month, else the person's own; a hand pick keeps until the next."""
from datetime import date

from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import festive_calendar as fc
from postterra_sketchmapper.ui import theme as th


def _own(pid="ocean"):
    ap.save_active(ap.preset(pid))


def test_it_is_on_by_default():
    assert ap.follows_festivals() is True


def test_a_festival_month_wears_its_theme():
    _own()
    assert ap.theme_now(date(2026, 12, 9)) == (ap.preset("christmas"), "christmas")
    assert ap.theme_now(date(2027, 7, 15)) == (ap.preset("ocean"), None)


def test_a_hand_picked_theme_stays_until_the_next_festival():
    _own()
    ap.keep_own_this_season(date(2026, 12, 9))
    assert ap.theme_now(date(2026, 12, 31)) == (ap.preset("ocean"), None)
    assert ap.theme_now(date(2027, 2, 1))[1] == "cny"


def test_the_tick_turns_it_off_and_back_on_at_once():
    _own()
    ap.set_follows_festivals(False)
    assert ap.follows_festivals() is False and ap.theme_now(date(2026, 12, 9)) == (ap.preset("ocean"), None)
    ap.keep_own_this_season(date(2026, 12, 9))
    ap.set_follows_festivals(True)  # on again: this month's festival shows at once
    assert ap.theme_now(date(2026, 12, 9))[1] == "christmas"


def test_high_contrast_is_never_replaced():
    ap.save_active(th.contrast_theme())
    for _pid, day in fc.festival_days(2027):
        t, pid = ap.theme_now(day)
        assert pid is None and th.is_contrast(t), day


def test_today_is_the_day_tests_see(monkeypatch):
    _own()
    assert ap.theme_now()[1] is None  # conftest: 2027-07-15
    monkeypatch.setenv(fc.ENV, "2026-12-09")
    assert ap.theme_now()[1] == "christmas"
