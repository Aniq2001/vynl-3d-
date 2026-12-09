"""Which festival owns a day: each festive theme shows in its festival's own month."""
from datetime import date

import pytest

from postterra_sketchmapper.ui import festive_calendar as fc


def test_hari_raya_matches_malaysias_published_days():
    assert fc.hari_raya(2027) == [date(2027, 3, 10)]
    assert fc.hari_raya(2028) == [date(2028, 2, 27)]
    assert fc.hari_raya(2033) == [date(2033, 1, 3), date(2033, 12, 23)]  # two in one year


def test_chinese_new_year_comes_from_the_list():
    assert fc.CNY[2027] == date(2027, 2, 6) and fc.CNY[2040] == date(2040, 2, 12)
    assert sorted(fc.CNY) == list(range(2026, 2041))


@pytest.mark.parametrize("day, pid", [
    (date(2026, 12, 9), "christmas"), (date(2027, 2, 1), "cny"), (date(2027, 2, 28), "cny"),
    (date(2027, 3, 1), "raya"), (date(2027, 4, 15), "sakura"), (date(2027, 4, 30), "sakura"),
    (date(2027, 5, 15), None), (date(2027, 6, 30), "gawai"), (date(2027, 11, 1), "autumn"),
    (date(2027, 11, 30), "autumn"),
    (date(2027, 10, 1), "halloween"), (date(2027, 9, 15), None), (date(2027, 12, 1), "christmas"),
    (date(2030, 2, 4), "cny"), (date(2030, 2, 5), "raya"),  # shared month: the nearer day
    (date(2029, 2, 14), "cny"),  # a tie: the earlier festival
    (date(2033, 12, 24), "raya"), (date(2033, 12, 25), "christmas"),
    (date(2041, 2, 1), None),  # past the Chinese New Year list
])
def test_each_festival_owns_its_month(day, pid):
    assert fc.festival_on(day) == pid


def test_festival_days_are_in_order():
    assert fc.festival_days(2027) == [("cny", date(2027, 2, 6)), ("raya", date(2027, 3, 10)),
                                      ("sakura", date(2027, 4, 1)), ("gawai", date(2027, 6, 1)), ("halloween", date(2027, 10, 31)),
                                      ("autumn", date(2027, 11, 1)), ("christmas", date(2027, 12, 25))]


def test_season_names_the_festival_and_its_month():
    assert fc.season(date(2026, 12, 9)) == "christmas:2026-12" and fc.season(date(2027, 5, 1)) is None
    assert fc.season(date(2033, 12, 24)) != fc.season(date(2033, 12, 25))


def test_a_fixed_date_for_tests(monkeypatch):
    monkeypatch.setenv(fc.ENV, "2027-07-15")
    assert fc.today() == date(2027, 7, 15)


def test_a_bad_fixed_date_falls_back_to_today(monkeypatch):
    monkeypatch.setenv(fc.ENV, "15/07/2027")
    assert fc.today() == date.today()
