"""Which festival owns a day: each festive theme shows in its festival's own month, from the 1st to the last day.

Gawai, Halloween and Christmas fall on the same day every year; Sakura (cherry blossom, no festival) has April and Autumn November. Chinese New Year comes from a list (checked against
published tables). Hari Raya Aidilfitri is 1 Syawal of the arithmetic Islamic calendar: it gives Malaysia's published
days (10 Mar 2027, 27 Feb 2028) and stays within a day after them, which only matters when two festivals share a
month. Then each day goes to the festival whose day is nearer, a tie to the earlier one. No Qt here.
"""
from __future__ import annotations

import math
import os
from datetime import date

ENV = "POSTTERRA_TODAY"  # YYYY-MM-DD: the day tests and the self-test see

CNY = {
    2026: date(2026, 2, 17), 2027: date(2027, 2, 6), 2028: date(2028, 1, 26), 2029: date(2029, 2, 13),
    2030: date(2030, 2, 3), 2031: date(2031, 1, 23), 2032: date(2032, 2, 11), 2033: date(2033, 1, 31),
    2034: date(2034, 2, 19), 2035: date(2035, 2, 8), 2036: date(2036, 1, 28), 2037: date(2037, 2, 15),
    2038: date(2038, 2, 4), 2039: date(2039, 1, 24), 2040: date(2040, 2, 12),
}
FIXED = (("sakura", 4, 1), ("gawai", 6, 1), ("halloween", 10, 31), ("autumn", 11, 1), ("christmas", 12, 25))
# Sakura: all April; Autumn: all November


def _syawal_first(islamic_year: int) -> date:
    """1 Syawal (month 10) of *islamic_year* in the arithmetic Islamic calendar."""
    jd = 1 + math.ceil(29.5 * 9) + (islamic_year - 1) * 354 + (3 + 11 * islamic_year) // 30 + 1948439.5 - 1
    return date.fromordinal(int(jd - 1721424.5))


def hari_raya(year: int) -> list[date]:
    """The Hari Raya Aidilfitri days falling in *year* (none, one, or two as in 2033)."""
    return [d for d in (_syawal_first(y) for y in (year - 580, year - 579, year - 578)) if d.year == year]


def festival_days(year: int) -> list[tuple[str, date]]:
    """(festive preset id, its day) of every festival in *year*, in order."""
    days = [(pid, date(year, m, d)) for pid, m, d in FIXED]
    if year in CNY:
        days.append(("cny", CNY[year]))
    days += [("raya", d) for d in hari_raya(year)]
    return sorted(days, key=lambda e: e[1])


def _owner(day: date) -> tuple[str, date] | None:
    here = [e for e in festival_days(day.year) if e[1].month == day.month]
    if not here:
        return None
    return min(here, key=lambda e: (abs((e[1] - day).days), e[1]))  # the nearer day, a tie to the earlier


def festival_on(day: date) -> str | None:
    """The festive preset id that *day* belongs to, or None outside the festival months."""
    owner = _owner(day)
    return None if owner is None else owner[0]


def season(day: date) -> str | None:
    """The festival month *day* is in, as "christmas:2026-12" (two festivals sharing a month have their own), or
    None outside the festival months."""
    owner = _owner(day)
    return None if owner is None else f"{owner[0]}:{day.year}-{day.month:02d}"


def today() -> date:
    """The day the app goes by: POSTTERRA_TODAY when it holds a valid YYYY-MM-DD (tests), else today."""
    fixed = os.environ.get(ENV, "").strip()
    if fixed:
        try:
            return date.fromisoformat(fixed)
        except ValueError:
            pass
    return date.today()
