# Festive Themes Follow the Calendar Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each festive theme comes on by itself in its festival's month; a theme picked by hand wins until the next festival; a "Follow the festivals" tick in the theme picker turns it off.

**Architecture:** A pure date module (`ui/festive_calendar.py`) says which festival owns a day. `ui/appearance.py` turns that and two settings (on/off, the season the person picked away from) into the theme to wear. `gui.py` wears it at start and every 10 minutes through `apply_ui_theme(..., by_calendar=True)`, which never saves the calendar's theme as the person's own.

**Tech Stack:** Python 3.13, PySide6 (QSettings, QTimer, QMenu), pytest (offscreen), the app's self-test on the hidden desktop.

**Spec:** `docs/superpowers/specs/2026-12-09-festive-calendar-design.md`

## Global Constraints
- Own month only: a festival's theme shows from the 1st to the last day of the month its day falls in.
- Days: Gawai 1 Jun, Halloween 31 Oct, Christmas 25 Dec; Chinese New Year from the list 2026-2040; Hari Raya = 1 Syawal of the arithmetic Islamic calendar.
- Shared month: each day to the festival whose day is nearer; a tie to the earlier festival.
- A hand-picked theme stays until the next festival's month (or the other festival's part of a shared month) starts. Picking the theme the calendar shows changes nothing.
- "Follow the festivals" is on by default. Off: own theme at once. On: this month's festival at once, even if picked away from.
- High contrast is never replaced. The calendar never overwrites the saved own theme (`ui_theme`) nor the base (`store.set_theme`).
- Tests and the self-test see `POSTTERRA_TODAY` (default `2027-07-15`); files: gui.py, cadtools.py, sketchtools.py, topbar.py are CRLF; edit them with the Edit tool. Other sessions edit gui.py: re-read before each edit.
- No manual commits: the auto-sync commits every few minutes.

## Review Focus
1. Starting the app in a festival month, then the month ends: the person's own theme comes back (the calendar theme was never saved as theirs). Test: Task 4 `test_the_calendar_theme_is_never_saved_as_their_own`.
2. A window left open over the change of month switches on the next check. Test: Task 4 `test_a_window_left_open_follows_the_new_month`.
3. Ticking "Follow the festivals" off while a festival shows: own theme at once (Khubaib back in his polo). Test: Task 4 `test_turning_the_tick_off_brings_their_own_theme_back`.
4. A bad `POSTTERRA_TODAY` value (typo) must not stop the app: the real date is used. Test: Task 1 `test_a_bad_fixed_date_falls_back_to_today`.
5. High contrast stays High contrast in every festival month. Test: Task 2 `test_high_contrast_is_never_replaced`.

---

### Task 1: Which festival owns a day

**Files:**
- Create: `postterra_sketchmapper/ui/festive_calendar.py` (no Qt)
- Test: `tests/test_festive_calendar.py`

**Interfaces:**
- Produces:
  - `CNY: dict[int, datetime.date]` for 2026-2040: 2026-02-17, 2027-02-06, 2028-01-26, 2029-02-13, 2030-02-03, 2031-01-23, 2032-02-11, 2033-01-31, 2034-02-19, 2035-02-08, 2036-01-28, 2037-02-15, 2038-02-04, 2039-01-24, 2040-02-12.
  - `hari_raya(year: int) -> list[date]` (0, 1 or 2 days: 1 Syawal of the arithmetic calendar falling in *year*).
  - `festival_days(year: int) -> list[tuple[str, date]]` sorted by day; ids are the presets `"cny" "raya" "gawai" "halloween" "christmas"`.
  - `festival_on(day: date) -> str | None` and `season(day: date) -> str | None` (key `f"{pid}:{day.year}-{day.month:02d}"`).
  - `today() -> date`: `POSTTERRA_TODAY` (`YYYY-MM-DD`) when set and valid, else `date.today()`. `ENV = "POSTTERRA_TODAY"`.

- [ ] **Step 1: Write the failing tests**

```python
from datetime import date
import pytest
from postterra_sketchmapper.ui import festive_calendar as fc

def test_hari_raya_matches_malaysias_published_days():
    assert fc.hari_raya(2027) == [date(2027, 3, 10)]
    assert fc.hari_raya(2028) == [date(2028, 2, 27)]
    assert fc.hari_raya(2033) == [date(2033, 1, 3), date(2033, 12, 23)]  # two in one year

@pytest.mark.parametrize("day, pid", [
    (date(2026, 12, 9), "christmas"), (date(2027, 2, 1), "cny"), (date(2027, 2, 28), "cny"),
    (date(2027, 3, 1), "raya"), (date(2027, 4, 15), None), (date(2027, 6, 30), "gawai"),
    (date(2027, 10, 1), "halloween"), (date(2027, 11, 30), None), (date(2027, 12, 1), "christmas"),
    (date(2030, 2, 4), "cny"), (date(2030, 2, 5), "raya"),          # shared month: the nearer day
    (date(2029, 2, 14), "cny"),                                    # a tie: the earlier festival
    (date(2033, 12, 24), "raya"), (date(2033, 12, 25), "christmas"),
    (date(2041, 2, 1), None),                                      # past the Chinese New Year list
])
def test_each_festival_owns_its_month(day, pid):
    assert fc.festival_on(day) == pid

def test_season_names_the_festival_and_its_month():
    assert fc.season(date(2026, 12, 9)) == "christmas:2026-12" and fc.season(date(2027, 4, 1)) is None
    assert fc.season(date(2033, 12, 24)) != fc.season(date(2033, 12, 25))

def test_a_fixed_date_for_tests(monkeypatch):
    monkeypatch.setenv(fc.ENV, "2027-07-15")
    assert fc.today() == date(2027, 7, 15)

def test_a_bad_fixed_date_falls_back_to_today(monkeypatch):
    monkeypatch.setenv(fc.ENV, "15/07/2027")
    assert fc.today() == date.today()
```

- [ ] **Step 2:** Run `python -m pytest tests/test_festive_calendar.py -q -p no:cacheprovider`. Expected: FAIL (no module `festive_calendar`).
- [ ] **Step 3:** Implement. Hari Raya: Julian day of Islamic (y, 10, 1) = `1 + ceil(29.5 * 9) + (y - 1) * 354 + (3 + 11 * y) // 30 + 1948439.5 - 1`, date = `date.fromordinal(int(jd - 1721424.5))`; try Islamic years `year - 579` .. `year - 578` and keep those in *year*.
- [ ] **Step 4:** Run the same command. Expected: all pass.

### Task 2: The theme to wear

**Files:**
- Modify: `postterra_sketchmapper/ui/appearance.py` (next to `save_active` / `load_active`)
- Modify: `tests/conftest.py` (`_postterra_home` also `monkeypatch.setenv("POSTTERRA_TODAY", "2027-07-15")`)
- Test: `tests/test_appearance_calendar.py`

**Interfaces:**
- Consumes: Task 1 `festival_on`, `season`, `today`.
- Produces (settings `festive_follow` bool default True, `festive_kept` season key or ""):
  - `follows_festivals() -> bool`; `set_follows_festivals(on: bool) -> None` (on also clears `festive_kept`).
  - `theme_now(day: date | None = None) -> tuple[Theme, str | None]`: the festival's preset and its id, or `(load_active(), None)` when not following, outside a festival month, `season(day) == festive_kept`, or the own theme is High contrast (`theme.is_contrast`).
  - `keep_own_this_season(day: date | None = None) -> None`: `festive_kept = season(day) or ""`.

- [ ] **Step 1: Write the failing tests** (each sets its day by argument; `save_active(preset("ocean"))` first):
  - `test_a_festival_month_wears_its_theme`: `theme_now(date(2026, 12, 9)) == (preset("christmas"), "christmas")`; `theme_now(date(2027, 7, 15)) == (preset("ocean"), None)`.
  - `test_a_hand_picked_theme_stays_until_the_next_festival`: `keep_own_this_season(date(2026, 12, 9))`; `theme_now(date(2026, 12, 31))[1] is None`; `theme_now(date(2027, 2, 1))[1] == "cny"`.
  - `test_the_tick_turns_it_off_and_back_on_at_once`: `set_follows_festivals(False)` → `theme_now(date(2026, 12, 9))[1] is None`; after `keep_own_this_season(...)` then `set_follows_festivals(True)` → `"christmas"`.
  - `test_high_contrast_is_never_replaced`: `save_active(theme.contrast_theme())`; for every festival day of 2027, `theme_now(day)[1] is None`.
  - `test_it_is_on_by_default`: a fresh home → `follows_festivals() is True`.
- [ ] **Step 2:** Run `python -m pytest tests/test_appearance_calendar.py -q -p no:cacheprovider`. Expected: FAIL (no `theme_now`).
- [ ] **Step 3:** Implement the four functions and the conftest line.
- [ ] **Step 4:** Run it, then `python -m pytest tests/test_ui_festive.py tests/test_ui_widgets.py -q -p no:cacheprovider`. Expected: all pass.

### Task 3: The tick in the theme picker

**Files:**
- Modify: `postterra_sketchmapper/ui/theme_picker.py`
- Test: `tests/test_ui_festive.py` (append)

**Interfaces:**
- Produces: `ThemePicker(parent, current: Theme, following: bool = True)`; signal `followToggled = Signal(bool)`; a checkable action with `objectName` `"FollowFestivals"`, text `"Follow the festivals"`, tooltip `"Each festive theme shows in its festival's month: Chinese New Year, Hari Raya, Gawai, Halloween, Christmas. A theme you pick yourself stays until the next festival."`, placed after the swatches, before "Customize theme…".

- [ ] **Step 1: Write the failing test** `test_the_theme_picker_has_the_follow_the_festivals_tick`: build `ThemePicker(None, ap.preset("light"), following=False)`; the action found by `findChild(QtGui.QAction, "FollowFestivals")` is checkable and unchecked; `trigger()` emits `followToggled(True)` once (QSignalSpy or a list).
- [ ] **Step 2:** Run it. Expected: FAIL (unexpected keyword `following`).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it. Expected: PASS.

### Task 4: The window follows the calendar

**Files:**
- Modify: `postterra_sketchmapper/gui.py` (`__init__` near `self._start_theme = appearance.load_active()`, the start call `self.apply_ui_theme(self._start_theme)`, `apply_ui_theme`, `show_theme_picker`, `main()` and `selftest()`'s `th.apply(app, appearance.load_active())`, `selftest()`'s `POSTTERRA_HOME` line)
- Modify: `tools/festive_shots.py` (`os.environ.setdefault("POSTTERRA_TODAY", "2027-07-15")` next to its `POSTTERRA_HOME`)
- Modify: `postterra_sketchmapper/selftest_more.py` (new check after `check_festive_themes_dress_the_window` in `CHECKS`)
- Test: `tests/test_ui_festive.py` (append; these build a real `gui.MainWindow()` as `tests/test_ui_widgets.py` does)

**Interfaces:**
- Consumes: Task 2 `theme_now`, `keep_own_this_season`, `set_follows_festivals`, `follows_festivals`; Task 3 `ThemePicker(..., following)`, `followToggled`.
- Produces on `MainWindow`:
  - `apply_ui_theme(theme, by_calendar: bool = False)`: when `by_calendar`, no `save_active`, no `store.set_theme`, no `keep_own_this_season`; otherwise those, and `self._calendar_pid = None`.
  - `self._calendar_pid: str | None` (set from `theme_now()` in `__init__`; the start call passes `by_calendar=self._calendar_pid is not None`).
  - `follow_calendar() -> None`: `t, pid = appearance.theme_now()`; nothing when `pid == self._calendar_pid`; else set it and `apply_ui_theme(t, by_calendar=True)`. A `QTimer` (10 min) calls it.
  - `pick_theme(theme) -> None` (the picker's `chosen`): nothing when `self._calendar_pid` and `same_theme(theme, preset(self._calendar_pid))`, else `apply_ui_theme(theme)`.
  - `set_follow_festivals(on: bool) -> None`: `appearance.set_follows_festivals(on)` then `follow_calendar()`.
  - `selftest()` and `main()` start from `appearance.theme_now()[0]`; `selftest()` does `os.environ.setdefault("POSTTERRA_TODAY", "2027-07-15")`.

- [ ] **Step 1: Write the failing tests** (set the day with `monkeypatch.setenv("POSTTERRA_TODAY", ...)` before `MainWindow()`; save `ap.save_active(ap.preset("ocean"))` first):
  - `test_a_window_opened_in_december_wears_christmas`: `th.active() == ap.preset("christmas")` and `win._calendar_pid == "christmas"`.
  - `test_the_calendar_theme_is_never_saved_as_their_own`: opened 2026-12-09 → `ap.load_active() == ap.preset("ocean")`.
  - `test_a_window_left_open_follows_the_new_month`: opened 2026-12-31, set `2027-01-02`, `win.follow_calendar()` → `th.active() == ap.preset("ocean")`; set `2027-02-01`, `follow_calendar()` → `ap.preset("cny")`.
  - `test_a_hand_picked_theme_stays_this_month`: opened 2026-12-09, `win.pick_theme(ap.preset("dark"))`, `follow_calendar()` → still `dark`, `ap.load_active() == ap.preset("dark")`.
  - `test_picking_the_shown_festival_changes_nothing`: opened 2026-12-09, `win.pick_theme(ap.preset("christmas"))` → `ap.load_active() == ap.preset("ocean")` and `win._calendar_pid == "christmas"`.
  - `test_turning_the_tick_off_brings_their_own_theme_back`: opened 2026-12-09, `win.set_follow_festivals(False)` → `th.active() == ap.preset("ocean")` and `win._outfit() == ""`; `set_follow_festivals(True)` → `christmas`.
- [ ] **Step 2:** Run `python -m pytest tests/test_ui_festive.py -q -p no:cacheprovider -k "december or never_saved or left_open or hand_picked or shown_festival or tick_off"`. Expected: FAIL (no `_calendar_pid` / `follow_calendar`).
- [ ] **Step 3:** Implement the gui changes, the date pins in `selftest()` and `tools/festive_shots.py`.
- [ ] **Step 4:** Add `check_festive_themes_follow_the_calendar(win, files)` to `selftest_more.py`: in the real window, with `POSTTERRA_TODAY` set and restored in `finally`, a December day wears Christmas and dresses the stage (`win._festive_stage.isVisible()`), a hand pick keeps, July brings the own theme back; ends on `ap.preset("light")` picked by hand and following on.
- [ ] **Step 5:** Run the Step 2 command, then `python -m pytest tests -q -p no:cacheprovider`. Expected: all pass.
- [ ] **Step 6:** Run the new check on the hidden desktop (scratch `festive_check.py <log> check_festive_themes_follow_the_calendar`), then the full self-test (`python -m postterra_sketchmapper --selftest <png>` on the hidden desktop, in the background). Expected: `OK`, exit 0.
