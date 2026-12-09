# Festive themes follow the calendar (short design)

Approved by the user 12-09 ("Own month only", after the design was shown in chat).

## Intent
The five festive themes (Chinese New Year, Hari Raya, Gawai, Halloween, Christmas) come on by themselves in their
festival's month, so the app greets each season without anyone opening the theme picker. People can still wear any
theme they like.

## What it does
- **Own month only.** Each festival's theme shows from the 1st to the last day of the month its day falls in. Outside
  those months the person's own theme (the one they last picked) shows.
- **Days.** Gawai 1 June, Halloween 31 October, Christmas 25 December; Sakura (cherry blossom) has April, day 1
  April, and Autumn has November, day 1 November (both added 12-09 at the user's request). Chinese New Year from a built-in list
  2026-2040 (checked against published tables). Hari Raya Aidilfitri (1 Syawal) from the arithmetic Islamic calendar:
  it gives 10 Mar 2027 and 27 Feb 2028 exactly as Malaysia's published dates, and is within a day after that, which
  only matters in a shared month. Years past the Chinese New Year list simply have no Chinese New Year month.
- **Two festivals in one month**: each day goes to the festival whose day is nearer; a tie goes to the earlier
  festival. Example, Feb 2030: Chinese New Year 1-4, Hari Raya 5-28. Every shared month to 2040 (corrected 12-09
  after review; the first list missed five): Feb 2029 (CNY 1-14, Raya 15-28), Feb 2030 (CNY 1-4, Raya 5-28), Jan
  2031 (CNY 1-24, Raya 25-31), Jan 2033 (Raya 1-17, CNY 18-31), Dec 2033 (Raya 1-24, Christmas 25-31), Dec 2034
  (Raya 1-18, Christmas 19-31), Dec 2035 (Raya 1-13, Christmas 14-31), Oct 2038 (Raya 1-30, Halloween 31), Oct 2039
  (Raya 1-25, Halloween 26-31), Oct 2040 (Raya 1-19, Halloween 20-31); with Autumn, Nov 2036 (Autumn 1-10, Raya
  11-30) and Nov 2037 (Autumn 1-5, Raya 6-30). April never shares a month to 2040.
- **A theme picked by hand always wins** and stays until the next festival's month starts (in a shared month, until
  the other festival's part starts). This counts the theme picker, the Theme studio, View › Theme and community
  presets. Picking the very theme the calendar is showing changes nothing.
- **"Follow the festivals"** in the theme picker (a tick, on by default) switches it off and on. Off: the person's own
  theme comes back at once. On: this month's festival shows at once, even if it was picked away from earlier.
- **High contrast is never replaced** (an accessibility choice).
- The app checks the date at start and every 10 minutes, so a window left open over midnight into a new month follows.
- Saving and exports are unchanged: the theme dresses the window (and Khubaib's outfit, as before).

## Decided by me (the user can correct)
- On by default, also for people who already have the app: in December 2026 it starts in Christmas.
- The calendar's own switches never overwrite the person's saved theme, so their theme comes back after the month.
- Tests and the self-test see a fixed date (`POSTTERRA_TODAY`, default 2027-07-15, no festival) so a run in a festival
  month behaves as before; the new checks set their own dates.

## Approaches considered
1. **Built-in Chinese New Year list + arithmetic Hari Raya** (chosen): works offline, exact for the next years.
2. Compute Chinese New Year from astronomy too: much more code for a list that covers 14 years.
3. Fetch the dates online: the app must work offline; no gain.

## Non-goals
No new festivals (Deepavali, Merdeka ...), no per-festival on/off, no change to the themes' looks.
