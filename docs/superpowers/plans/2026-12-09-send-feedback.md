# Help › Send feedback… Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Help › Send feedback… window whose reports reach the owner's Google Form (→ Google Sheet), wait on the PC when they can't go yet, or are saved as one readable file.

**Architecture:** `feedback.py` (no Qt) holds the report, the form link reader, the form body, the outbox, the send limit, the last error and the HTML page, and a `Sender` that posts through any fetcher with `post(url, body, content_type, done(data, status, offline))` (the app's `NetworkFetcher`). `ui/feedback_dialog.py` is the window plus `open_feedback(win)` / `flush_outbox_later(win)` / `remember_error(msg, details)`. `gui.py` gets three one-line hooks.

**Tech Stack:** Python 3, PySide6 (QtWidgets, QtNetwork via `ui.mappicker.NetworkFetcher`), pytest (offscreen Qt from `tests/conftest.py`).

**Spec:** `docs/superpowers/specs/2026-12-09-send-feedback-design.md`

## Global Constraints

- No token, key or password anywhere in code; the form link is public and is the only address.
- Nothing beyond kind, rating, message is sent unless the user ticks it or types a contact e-mail; every extra box starts unticked.
- Screenshot never goes to the form; it is only in a saved file.
- Message at most 4000 characters; contact e-mail at most 120 and must look like an address (`^[^@\s]+@[^@\s]+\.[^@\s]+$`).
- Outbox: `store.app_data_dir()/"feedback"/"outbox"`, reports older than 60 days dropped, at most the newest 20 kept.
- At most 10 reports sent per rolling hour from one PC; more wait in the outbox.
- Home-folder paths (`X:\Users\<name>` or `X:/Users/<name>`) become `~` in anything shown or sent.
- Copy is plain English, no jargon; the window never opens by itself.
- Other sessions edit `gui.py` and `selftest_more.py`: small anchored edits only, check `git log -3` and the file's mtime first. An auto-sync job commits every 5 minutes: **no manual commits** (user rule: commit only if asked); each task must leave the app working.
- Heavy runs (full pytest, self-test) one at a time on this 16 GB PC; run only the new test files while building.

## Review Focus

- A form link pasted with extra spaces, `&amp;`, or a `/viewform?usp=sharing` link without pre-filled entries → a plain refusal sentence, never a crash (test in Task 1).
- Network answer 0 with no error (timeout) or a redirect page → treated as "not sent, kept" (test in Task 1, fake fetcher status 0 offline False).
- A corrupt or half-written outbox file → skipped and removed, the rest still send (test in Task 1).
- Very long last error (a 50 KB traceback) → trimmed to 3000 characters before it reaches the preview or the form (test in Task 1).
- The window on a 1024×600 screen → every button reachable, content scrolls (test in Task 2).

---

### Task 1: `feedback.py` — reports, form link, outbox, sender

**Files:**
- Create: `postterra_sketchmapper/feedback.py`
- Modify: `postterra_sketchmapper/__init__.py` (add `__version__ = "0.1.0"` under the docstring)
- Test: `tests/test_feedback.py`

**Interfaces:**
- Produces:
  - `FORM_LINK: str = ""` (the owner's pre-filled link, filled in once the form exists); `SETTING_KEY = "feedback/form_link"`.
  - `KINDS = ("Problem", "Idea", "Praise", "Criticism")`; `MAX_MESSAGE = 4000`; `MAX_CONTACT = 120`; `MAX_ERROR = 3000`; `KEEP_DAYS = 60`; `KEEP_MAX = 20`; `PER_HOUR = 10`.
  - `@dataclass Report(kind: str, message: str, rating: int = 0, contact: str = "", details: str = "", id: str = <12 hex>, created: str = <ISO local seconds>, screenshot_png: bytes = b"")`; `to_json() -> dict` (no screenshot), `Report.from_json(d) -> Report` (raises `ValueError` on bad data).
  - `@dataclass FormConfig(action: str, fields: dict[str, str])` — keys `kind`, `rating`, `message`, `contact`, `details` → `entry.N`.
  - `parse_form_link(link: str) -> FormConfig` (raises `ValueError(<plain sentence>)`).
  - `form_body(report: Report, cfg: FormConfig) -> bytes` (urlencoded, only non-empty fields, rating as `"1".."5"`).
  - `contact_ok(text: str) -> bool` (empty is ok).
  - `scrub(text: str) -> str`.
  - `details_text(version: str = "", graphics: str = "", windows: str = "", error: dict | None = None) -> str`.
  - `remember_error(folder: Path, message: str, details: str = "") -> None`; `last_error(folder: Path) -> dict | None` (`{"when", "message", "details"}`).
  - `app_version() -> str` (`__version__`); `windows_version() -> str` (e.g. `"Windows 11 (build 26300)"`, `""` off Windows).
  - `report_html(report: Report) -> str`; `default_file_name(report) -> str` = `"SketchMapper feedback YYYY-MM-DD HHMM.html"`.
  - `class Outbox(folder: Path, now=time.time)`: `add(report)`, `items() -> list[Report]` (oldest first; bad files removed), `drop(report_id)`, `prune()`.
  - `class Sender(fetcher, folder: Path, config: FormConfig | None, now=time.time)`: `ready() -> bool`; `send(report, done)` where `done(state, sentence)` and `state ∈ {"sent", "queued", "limit", "not_set_up"}`; `flush(done=None)` → `done(sent_count)`. Sent times kept in `folder/"sent.json"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_feedback.py`:

```python
LINK = ("https://docs.google.com/forms/d/e/1FAIpQLSabc/viewform?usp=pp_url&entry.111=Problem&entry.222=1"
        "&entry.333=MESSAGE&entry.444=CONTACT&entry.555=DETAILS")

def test_form_link_reads_prefilled_link():
    cfg = fb.parse_form_link("  " + LINK.replace("&", "&amp;") + " ")
    assert cfg.action == "https://docs.google.com/forms/d/e/1FAIpQLSabc/formResponse"
    assert cfg.fields == {"kind": "entry.111", "rating": "entry.222", "message": "entry.333",
                          "contact": "entry.444", "details": "entry.555"}

@pytest.mark.parametrize("bad", ["", "https://evil.example/forms/d/e/x/viewform?entry.1=MESSAGE",
                                 "https://docs.google.com/forms/d/e/x/viewform?usp=sharing"])
def test_form_link_refuses(bad):
    with pytest.raises(ValueError): fb.parse_form_link(bad)

def test_form_body_sends_only_filled_fields():
    body = fb.form_body(fb.Report(kind="Idea", message="Más luz & sombra"), fb.parse_form_link(LINK))
    assert urllib.parse.parse_qs(body.decode()) == {"entry.111": ["Idea"], "entry.333": ["Más luz & sombra"]}

def test_details_only_what_is_ticked():
    assert fb.details_text() == ""
    assert fb.details_text(version="0.1.0") == "App version: 0.1.0"

def test_scrub_home_paths():
    assert fb.scrub(r'File "C:\Users\Anthony\Documents\x.py"') == r'File "~\Documents\x.py"'
    assert fb.scrub("c:/Users/aniq/AppData") == "~/AppData"

def test_last_error_kept_scrubbed_and_trimmed(tmp_path):
    fb.remember_error(tmp_path, "Can't open", "C:\\Users\\Anthony\\a.ptsm\n" + "x" * 50_000)
    e = fb.last_error(tmp_path)
    assert e["message"] == "Can't open" and "Anthony" not in e["details"] and len(e["details"]) <= fb.MAX_ERROR

def test_outbox_keeps_20_newest_and_60_days(tmp_path): ...   # 25 added → 20 left; a 61-day-old one pruned
def test_outbox_skips_and_removes_a_broken_file(tmp_path): ... # "{" in a file → items() still returns the rest
def test_report_json_has_no_screenshot(): ...                 # to_json() has no "screenshot_png"; from_json round-trips
def test_html_escapes_and_locks_the_page():                   # "<script>" escaped; CSP meta "default-src 'none'"
    ...                                                       # data:image/png;base64 only when screenshot_png given
def test_sender_states(tmp_path):                             # FakeFetcher answers in turn:
    ...  # config None → "not_set_up" (kept); (None, 0, True) → "queued"; (b"", 0, False) → "queued";
         # (b"x", 400, False) → "queued", sentence contains "answer 400"; (b"ok", 200, False) → "sent", outbox empty,
         # POST went to cfg.action with "application/x-www-form-urlencoded"
def test_sender_waits_after_10_an_hour(tmp_path): ...         # 11th within the hour → "limit", kept; after 3601 s sends
def test_flush_sends_oldest_first(tmp_path): ...
def test_version_matches_pyproject(): ...                     # __version__ == pyproject [project] version
def test_end_to_end_local_form_server(qapp, tmp_path): ...    # http.server on 127.0.0.1; real NetworkFetcher;
         # FormConfig(action="http://127.0.0.1:<port>/formResponse", ...) → server got entry.333=<message>; "sent"
```

- [ ] **Step 2: Run** `python -m pytest tests/test_feedback.py -q` — expected: errors, `postterra_sketchmapper.feedback` not found.
- [ ] **Step 3: Implement `feedback.py`** to the interfaces above. Link reader: strip, `html.unescape`, host must be `docs.google.com`, path `/forms/d/e/<id>/viewform` (or `/forms/d/<id>/viewform`), map each `entry.N` by its value: a `KINDS` word (any case) → kind, `1`–`5` → rating, `MESSAGE` / `CONTACT` / `DETAILS` → the rest; no message entry → `ValueError("This link has no MESSAGE answer: make the pre-filled link again with the word MESSAGE in the message box.")`. Sender: a report is first written to the outbox, then posted; HTTP 200 drops it. Sentences: sent → "Sent — thank you! The PostTerra team reads every report."; queued offline → "No internet just now: your report is kept on this PC and goes out by itself later."; not set up → "Sending isn't switched on in this copy yet: your report is kept on this PC and goes out once it is. Save to file… lets you e-mail it now."; limit → "You've sent a lot in the last hour: this one is kept and goes out a little later."; other answer → "The feedback form did not take it (answer N). It is kept and tried again later."
- [ ] **Step 4: Run** `python -m pytest tests/test_feedback.py -q` — expected: all pass.
- [ ] **Step 5:** no manual commit (auto-sync).

### Task 2: the window — `ui/feedback_dialog.py`

**Files:**
- Create: `postterra_sketchmapper/ui/feedback_dialog.py`
- Test: `tests/test_feedback_dialog.py`

**Interfaces:**
- Consumes: Task 1 (`Report`, `details_text`, `contact_ok`, `report_html`, `default_file_name`, `Sender`, `parse_form_link`, `remember_error`, `last_error`, `app_version`, `windows_version`, `SETTING_KEY`, `FORM_LINK`).
- Produces:
  - `class FeedbackDialog(QDialog)(parent, screenshot: QPixmap | None, facts: dict[str, str], sender=None)` — `facts` keys `version`, `graphics`, `windows`, `error` (display text; `""` → that box disabled, label ends "(none)"). Widgets: `kind_buttons: dict[str, QPushButton]` (checkable, exclusive, none checked), `stars: list[QToolButton]` (5), `message_edit`, `contact_edit`, `extras: dict[str, QCheckBox]` keys `screenshot`, `version`, `graphics`, `windows`, `error` (all unticked), `preview` (read-only, collapsed under "What will be sent"), `send_btn`, `file_btn`, `cancel_btn`, `state_label`. Methods: `rating() -> int`, `report() -> fb.Report`, `preview_text() -> str`, `save_to(path) -> None`, `fit_to(avail: QRect) -> None`.
  - `open_feedback(win) -> FeedbackDialog` (grabs `win.grab()` before showing; facts from `fb.app_version()`, `graphics.describe(graphics.current())` + `graphics.facts().gpu()`, `fb.windows_version()`, `fb.last_error(folder)`).
  - `remember_error(message: str, details: str = "") -> None` (folder = `store.app_data_dir()/"feedback"`, never raises).
  - `flush_outbox_later(win, delay_ms: int = 20000) -> None` (quiet; status bar "N feedback report(s) sent — thank you!" when any went).
  - `form_config() -> fb.FormConfig | None` (setting `SETTING_KEY` over `FORM_LINK`; a bad link → None).

- [ ] **Step 1: Write the failing tests** in `tests/test_feedback_dialog.py` (`qapp` fixture):
  - `test_send_needs_kind_and_message` — send disabled at start; after `kind_buttons["Idea"].click()` and text → enabled.
  - `test_extras_start_unticked_and_preview_holds_nothing_extra` — facts all filled; `preview_text()` contains the message and `"Kind: Idea"`, not `"App version"`, not `"Windows"`.
  - `test_ticking_an_extra_adds_its_line` — tick `version` → `"App version: 0.1.0"` in preview and in `report().details`.
  - `test_screenshot_never_in_the_form_report` — tick screenshot → `report().screenshot_png` set, `fb.form_body(...)` unchanged; preview says "Screenshot: only in a saved file".
  - `test_bad_email_blocks_send` — `"me@"` → send disabled and hint shown; `""` → enabled.
  - `test_star_clicked_twice_clears` — star 3 → `rating()==3`; again → 0.
  - `test_missing_fact_disables_its_box` — `facts["error"]=""` → `extras["error"].isEnabled() is False`.
  - `test_fits_1024x600` — `fit_to(QRect(0,0,1024,600))` → `dlg.height() <= 600 - 40`, `dlg.width() <= 1024`, and `send_btn` visible inside the dialog rect.
  - `test_send_shows_confirmation` — fake sender calling `done("sent", "Sent — thank you! …")` → `state_label.text()` starts with "Sent", send button gone, a "Close" button shown.
  - `test_save_to_writes_the_page` — `save_to(tmp_path/"r.html")` → file contains the escaped message.
- [ ] **Step 2: Run** `python -m pytest tests/test_feedback_dialog.py -q` — expected: errors, module not found.
- [ ] **Step 3: Implement** the window: themed by the app's stylesheet (objectName `FeedbackDialog`), the form inside a `QScrollArea`, buttons outside it; `fit_to` caps the height at `avail.height() - 40`, called from `showEvent` with the screen's available geometry. Save to file… asks with `QFileDialog.getSaveFileName` in Documents with `default_file_name`. Kind tooltips: Problem "Something is broken or hard to use", Idea "Something you'd like the app to do", Praise "Something you like", Criticism "Something you don't like".
- [ ] **Step 4: Run** `python -m pytest tests/test_feedback.py tests/test_feedback_dialog.py -q` — expected: all pass.
- [ ] **Step 5:** no manual commit.

### Task 3: hooks in the app + owner's setup steps

**Files:**
- Modify: `postterra_sketchmapper/gui.py` — import line next to `from .ui import welcome_tour`; Help menu after the Welcome tour lines (~1964); `error()` (~2214) after the `synchronous` check; `main()` after `win.set_mode("select")` (~6438).
- Create: `docs/feedback-setup.md`
- Test: `tests/test_feedback_dialog.py` (one more test)

**Interfaces:**
- Consumes: Task 2 `open_feedback`, `remember_error`, `flush_outbox_later`.

- [ ] **Step 1: Write the failing test** `test_help_menu_has_send_feedback` — reads `gui.py` source and asserts `'"Send feedback…"'` sits in the Help block between `"Welcome tour…"` and `"Search commands…"`, and that `remember_error(` and `flush_outbox_later(` are called (a source check: building a `MainWindow` is too heavy for a unit test; the real window is checked in Task 4).
- [ ] **Step 2: Run** it — expected FAIL.
- [ ] **Step 3: Edit `gui.py`** (re-read the lines first): `self.feedback_act = m.addAction("Send feedback…", lambda: feedback_dialog.open_feedback(self))` with tooltip "Tell the PostTerra team about a problem, an idea, or what you like or don't like"; in `error()` `feedback_dialog.remember_error(msg, details)`; in `main()` `feedback_dialog.flush_outbox_later(win)`.
- [ ] **Step 4: Write `docs/feedback-setup.md`** for the owner: make the form at forms.google.com (title "SketchMapper feedback"; settings: not collecting e-mail addresses, no sign-in, "Limit to 1 response" off); five questions in this order and spelling — "Kind" (Multiple choice: Problem, Idea, Praise, Criticism), "Rating" (Linear scale 1–5), "Message" (Paragraph), "Contact e-mail" (Short answer), "Details" (Paragraph), none required; ⋮ › Get pre-filled link: Kind=Problem, Rating=1, Message=`MESSAGE`, Contact=`CONTACT`, Details=`DETAILS` › Get link › Copy; give that link to Claude (it goes in `FORM_LINK`); Responses › Link to Sheets; Responses › ⋮ › Get e-mail notifications for new responses; reading: one row per report, Data › Create a filter, the Responses summary charts; saved files from users open in any browser; spam: Responses › "Accepting responses" off, or a new form + new link.
- [ ] **Step 5: Run** `python -m pytest tests/test_feedback.py tests/test_feedback_dialog.py -q` and `python -c "import postterra_sketchmapper.gui"` — expected: pass, no import error.
- [ ] **Step 6:** no manual commit.

### Task 4: the real window on a hidden desktop (checks, no product code)

**Files:**
- Create (scratch, not in the repo): `<scratchpad>/feedback_shots.py`, copy of `hidden_desktop.py`.

- [ ] **Step 1:** check nothing heavy is running (no `pytest`, `build_package`, `--selftest` python processes); if one is, wait for it.
- [ ] **Step 2:** script: start the real `MainWindow` (with `POSTTERRA_HOME` in scratch), trigger `feedback_act`, fill kind/rating/message, tick version + graphics, open "What will be sent", save `dialog.grab()` for themes `light`, `dark`, `contrast`, `christmas`, `cny`; then `fit_to` 1280×720 and 1024×600 shots; then the confirmation state with a local fake form server (FormConfig to 127.0.0.1). Run: `python -I hidden_desktop.py fbdesk python feedback_shots.py <out>`.
- [ ] **Step 3:** look at every picture: text readable on each theme, nothing clipped, buttons reachable at 1024×600, confirmation shown.
- [ ] **Step 4:** fix what the pictures show, rerun Task 1–2 tests.
- [ ] **Step 5:** short plain-English report with the pictures; note that sending goes live once the owner sends the pre-filled link.
