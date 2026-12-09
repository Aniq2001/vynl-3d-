# Feedback Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reports from Help › Send feedback… go straight to a private Google-hosted dashboard page that only the
PostTerra team can open (no form, no e-mail), with pictures, marks, notes and an easy move to another Google account.

**Architecture:** One Google Apps Script project (pasted once by the owner as a single generated file) receives JSON
reports (`doPost`), stores them in a Sheet plus a Drive pictures folder, and serves a plain-JS dashboard (`doGet` +
`google.script.run`). The app's `feedback.py` posts JSON to that script's receiving address and counts a report as
sent only on the script's own `{"ok": true, "id": …}` answer.

**Tech Stack:** Google Apps Script (V8), vanilla JS/HTML/CSS, Node 24 `node:test` with stand-ins for Google's
services, Python 3.13 + PySide6 (app), pytest, headless Microsoft Edge for page checks.

**Spec:** `docs/superpowers/specs/2026-12-09-feedback-dashboard-design.md`

## Global Constraints

- No secret, key or token in the app or the repo. No personal e-mail address in any repo file (the repo auto-pushes
  to GitHub). The owner's account appears nowhere in code.
- Never pop windows on the user's screen. App GUI checks run on the hidden desktop (scratch `hidden_desktop.py`);
  page checks run in headless Edge.
- One heavy job at a time on this 16 GB PC: check no other session's pytest or build runs before a full test run.
- No manual commits: `tools/autosync.py` commits and pushes every 5 minutes. Other sessions edit `gui.py`; this plan
  does not touch it.
- Limits (exact): kinds `Problem`, `Idea`, `Praise`, `Criticism`; message 1–4,000 characters (not only spaces);
  contact empty or an e-mail, ≤ 120; details ≤ 8,000; rating integer 0–5 (0 = none); picture optional JPEG ≤ 1,500,000
  bytes decoded; at most 500 reports a day in all; dashboard loads 2,000 newest per page; note ≤ 1,000.
- Every piece of report text reaches the page through `textContent` (never `innerHTML`). The page loads nothing from
  outside and has no CSP meta tag (it would block Google's own `google.script.run` script).
- Apps Script code: plain functions (no modules, no `require`). Helpers end with `_` (hidden from the editor's Run
  menu and from `google.script.run`). Owner-editable settings use `var` (so Node tests can set them).
- Apps Script bytes from `Utilities.base64Decode` are signed (-128..127): compare with `b & 255`.
- Copy (exact sentences) is in the task that uses it.

## Review Focus

1. Google answers 200 with its own HTML error page (for example after a broken deployment): the app keeps the report
   and the flush stops. Test: Task 4 `test_a_google_error_page_keeps_the_report`.
2. A contact like `a@b.co?bcc=x@y.z` or `javascript:…` must never become a Write back link. Test: Task 3
   `mailto rejects anything but a plain address`.
3. Reports already waiting in outboxes from the form version (no `picture` key) still load and go out. Test: Task 4
   `test_outbox_reports_from_the_form_version_still_go`.
4. A picture that is a PNG, broken base64, or over the limit is refused by the script with a reason, and the app never
   makes one over the limit. Tests: Task 1 `refuses a picture that is not a small JPEG`, Task 5
   `test_picture_is_a_small_jpeg`.
5. More than 2,000 reports: counts and the average cover all of them, the list is newest first, and "Show older"
   gets the rest. Test: Task 2 `ptList pages newest first and counts everything`.

## File structure

- Create `server/feedback_dashboard/server.js`: receiving, storage, the gate, the dashboard's data API, moving.
- Create `server/feedback_dashboard/dashboard.html`: the page shell and CSS, with `/*DASHBOARD_JS*/` where the script
  goes.
- Create `server/feedback_dashboard/dashboard.js`: the page logic, with pure helpers exported for Node.
- Create `server/feedback_dashboard/build.py`: writes `server/feedback_dashboard/PostTerraFeedback.gs` (the one file
  the owner pastes).
- Create `server/feedback_dashboard/test/fakes.js`, `server.test.js`, `dashboard.test.js`, `fake_run.js`.
- Create `tests/test_feedback_dashboard.py`: runs the Node tests, checks the bundle is fresh, renders the page in
  headless Edge.
- Modify `postterra_sketchmapper/feedback.py`, `postterra_sketchmapper/ui/feedback_dialog.py`,
  `tests/test_feedback.py`, `tests/test_feedback_dialog.py`.
- Rewrite `docs/feedback-setup.md`.

---

### Task 1: Receiving reports (server)

**Files:**
- Create: `server/feedback_dashboard/server.js`, `server/feedback_dashboard/test/fakes.js`,
  `server/feedback_dashboard/test/server.test.js`

**Interfaces:**
- Produces (server.js):
  - `var MOVE_TO_RECEIVER = "", MOVE_TO_DASHBOARD = "", BRING_OVER_FROM = "";` (owner-editable, at the top with a
    comment on how to use them).
  - `const KINDS, MAX_MESSAGE = 4000, MAX_CONTACT = 120, MAX_DETAILS = 8000, MAX_PICTURE = 1500000, DAY_CAP = 500,
    PAGE_SIZE = 2000, MAX_NOTE = 1000`.
  - `const HEADER = ["Received","Sent","ID","Kind","Rating","Message","Contact","Details","Picture","Status","Note",
    "Changed by","Changed at"]` (Received is a UTC ISO string).
  - Script properties: `FOLDER_ID`, `SHEET_ID`, `PICTURES_ID`, `MOVED_TO`, `MOVED_DASHBOARD`, `DAY`, `DAY_COUNT`.
  - `setup()`: makes the folder **PostTerra feedback**, a spreadsheet **PostTerra feedback reports** in it with tabs
    **Reports** and **Deleted** (header row on both), and the folder **Pictures**; stores the ids. A second run finds
    them and changes nothing. It logs the next step.
  - `checkReport_(obj) -> {ok: true, report} | {ok: false, why: string}`.
  - `storeReport_(report) -> {ok: true, id} | {ok: false, why: "busy"}`.
  - `doPost(e) -> TextOutput` (JSON).
  - `allowed_() -> boolean`: `active !== "" && active === effective`.
  - `doGet(e) -> HtmlOutput`: strangers get the page "PostTerra feedback — nothing here."; allowed visitors get
    `DASHBOARD_HTML` (defined by the bundle; Task 3), title "PostTerra feedback", meta viewport.
  - `answer_(obj) -> TextOutput`, `sheets_() -> {ss, reports, deleted}`, `findRow_(sheet, id) -> number` (1-based,
    0 if none).
- `test/fakes.js` exports `makeGoogle({activeEmail, effectiveEmail, editors})` returning a context with
  SpreadsheetApp, DriveApp, Utilities (signed bytes), LockService, Session, PropertiesService, ContentService,
  HtmlService, UrlFetchApp (scripted answers) and `Logger`, plus handles for tests to read rows and files.
  `loadServer(ctx)` runs `server.js` (and, when given, a `DASHBOARD_HTML` string) in a `vm` context.

- [ ] **Step 1: Write the failing tests** in `server.test.js` (node:test, `assert/strict`):
  - `setup makes the folder, sheet, tabs and pictures once`: two runs → one folder, `HEADER` on both tabs, ids stored.
  - `a good report is stored once`: `doPost` with `{v:1,id:"a1b2c3d4e5f6",created:"2026-12-09T14:02:33",kind:"Idea",
    rating:4,message:"More doors",contact:"",details:""}` → answer `{"ok":true,"id":"a1b2c3d4e5f6"}`; row Status
    `New`; posting it again → same answer, still one row.
  - `refuses what the app never sends`: kind `"Bug"`, message `"   "`, message of 4,001 characters, rating `"5"`,
    rating `true`, rating 6, contact `"not an email"`, details of 8,001 characters, id `"xyz"`, body `"not json"`
    → each `{"ok":false,"why":…}` with a non-empty why, no row.
  - `refuses a picture that is not a small JPEG`: PNG bytes, `"@@@"`, a JPEG of 1,500,001 bytes → refused;
    a 2 KB JPEG (starts FF D8 FF) → stored as `<id>.jpg` in Pictures, the row's Picture holds its file id.
  - `takes at most 500 a day`: DAY_COUNT 500 for today → `{"ok":false,"why":"busy"}`; a new day → stored.
  - `strangers get nothing`: active `""` → `doGet` content contains "nothing here" and not `DASHBOARD_HTML`; active ==
    effective → the dashboard; active `"b@x.co"`, effective `"a@x.co"` → nothing here.
- [ ] **Step 2: Run them to see them fail**
  Run: `node --test server/feedback_dashboard/test/server.test.js` · Expected: FAIL (server.js missing).
- [ ] **Step 3: Write `server.js` and `fakes.js`** to the interfaces above. `storeReport_` takes the script lock
  (`waitLock(20000)`), checks for a repeated id first (repeat = ok, before the cap), then the day cap (UTC date), then
  saves the picture and appends the row. Use only `getLastRow`, `getRange(r,c,nr,nc).getValues/setValues`,
  `appendRow`, `deleteRow`, `getSheetByName`, `insertSheet` on sheets (keeps the stand-ins small).
- [ ] **Step 4: Run them to see them pass**
  Run: `node --test server/feedback_dashboard/test/server.test.js` · Expected: all pass.

### Task 2: The dashboard's data, and moving (server)

**Files:**
- Modify: `server/feedback_dashboard/server.js`, `server/feedback_dashboard/test/server.test.js`

**Interfaces:**
- Consumes: Task 1 helpers.
- Produces (callable from the page; each first runs `guard_()`, which throws `Error("NO_ACCESS")` when `allowed_()`
  is false or the sheet cannot be opened):
  - `ptList(offset: number) -> {me, canEdit, total, newCount, counts: {Problem, Idea, Praise, Criticism}, average:
    number|null, reports: Report[], more: boolean, moved: string}`. Reports are newest first (by Received), `offset`
    skips that many, at most `PAGE_SIZE`. Counts, `newCount` and `average` (rated only, one decimal) cover all rows.
    `canEdit` = `ss.getEditors()` does not throw. `moved` = `MOVED_DASHBOARD` or `""`.
    Report = `{id, received, sent, kind, rating, message, contact, details, picture: boolean, status, note,
    changedBy, changedAt}`.
  - `ptPicture(id) -> string`: `"data:image/jpeg;base64,…"` or `""`.
  - `ptMark(id, status) -> Report`: status one of `New`, `Seen`, `Done`; sets Changed by (active e-mail) and Changed
    at.
  - `ptNote(id, text) -> Report`: text trimmed to `MAX_NOTE`.
  - `ptDelete(id) -> {ok: true}`: moves the row to **Deleted**; `setTrashed(true)` on the picture inside try/catch
    (only the owner can).
  - All writes run under the script lock; an unknown id throws `Error("NOT_FOUND")`.
  - `forward_(body: string) -> answer object`: POST to `MOVED_TO` with `UrlFetchApp` (`followRedirects: true`,
    `muteHttpExceptions: true`); the new script's JSON answer when `ok === true` and the same id, else
    `{ok: false, why: "busy"}`. `doPost` forwards (after checking the report) whenever `MOVED_TO` is set.
  - `moveTo()`: needs `MOVE_TO_RECEIVER` to look like `https://script.google.com/macros/s/…/exec`; stores it and
    `MOVE_TO_DASHBOARD` in the properties and logs what it did. `undoMove()` clears both.
  - `bringOver()`: opens `BRING_OVER_FROM` (a Sheet link or id), copies its Reports rows whose ID is not already
    here (with marks and notes), and copies each picture into this Pictures folder (new file id in the row). Logs
    "Brought over N reports (M pictures), skipped K already here."
- [ ] **Step 1: Write the failing tests** in `server.test.js`:
  - `ptList pages newest first and counts everything`: 2,500 stored rows (mixed kinds, ratings 0–5, statuses) →
    page 1 has 2,000 rows, newest first, `more` true; `ptList(2000)` has 500, `more` false; counts, `newCount`,
    `average` equal those computed over all 2,500.
  - `ptList refuses strangers`: active `""` → throws `NO_ACCESS`.
  - `marks, notes and delete`: `ptMark(id,"Done")` → Status Done, Changed by the active e-mail; `ptMark(id,"Gone")`
    throws; `ptNote(id, "x".repeat(1500))` keeps 1,000; `ptDelete(id)` → row on Deleted, gone from Reports, picture
    trashed for the owner and left for an editor whose `setTrashed` throws.
  - `a viewer cannot write`: `ss.getEditors()` throws → `ptList().canEdit === false`.
  - `moved scripts pass reports on`: after `moveTo()` with a good address, `doPost` forwards and returns the new
    answer; a forward answering HTML, 500, or `ok:false` → `{"ok":false,"why":"busy"}`; nothing is stored locally.
    `moveTo()` with `"https://example.com"` logs a refusal and changes nothing.
  - `bringOver skips ids already here`: old sheet with 3 rows (one ID already here, one with a picture) → 2 added
    with their marks and notes, 1 picture copied.
- [ ] **Step 2: Run them to see them fail** · `node --test server/feedback_dashboard/test/server.test.js` · FAIL.
- [ ] **Step 3: Implement the functions above** in `server.js` (and extend the stand-ins as needed).
- [ ] **Step 4: Run them to see them pass** · same command · all pass.

### Task 3: The dashboard page and the single paste-in file

**Files:**
- Create: `server/feedback_dashboard/dashboard.html`, `server/feedback_dashboard/dashboard.js`,
  `server/feedback_dashboard/build.py`, `server/feedback_dashboard/test/dashboard.test.js`,
  `server/feedback_dashboard/test/fake_run.js`, `tests/test_feedback_dashboard.py`
- Generated: `server/feedback_dashboard/PostTerraFeedback.gs`

**Interfaces:**
- Consumes: Task 2's `ptList`, `ptPicture`, `ptMark`, `ptNote`, `ptDelete` through
  `google.script.run.withSuccessHandler(f).withFailureHandler(g).<name>(…)`.
- Produces:
  - `dashboard.js` ends with `if (typeof module !== "undefined") module.exports = PT; else boot();`. `PT` has the
    pure helpers `stars(n) -> "★★★★☆" | "—"`, `firstLine(text, n=80)`, `when(iso) -> "9 Dec 14:02"` (viewer's time
    zone), `matches(report, {kind, status, q}) -> boolean` (search: message, contact, details, note; case-insensitive),
    `mailto(contact) -> string` (`"mailto:" + contact + "?subject=Your%20SketchMapper%20feedback"` only when contact
    matches `^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$`, else `""`).
  - `build.py` (no arguments): writes `PostTerraFeedback.gs` = a header comment (what it is, "paste this whole file
    into Code.gs", where the setup guide is) + `server.js` + `var DASHBOARD_HTML = <json.dumps of dashboard.html with
    /*DASHBOARD_JS*/ replaced by dashboard.js>;`. `build(text_only=True) -> str` returns it without writing (for the
    freshness test).
  - `fake_run.js` defines `window.google.script.run` over `window.FAKE_DATA` (for the Edge test and pictures).
- Page behaviour (spec, "The dashboard page"): header "N new · M in all", one count per kind, "★ 3.9 average", ↻;
  refresh on `visibilitychange` to visible; filters kind and status (All/New/Seen/Done) and a search box; rows with a
  dot for New, kind, stars, `when(received)`, version (parsed from details "App version: …" or "—"), `firstLine`, 📷;
  the opened report with the whole message (`white-space: pre-wrap`), the picture via `ptPicture` (click → full size in
  an overlay), the details, contact + Write back (hidden when `mailto` is `""`), the three marks and the note (saved on
  blur, "changed by … on …" under it), Delete with a confirm. Opening a New report calls `ptMark(id,"Seen")` when
  `canEdit`. Viewers see no marks, note box or Delete. "Show older" when `more`. `NO_ACCESS` shows "You don't have
  access. Ask the owner to share the PostTerra feedback folder with you."; a `moved` address shows a bar "This
  dashboard has moved." with a link (`target="_top"`). Light and dark by `prefers-color-scheme`; SketchMapper's look
  (Segoe UI, soft cards, blue primary `#2f6fde`); one column under 760 px (list, then the report with a Back button).
- [ ] **Step 1: Write the failing tests**
  - `dashboard.test.js`: `stars(0) === "—"`, `stars(3) === "★★★☆☆"`; `firstLine("a\nb") === "a"`; `matches` finds
    "door" in a note and ignores case; `mailto("ali@example.com")` gives the link;
    `mailto rejects anything but a plain address`: `"a@b.co?bcc=x@y.z"`, `"javascript:alert(1)//@x.co"`,
    `"a@b"`, `""` → `""`.
  - `tests/test_feedback_dashboard.py`:
    - `test_node_tests_pass`: runs `node --test` on both test files (skip if `node` is missing); exit code 0.
    - `test_bundle_is_up_to_date`: `build.build(text_only=True)` equals the file on disk.
    - `test_page_loads_nothing_from_outside`: the built page has no `src="http`, `href="http`, `<link`, `@import`
      and `dashboard.js` has no `innerHTML` and no `</script`.
    - `test_page_shows_reports_as_text` (skip if no Edge or Chrome): a temp page (built HTML + `fake_run.js` + data:
      3 reports, one with message `<img src=x onerror=alert(1)><script>alert(2)</script>`) dumped with
      `msedge --headless=new --disable-gpu --virtual-time-budget=5000 --dump-dom file:///…` → the DOM holds
      `&lt;img src=x onerror` and no element `img` with an `onerror` attribute; the header text holds "1 new · 3 in
      all".
- [ ] **Step 2: Run them to see them fail** · `node --test server/feedback_dashboard/test/dashboard.test.js` and
  `python -m pytest tests/test_feedback_dashboard.py -q -p no:cacheprovider` · FAIL.
- [ ] **Step 3: Write `dashboard.html`, `dashboard.js`, `fake_run.js` and `build.py`; run `python
  server/feedback_dashboard/build.py`.**
- [ ] **Step 4: Run them to see them pass** · same commands · all pass.

### Task 4: The app sends to the dashboard (feedback.py)

**Files:**
- Modify: `postterra_sketchmapper/feedback.py`, `tests/test_feedback.py`

**Interfaces:**
- Removes: `FORM_LINK`, `FormConfig`, `parse_form_link`, `form_body`, `_FORM_PATH`, `_FIELDS`, `REFUSED`.
- Produces:
  - `RECEIVER_URL = ""`; `SETTING_KEY = "feedback/receiver_url"`; `MAX_DETAILS = 8000`; `MAX_PICTURE = 1_500_000`.
  - `receiver_ok(url: str) -> bool`: `https://script.google.com/macros/s/<[A-Za-z0-9_-]+>/exec`.
  - `Report.picture_jpeg: bytes` (replaces `screenshot_png`). `to_json()` adds `"picture": base64` only when there is
    one; `from_json` reads it (ValueError unless base64 of JPEG bytes, FF D8 FF, ≤ `MAX_PICTURE`) and still reads
    reports without it.
  - `report_body(report) -> bytes`: UTF-8 JSON `{"v":1,"id","created","kind","rating","message","contact","details"}`
    + `"picture"` when present; details cut to `MAX_DETAILS`.
  - `read_answer(data: bytes | None) -> dict`: the JSON object, or `{}`.
  - `Sender(fetcher, folder, url: str | None, now=time.time)`; `ready()` = bool(url). `_post` posts
    `report_body` as `application/json` with `follow_redirects=True` and calls `answered(state, sentence, outcome)`,
    outcome one of `sent`, `offline`, `busy`, `refused`, `odd`:
    - 200 and answer `ok is True` and `id == report.id` → drop, count, `("sent", SENT, "sent")`.
    - offline or status 0 → `("queued", OFFLINE, "offline")`.
    - answer `ok is False` and why `busy` → `("queued", BUSY, "busy")`.
    - answer `ok is False` otherwise → `("queued", REFUSED_BY.format(why=…), "refused")`.
    - anything else (an HTML page, a sign-in page, another id, a 5xx) → `("queued", ODD.format(status=…), "odd")`.
  - Flush goes on after `sent` and `refused` and stops on the rest.
  - Sentences (exact):
    - `NOT_SET_UP = "Sending isn't switched on in this copy yet: your report is kept on this PC and goes out once it is. Save to file… keeps a copy now."`
    - `BUSY = "The PostTerra feedback page is busy just now: your report is kept and goes out by itself later."`
    - `REFUSED_BY = "The PostTerra feedback page did not take it ({why}). It is kept and tried again later."`
    - `ODD = "The PostTerra feedback page did not answer as expected (answer {status}). Your report is kept and tried again later."`
    - `SENT`, `OFFLINE`, `LIMIT`, `NOT_KEPT` unchanged.
  - `report_html` shows the picture as `data:image/jpeg;base64,…`.
- [ ] **Step 1: Write the failing tests** (replace the form tests; keep the outbox, limit, flush, scrub, error and
  HTML tests, switching `_cfg()` to a receiver URL and `FakeFetcher`'s default answer to
  `(json.dumps({"ok": True, "id": <the posted id>}), 200, False)`, read from the body it was given):
  - `test_receiver_ok`: the `https://script.google.com/macros/s/AKfy_x-1/exec` form passes; `http://…`, another host,
    `/dev`, `""` fail. `test_shipped_receiver_is_a_receiver`: `RECEIVER_URL == "" or receiver_ok(RECEIVER_URL)`.
  - `test_report_body_is_json_with_only_what_was_given`: no `picture` key without one; with one, base64 of it.
  - `test_sent_only_on_the_scripts_own_answer`: `ok` true with another id → queued (odd); `{"ok":false,"why":"busy"}`
    → queued busy; `{"ok":false,"why":"bad kind"}` → queued refused, sentence names "bad kind".
  - `test_a_google_error_page_keeps_the_report`: `(b"<html>Script function not found: doPost</html>", 200, False)` →
    queued odd, the report still in the outbox, a running flush stops.
  - `test_a_refused_report_does_not_hold_up_the_rest`, `test_a_send_during_a_flush_never_posts_a_report_twice`:
    updated to the new answers.
  - `test_outbox_reports_from_the_form_version_still_go`: an outbox file written in the old shape (no `picture`) →
    `items()` returns it and a flush sends it.
  - `test_outbox_keeps_the_picture`: a report with a JPEG waits and comes back with the same bytes; a file with a
    PNG `picture` is dropped as broken.
  - End-to-end with a local server that answers like Google: `POST /macros/s/T/exec` → 302 to `/echo?k=1`, `GET
    /echo` → the JSON answer (`test_end_to_end_through_googles_redirect`); and a server that sends the POST to
    `/ServiceLogin` (HTML 200) → kept (`test_a_receiver_that_asks_for_sign_in_keeps_the_report`).
- [ ] **Step 2: Run them to see them fail** · `python -m pytest tests/test_feedback.py -q -p no:cacheprovider` · FAIL.
- [ ] **Step 3: Implement the changes above in `feedback.py`** (module docstring: reports go to the team's private
  feedback page, docs/feedback-setup.md; the picture goes too, when ticked).
- [ ] **Step 4: Run them to see them pass** · same command · all pass.

### Task 5: The window (feedback_dialog.py)

**Files:**
- Modify: `postterra_sketchmapper/ui/feedback_dialog.py`, `tests/test_feedback_dialog.py`, scratch
  `feedback_shots.py`

**Interfaces:**
- Consumes: Task 4's `RECEIVER_URL`, `SETTING_KEY`, `receiver_ok`, `Report.picture_jpeg`, `MAX_PICTURE`,
  `Sender(…, url)`.
- Produces:
  - `receiver_url() -> str | None` (replaces `form_config`): the setting, then `RECEIVER_URL`, the first that passes
    `receiver_ok`.
  - `_jpeg(pixmap) -> bytes` (replaces `_png`): at most `SHOT_MAX_WIDTH` (1600) wide, quality 80; if over
    `fb.MAX_PICTURE`, quality 60, then 1200 wide.
  - `_sender_for(win)` sets `s.url = receiver_url()`; `flush_outbox_later` checks `receiver_url()`.
  - Copy (exact): picture tick "A picture of the window"; preview line `f"Picture: included (JPEG, {kb} KB)"`;
    the privacy note "Nothing else leaves your PC: no projects, no files, no name. Reports go to the PostTerra team's
    private feedback page."; after saving `f"Saved as {name} in {folder}. It opens in any web browser."`.
- [ ] **Step 1: Write the failing tests** (update the existing ones for the rename):
  - `test_receiver_url_from_the_setting`: with `fb.RECEIVER_URL = ""` → `None`; a good setting → it; `"nonsense"` →
    `None`. `test_a_bad_setting_falls_back_to_the_shipped_receiver`.
  - `test_picture_is_a_small_jpeg`: a 3000×2000 noisy pixmap → bytes start FF D8 FF, ≤ `fb.MAX_PICTURE`, width ≤
    1600.
  - `test_ticked_picture_is_sent`: ticking the picture puts `picture_jpeg` in `report()`; unticked → `b""`; the
    preview shows "Picture: included (JPEG,".
  - `test_save_message_does_not_mention_e_mail`: after `save_to` through `_save_file`'s message path, the state text
    has "opens in any web browser" and no "e-mail".
  - `test_waiting_reports_are_retried_while_the_app_stays_open`: switched to a receiver URL and JSON answers.
- [ ] **Step 2: Run them to see them fail** · `python -m pytest tests/test_feedback_dialog.py -q -p no:cacheprovider`.
- [ ] **Step 3: Implement**; update `feedback_shots.py` (receiver URL, JSON-answering local server).
- [ ] **Step 4: Run them to see them pass**, then the related set:
  `python -m pytest tests/test_feedback.py tests/test_feedback_dialog.py tests/test_feedback_dashboard.py
  tests/test_community.py tests/test_ambientcg.py tests/test_ui_mappicker.py tests/test_ui_maptools.py -q
  -p no:cacheprovider` · all pass.

### Task 6: Setup guide, then the whole check

**Files:**
- Rewrite: `docs/feedback-setup.md`
- Notes: the shared notes file `send-feedback.md`; memory `sketchmapper-send-feedback.md`

- [ ] **Step 1: Write `docs/feedback-setup.md`** following the spec's "Setup by the owner" seven steps and "Which
  Google account, and moving later" four steps, in plain English. Copy the file
  `server/feedback_dashboard/PostTerraFeedback.gs`. Say which deployment is which, what Editors and Viewers can do,
  the "Google hasn't verified this app" screen, **Manage deployments › New version** after a code change, the daily
  cap, and Delete. Use no e-mail address.
- [ ] **Step 2: Full test suite** (after checking nothing heavy runs): `python -X faulthandler -m pytest -q
  --ignore=tests/test_festive_shots.py -p no:cacheprovider -o faulthandler_timeout=120` · Expected: all pass.
- [ ] **Step 3: Pictures.** App window on the hidden desktop (`feedback_shots.py`): light, dark, 1024×600, "Sent".
  Dashboard in headless Edge with `fake_run.js` sample data: light, dark (`--force-dark-mode`), 1280×720, 390×844,
  an opened report with a picture, the no-access page, the moved bar. Look at every picture.
- [ ] **Step 4: Whole-change review** by a fresh reviewer; fix what it finds (test first).
- [ ] **Step 5: Notes**: the shared notes file and memory (no e-mail address).
