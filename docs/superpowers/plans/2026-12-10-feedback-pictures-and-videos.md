# Send feedback: pasted pictures and videos — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Help › Send feedback… takes up to 5 pictures (pasted, dropped or the window picture) and one video (recorded in PostTerra or attached), and the team's Google script stores them next to the report.

**Architecture:** The app keeps sending v1 reports unchanged; a report with more than one picture or a video goes as v2, and its video follows in 4 MiB pieces that the script passes straight into one Drive resumable upload. Recording composes PostTerra's own visible windows plus a drawn pointer into frames and encodes them with Qt Multimedia's FFmpeg backend (after preloading its DLLs, see Task 1).

**Tech Stack:** Python 3.13, PySide6 6.12 (QtWidgets, QtMultimedia), Google Apps Script (V8) tested under Node 22 with `server/feedback_dashboard/test/fakes.js`.

**Spec:** `docs/superpowers/specs/2026-12-10-feedback-pictures-and-videos-design.md`

## Global Constraints

- No new packages. Recording uses Qt Multimedia from PySide6 6.12 only; if it can't make an MP4, Record the problem is greyed out with the reason; attaching still works.
- Tests make no network calls and never touch real settings (POSTTERRA_HOME); never capture the user's screen (window/widget grabs only).
- MB = 1,000,000 bytes. Pictures: at most 5 per report, each a JPEG ≤ `MAX_PICTURE` (1,500,000) made with `_jpeg`. Video: one per report, ≤ 25,000,000 bytes; piece = 4,194,304 bytes (last smaller).
- Video types: .mp4 video/mp4, .mov video/quicktime, .webm video/webm, .mkv video/x-matroska, .avi video/x-msvideo, .wmv video/x-ms-wmv.
- Outbox videos: kept at most 7 days and at most 3 videos (oldest dropped first).
- Google limits: pictures 100,000,000 bytes a day (v1 + v2), videos 300,000,000 bytes a day charged at report arrival from `video.bytes`; Drive with under 1,000,000,000 bytes free keeps reports without media; 500 reports a day as today.
- Exact copy (from the spec): "That video is larger than 25 MB. Use Record the problem (it keeps videos small), or trim it first." · "Nothing else leaves your PC: no projects, no other files, no name." · "The PostTerra feedback page needs an update to take pictures or videos: your report is kept and goes out once it has it." · "A video was attached but could not be sent" · "The video did not arrive" · "Video arriving (3 of 7 pieces)".
- Recording: every visible PostTerra top-level window (main window, menus, ☰ panel, drop-downs, tooltips, its dialogs) layered as on screen, plus a drawn pointer, on a plain background the size of the main window; never the desktop or other programs; no sound; the Recording strip left out; about 10 frames a second; at most 1280 wide; stops at 60 s; Esc stops only when the strip has the focus.
- `server/feedback_dashboard/PostTerraFeedback.gs` is generated: change server.js / dashboard.html / dashboard.js, then run `python server/feedback_dashboard/build.py`.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never commit .agents/ .claude-flow/ .claude/ .mcp.json .swarm/ CLAUDE.md .superpowers/ or .gitignore changes.

## Rulings made while planning

- Ruling: the spec says the update adds one Google permission; it adds none — `forward_` already uses UrlFetchApp (external requests) and DriveApp already holds the Drive scope that `ScriptApp.getOAuthToken()` carries. The owner steps drop "asks for the one new permission". Cost if wrong: Google shows a permission screen at setup; setup's existing requireAllScopes path already handles that.
- Ruling: the resumable upload's address is kept in Script Properties (`VIDEO_<report id>`), not in the Sheet the team reads. Cost if wrong: none for users; a property per arriving video.
- Ruling: the Sheet gains two columns at the end of HEADER, "More pictures" (comma-separated Drive ids of pictures 2–5) and "Video" ("" none, "Arriving <taken> of <parts>", "Did not arrive", or the Drive file id); "Picture" keeps the first picture, so old rows and old dashboards still read.

## Review Focus

1. Clipboard holding both a picture and text (an image copied from a web page) → a picture is added; text alone pastes as text into the message box. → Task 5 test `test_paste_prefers_the_picture_but_text_still_pastes`.
2. The attached video file is moved or deleted between attaching and Send → Send says it can't be read and keeps the dialog open; nothing half-sent. → Task 5 test `test_an_attached_video_gone_before_send`.
3. A very large pasted picture (7680×4320 screenshot) → added, shrunk to a JPEG ≤ 1,500,000 bytes, never refused. → Task 5 test `test_a_huge_pasted_picture_is_shrunk`.
4. The app closes or the dialog is cancelled while recording → recording stops, the half file is deleted, nothing is left in the outbox. → Task 4 test `test_closing_while_recording_leaves_nothing`.
5. A piece is answered "busy" midway, then the app restarts → the next flush resumes from the first piece not taken, never resending taken ones. → Task 3 test `test_pieces_resume_after_a_restart`.

---

### Task 1: Make Qt's FFmpeg recorder load

**Files:**
- Create: `postterra_sketchmapper/ui/media.py`
- Test: `tests/test_media.py`

**Interfaces:**
- Produces: `load_ffmpeg() -> bool` (preloads PySide6's `avutil-*.dll, swresample-*.dll, swscale-*.dll, avcodec-*.dll, avformat-*.dll` with `ctypes.WinDLL`, in that order, once; True when all loaded; no-op True off Windows); `can_record() -> tuple[bool, str]` (True, "" when an MPEG4/H.264 QMediaRecorder can be made after `load_ffmpeg()`; else False and a plain reason such as "Recording needs Qt's video encoder, which could not be loaded on this PC.").

- [ ] **Step 1: Write the failing test** — `test_load_ffmpeg_is_idempotent` (two calls both return the same bool), `test_can_record_says_why_when_it_cannot` (monkeypatch `load_ffmpeg` to return False → `(False, reason)` with reason non-empty), `test_frames_become_an_mp4` (skip unless `can_record()[0]`: send 5 RGBA 320×240 frames through QVideoFrameInput → QMediaRecorder to `tmp_path/"t.mp4"`; file exists and > 0 bytes; finish within 20 s of event loop).
- [ ] **Step 2: Run** `python -m pytest -q tests/test_media.py` — Expected: FAIL, no module `media`.
- [ ] **Step 3: Implement** `media.py`; find the DLLs by glob in `Path(PySide6.__file__).parent` (names are version-specific). Background: the notes file `qt-video-recording.md` in the side-session notes folder; without the preload Qt silently falls back to the "windows" backend and errors "Failed to start recording".
- [ ] **Step 4: Run** the same command — Expected: PASS (3 passed, or 2 passed 1 skipped on a PC without the encoder).
- [ ] **Step 5: Commit** `git add postterra_sketchmapper/ui/media.py tests/test_media.py` — "Video: load Qt's FFmpeg encoder so PostTerra can record MP4s".

### Task 2: Reports with several pictures and a video (model, body, outbox)

**Files:**
- Modify: `postterra_sketchmapper/feedback.py` (Report, report_body, report_html, Outbox, constants)
- Test: `tests/test_feedback.py`

**Interfaces:**
- Produces: constants `MAX_PICTURES = 5`, `MAX_VIDEO = 25_000_000`, `PIECE = 4_194_304`, `KEEP_VIDEO_DAYS = 7`, `KEEP_VIDEOS = 3`, `VIDEO_TYPES: dict[str, str]` (extension → MIME, Global Constraints), `NEEDS_UPDATE` (exact copy). `Report.pictures: list[bytes]` (JPEGs, window picture first) replacing `picture_jpeg` (keep a read-only `picture_jpeg` property = first picture or b"" so old callers read); `Report.video: Video | None` where `@dataclass Video: id: str (12 hex), name: str, bytes: int, type: str, path: str (absolute path of the file to send)`. `Report.needs_v2() -> bool` (more than one picture or a video). `report_body(report) -> bytes`: v1 exactly as today when not `needs_v2()`; else `{"v": 2, …v1 fields…, "pictures": [base64…], "video": {"id","name","bytes","parts","type"}}` with no `"picture"`. `piece_body(report_id, video, index, data) -> bytes` = `{"v": 2, "part_of", "video", "index", "parts", "data": base64}`; `dropped_body(report_id, video_id) -> bytes` = `{"v": 2, "part_of", "video", "dropped": true}`. `Outbox.add(report)` copies `report.video.path` into `outbox/videos/<report id><ext>` (atomic) and writes the report JSON with `video.path` pointing at the copy; `Outbox.video_state(report_id) -> dict | None` / `Outbox.set_video_state(report_id, state)` for `{"report_sent": bool, "taken": int}` in `outbox/videos/<report id>.json`; `Outbox.prune()` also drops videos older than 7 days and all but the newest 3, returning the report ids whose videos it dropped (`list[str]`).
- [ ] **Step 1: Write the failing tests** — `test_one_picture_and_no_video_still_goes_as_v1` (body == today's v1 bytes for a report with one picture), `test_v2_body_has_all_pictures_window_first_and_the_video` (3 pictures + video → `v == 2`, `"picture" not in d`, `len(d["pictures"]) == 3`, `d["video"]["parts"] == 7` for a video of `6 * PIECE + 10` bytes), `test_pieces_cover_the_video_exactly` (concatenated `data` of every `piece_body` for a 9,000,000-byte file == the file; each piece ≤ PIECE), `test_outbox_keeps_the_video_beside_the_report` (round trip; the copy exists; deleting the original doesn't matter), `test_outbox_drops_videos_after_7_days_and_keeps_3` (prune returns the dropped ids; reports themselves stay), `test_old_outbox_reports_with_one_picture_still_read` (a v1 JSON with "picture" → `pictures == [jpeg]`), `test_report_html_shows_every_picture_and_names_the_video`.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_feedback.py` — Expected: the new tests FAIL (AttributeError/KeyError).
- [ ] **Step 3: Implement** in `feedback.py`; `to_json/from_json` store `pictures` as a base64 list (accept old `picture`), each checked with `_picture`, at most `MAX_PICTURES`; `video` stored as a dict, its path must lie inside the outbox folder when read back (ValueError otherwise).
- [ ] **Step 4: Run** the same command — Expected: PASS, and every older test in the file still passes.
- [ ] **Step 5: Commit** — "Feedback: reports can hold up to 5 pictures and a video (v1 unchanged when they fit it)".

### Task 3: Sending pieces, dropped videos and the old script

**Files:**
- Modify: `postterra_sketchmapper/feedback.py` (Sender)
- Test: `tests/test_feedback.py`

**Interfaces:**
- Consumes: Task 2's `piece_body`, `dropped_body`, `Outbox.video_state/set_video_state/prune`.
- Produces: `Sender.send(report, done)` unchanged in shape. After the script answers ok for a report with a video, the Sender marks `report_sent` and sends pieces from `taken` on, one at a time; piece answers: `{"ok": true, "id": <report id>, "index": i}` → `taken = i + 1` (drop the video and its state after the last); `why == "busy"`, offline, odd → stop, keep; `why` starting `"no video wanted"` → drop the video. `flush()` sends waiting reports first (as today), then waiting pieces (oldest video first), then `dropped_body` for each id `prune()` returned whose report was already sent. A report whose video `prune()` dropped before it went is sent without it: video removed, `details` gets `"A video was attached but could not be sent"` appended (so it may go as v1). An answer `why == "unknown report version"` → state "queued", sentence `NEEDS_UPDATE`.
- [ ] **Step 1: Write the failing tests** — `test_the_report_goes_first_then_its_pieces_in_order`, `test_a_piece_taken_twice_is_harmless` (same answer for a repeated index moves `taken` once), `test_pieces_resume_after_a_restart` (Review Focus 5: busy at piece 3, new Sender on the same folder → posts start at index 2, never 0 or 1), `test_no_video_wanted_drops_the_video_not_the_report`, `test_a_dropped_video_is_told_to_the_script` (after 8 days: one `dropped` body posted), `test_a_report_whose_video_was_dropped_goes_without_it` (details end with the exact sentence; body v1 when one picture), `test_an_old_script_keeps_v2_reports_with_the_update_sentence`. Use `FakeFetcher` / `LaterFetcher` and `Clock` from the test file.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_feedback.py` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** in `Sender` (keep `_flushing`/`_waiters` as they are; pieces are read from the outbox copy with `f.seek(i * PIECE)`; a piece in flight is never posted twice).
- [ ] **Step 4: Run** — Expected: PASS, the whole file green.
- [ ] **Step 5: Commit** — "Feedback: videos go up in 4 MiB pieces after their report, resume after a restart".

### Task 4: Record the problem

**Files:**
- Create: `postterra_sketchmapper/ui/recorder.py`
- Test: `tests/test_ui_recorder.py`

**Interfaces:**
- Consumes: Task 1's `load_ffmpeg()`, `can_record()`.
- Produces: `compose_frame(main: QWidget, pointer: QPoint | None, leave_out: QWidget | None, max_width: int = 1280) -> QImage` — background = the main window's size filled with the palette's window colour; then every visible top-level `QWidget` of the app (`QApplication.topLevelWidgets()`) except `leave_out`, in stacking order (main window first, then by `isActiveWindow`/creation order, popups last), each `w.grab()` drawn at `w.frameGeometry().topLeft() - main.geometry().topLeft()`, clipped to the main window's rect; then a pointer arrow (12 px, white with dark outline) at `pointer` mapped the same way when inside; scaled so the width ≤ `max_width`, height even. `class ProblemRecorder(QObject)` with `start(main: QWidget, path: str) -> bool`, `stop() -> None`, `cancel() -> None` (stops and deletes the file), signals `finished(str path)` and `failed(str reason)`, `seconds_left` property; 10 frames a second from a QTimer, `MAX_SECONDS = 60` stops by itself. `class RecordingStrip(QWidget)` (frameless, on top, "● Recording 0:12 — Stop"; Esc stops only when it has focus), `strip.stop_requested` signal.
- [ ] **Step 1: Write the failing tests** — `test_a_frame_shows_a_menu_over_the_window` (main window 400×300 shows a QMenu at its (50,40): the frame pixel inside the menu's area has the menu's colour, not the window's), `test_the_strip_and_other_programs_never_show` (a frame with `leave_out=strip` has no strip pixels; only `QApplication.topLevelWidgets()` are ever drawn — assert `QScreen.grabWindow` is never called by monkeypatching it to raise), `test_the_pointer_is_drawn_where_the_mouse_is`, `test_frames_are_at_most_1280_wide_and_even`, `test_a_short_recording_makes_an_mp4` (skip unless `can_record()[0]`; record 1 s of an offscreen window → `finished` with a file > 0 bytes), `test_it_stops_by_itself_at_60_seconds` (monkeypatch `MAX_SECONDS = 0.3`), `test_closing_while_recording_leaves_nothing` (Review Focus 4: `cancel()` → no file, `finished` not emitted).
- [ ] **Step 2: Run** `python -m pytest -q tests/test_ui_recorder.py` — Expected: FAIL, no module.
- [ ] **Step 3: Implement** `recorder.py` (QVideoFrameInput with `Format_RGBA8888`, each QVideoFrame with start/end times at 100,000 µs steps; frames converted with `QImage.convertToFormat(Format_RGBA8888)`).
- [ ] **Step 4: Run** — Expected: PASS (recording tests may skip only where `can_record()` is False).
- [ ] **Step 5: Commit** — "Feedback: Record the problem films PostTerra's own windows and the pointer, nothing else".

### Task 5: The dialog — pictures and the video

**Files:**
- Modify: `postterra_sketchmapper/ui/feedback_dialog.py`
- Test: `tests/test_feedback_dialog.py`

**Interfaces:**
- Consumes: Task 2 `Report.pictures`, `Video`, `MAX_PICTURES`, `MAX_VIDEO`, `VIDEO_TYPES`; Task 4 `ProblemRecorder`, `RecordingStrip`; Task 1 `can_record()`.
- Produces: a "Pictures and video (optional)" row (heading via `_heading`) under the contact box: thumbnails (`QToolButton`s, objectName `FeedbackPicture`, with a × `FeedbackPictureRemove`), buttons `FeedbackPaste` ("Paste picture  Ctrl+V"), `FeedbackRecord` ("● Record the problem", disabled with `can_record()`'s reason as tooltip when False), `FeedbackAttachVideo` ("Attach a video…"), and a video line `FeedbackVideo` (name, m:ss when known, size, ×). Methods: `add_picture(image: QImage) -> bool` (False and a sentence when 5 already count, the ticked window picture included), `remove_picture(i: int)`, `paste() -> bool`, `attach_video(path: str) -> bool` (False and the exact 25 MB sentence when larger; a type outside VIDEO_TYPES refused), `set_video(path, seconds=None)` (asks "Replace the video you added?" when one is there), `start_recording()`. Ctrl+V: an event filter on the dialog and `message_edit` handles `QKeySequence.Paste` when the clipboard `hasImage()`; otherwise the normal paste. Drops: picture files and video files by extension. `report()` puts the ticked window picture first, then added pictures, and the video. `preview_text()` adds "Pictures: 3 (JPEG, 412 KB in all)" and "Video: clip.mp4, 3.1 MB". The privacy label becomes the exact new sentence. `save_to(path)` also copies the video to `path` with the video's extension and the page names that file.
- [ ] **Step 1: Write the failing tests** — `test_ctrl_v_adds_a_picture_and_shows_a_thumbnail`, `test_paste_prefers_the_picture_but_text_still_pastes` (Review Focus 1), `test_a_sixth_picture_is_refused_with_a_sentence`, `test_a_huge_pasted_picture_is_shrunk` (Review Focus 3: 7680×4320 → kept, JPEG ≤ 1,500,000), `test_dropping_files_adds_pictures_and_a_video`, `test_a_video_over_25_mb_is_refused_with_the_sentence` (a sparse 25,000,001-byte file), `test_a_second_video_asks_before_replacing`, `test_report_has_the_window_picture_first_then_the_added_ones`, `test_an_attached_video_gone_before_send` (Review Focus 2), `test_record_is_greyed_with_the_reason_when_it_cannot` (monkeypatch `can_record` → (False, "why")), `test_recording_hides_the_dialog_and_attaches_the_video` (fake recorder emitting `finished`), `test_save_to_keeps_the_video_beside_the_page`, `test_privacy_sentence_is_the_new_one`, and keep `test_fits_1024x600` passing.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_feedback_dialog.py` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** in `feedback_dialog.py`; pictures shrink through the existing `_jpeg`; video files are only stat'ed when added and opened when the report is made.
- [ ] **Step 4: Run** `python -m pytest -q tests/test_feedback_dialog.py tests/test_feedback.py tests/test_media.py tests/test_ui_recorder.py` — Expected: PASS.
- [ ] **Step 5: Commit** — "Send feedback: paste or drop pictures, record the problem, or attach a video".

### Task 6: The Google script takes v2 reports and video pieces

**Files:**
- Modify: `server/feedback_dashboard/server.js`, `server/feedback_dashboard/test/fakes.js`, `server/feedback_dashboard/test/server.test.js`; regenerate `PostTerraFeedback.gs`
- Test: `server/feedback_dashboard/test/server.test.js` (run by `tests/test_feedback_dashboard.py::test_node_tests_pass`)

**Interfaces:**
- Consumes: the bodies of Task 2 (`v: 2` report, piece, dropped).
- Produces: `HEADER` + `"More pictures", "Video"`; `setup()` adds the missing header cells to existing Reports/Deleted sheets and makes `Videos` (`VIDEOS_ID`). `checkReport_` accepts v1 as today and v2 (`pictures` 0–5 JPEGs ≤ MAX_PICTURE, no `picture`; optional `video` with 12-hex `id`, `name` ≤ 200 chars, `bytes` 1..25,000,000, `parts == ceil(bytes / 4194304)`, `type` in the six MIME types). `storeReport_` keeps pictures (budget `DAY_PICTURE_BUDGET = 100000000`), reserves the video in `DAY_VIDEO_BUDGET = 300000000` and, if allowed and Drive has ≥ `MIN_FREE = 1000000000` free (`DriveApp.getStorageLimit() - getStorageUsed()`, a limit of 0 meaning unlimited), starts a resumable upload: `UrlFetchApp.fetch("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable", {method: "post", contentType: "application/json; charset=UTF-8", headers: {Authorization: "Bearer " + ScriptApp.getOAuthToken(), "X-Upload-Content-Type": type, "X-Upload-Content-Length": String(bytes)}, payload: JSON.stringify({name: <report id> + ext, parents: [VIDEOS_ID]}), muteHttpExceptions: true})` → `Location` header kept in property `VIDEO_<report id>` as `{video, parts, bytes, type, session, taken: 0}`; row "Video" = "Arriving 0 of <parts>". `storePiece_(piece)` under the lock: unknown/deleted/no-video/mismatched → `{ok: false, why: "no video wanted: <reason>"}`; `index < taken` → `{ok: true, id, index}`; `index > taken` → `{ok: false, why: "busy"}`; else PUT the bytes to `session` with `Content-Range: bytes <start>-<end>/<bytes>`; 308 → `taken + 1`, row "Arriving <taken> of <parts>"; 200/201 with the file `id` → row "Video" = file id, property removed; anything else → busy. `dropped: true` → row "Did not arrive", property removed. `doPost` routes `part_of` bodies to these, forwarding them with `forward_` when MOVED_TO is set (its id check compares the report id). `report_` adds `pictures: <count>` and `video: "" | "arriving <t> of <p>" | "missing" | "ready"`. `ptDelete` bins every picture and the video. `bringOver` copies "More pictures" files and ready videos (not arriving ones).
- [ ] **Step 1: Write the failing tests** in `server.test.js` — v1 report unchanged (existing tests stay green); `v2 report keeps every picture`; `a sixth picture is refused`; `a video is started as one resumable upload` (fake fetch records the POST and its headers); `pieces go into that upload in order and the last makes the file` (308, 308, 200 `{"id":"vid1"}` answers → row "Video" == "vid1", property gone); `a repeated piece is answered ok and not sent again`; `a piece out of order is busy`; `a piece for an unknown, deleted or video-less report is not wanted`; `past the day's video budget the report is kept without its video, with a note`; `with under 1 GB free in Drive reports keep coming without media`; `a dropped video marks the row`; `deleting a report bins its pictures and video`; `a moved script forwards pieces`; `setup adds the two new columns to an existing sheet`. Extend `fakes.js`: `UrlFetchApp.fetch` answers may carry `headers` (returned by `getHeaders()` / `getAllHeaders()`), `ScriptApp.getOAuthToken = () => "token"`, `DriveApp.getStorageLimit/getStorageUsed` settable on `g`.
- [ ] **Step 2: Run** `node --test server/feedback_dashboard/test` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** in `server.js`, then `python server/feedback_dashboard/build.py`.
- [ ] **Step 4: Run** `node --test server/feedback_dashboard/test` and `python -m pytest -q tests/test_feedback_dashboard.py` — Expected: PASS (the generated file is current).
- [ ] **Step 5: Commit** — "Feedback script: takes several pictures and videos in pieces (Drive upload in parts)".

### Task 7: The dashboard shows pictures and videos

**Files:**
- Modify: `server/feedback_dashboard/dashboard.js`, `server/feedback_dashboard/server.js` (`ptPicture(id, index)`, `ptVideo(id)`), regenerate the .gs
- Test: `server/feedback_dashboard/test/dashboard.test.js`, `server/feedback_dashboard/test/server.test.js`, `tests/test_feedback_dashboard.py` (the headless-browser check that report text shows as text)

**Interfaces:**
- Consumes: Task 6 `report_.pictures`, `report_.video`.
- Produces: `ptPicture(id, index = 0)` (index 0 = "Picture", 1–4 from "More pictures"); `ptVideo(id) -> {url: "https://drive.google.com/file/d/<file id>/view"}` or `{}`. The detail view shows one thumbnail per picture (each fetched once, click: full size, as today) and for the video a link "Open the video in Google Drive" (`target="_blank"`, `rel="noopener"`), or "Video arriving (3 of 7 pieces)", or "The video did not arrive"; the list shows 📷 with the count and 🎬 when there is a video. Nothing from outside is loaded by the page itself.
- [ ] **Step 1: Write the failing tests** — dashboard: `several pictures show as several thumbnails`, `a ready video is a link, an arriving one says how far`, `a missing video says it did not arrive`; server: `ptPicture reads the nth picture`, `ptVideo gives the Drive address only for a ready video`.
- [ ] **Step 2: Run** `node --test server/feedback_dashboard/test` — Expected: FAIL.
- [ ] **Step 3: Implement**, rebuild the .gs.
- [ ] **Step 4: Run** `node --test server/feedback_dashboard/test` and `python -m pytest -q tests/test_feedback_dashboard.py` — Expected: PASS.
- [ ] **Step 5: Commit** — "Feedback dashboard: every picture and the video next to each report".

### Task 8: The owner's update steps

**Files:**
- Modify: `docs/feedback-setup.md`, `postterra_sketchmapper/feedback.py` (module docstring: what can leave the PC)
- Test: `tests/test_feedback_dashboard.py` (add `test_setup_doc_explains_updating_the_script`: the doc has a heading "Updating the script" mentioning "New version", "run setup" and that the address stays the same, and that a moved owner updates the old account's script too)

- [ ] **Step 1: Write the failing test.** **Step 2: Run** `python -m pytest -q tests/test_feedback_dashboard.py` — FAIL.
- [ ] **Step 3: Write** the part: paste the new PostTerraFeedback.gs into Code.gs, Save; Run `setup` once (makes Videos and the two new columns; makes only what is missing); Deploy › Manage deployments › the Receiving deployment › edit (pencil) › Version: New version › Deploy; the same for the Dashboard deployment; the addresses stay the same. Until then, reports with more than one picture or a video wait on users' PCs. If you moved accounts, update the old account's script the same way. Limits: 5 pictures and one 25 MB video per report; 100 MB pictures and 300 MB videos a day; under 1 GB free, reports come without media.
- [ ] **Step 4: Run** — PASS. **Step 5: Commit** — "Feedback setup: how to update the script for pictures and videos".

### Final check

- [ ] Run the two-pass suite (all tests except `test_ui_cut.py`, then `test_ui_cut.py` alone) with POSTTERRA_HOME set to a temp folder, and the self-test; fetch, rebase onto origin/main, push the tested sha to `origin` and `mine` (`git push <remote> <sha>:refs/heads/main`), fast-forward `C:/Users/User/Documents/ANIQ VYNL-3D/vynl-3d`.
