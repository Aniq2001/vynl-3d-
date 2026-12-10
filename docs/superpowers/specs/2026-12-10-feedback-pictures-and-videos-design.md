# Send feedback: pasted pictures and videos — design

Date: 2026-12-10. Asked for by Aniq: "add image copy paste method so I can see what's wrong, and people can send video
so us developers can fix the problem".

## Why

A typed report of a bug ("the menu shakes") is hard to act on. A picture shows where; a short video shows how it
happens. Today Help › Send feedback… can add one picture of the PostTerra window and nothing else.

## What the person sees

```
 What is it?  [Problem] [Idea] [Praise] [Criticism]      ☆☆☆☆☆
 ┌ message ──────────────────────────────────────────────┐
 │ …                                                      │
 └────────────────────────────────────────────────────────┘
 Pictures and video (optional)
 [ ▣ ][ ▣ ][ ▣ ]  [Paste picture  Ctrl+V]  [● Record the problem]  [Attach a video…]
   ×    ×    ×      ▶ recording.mp4  0:42 · 3.1 MB  ×
 Your e-mail (optional) …
 Add to the report (optional)  ☐ A picture of the window  ☐ App version …
```

- **Pictures:** Ctrl+V anywhere in the dialog (also in the message box) with a picture on the clipboard adds it;
  the Paste picture button does the same; dropping picture files (PNG, JPG, BMP, GIF, WebP) on the dialog adds them.
  Each shows as a small thumbnail with × to remove; a click shows it full size (the window that already exists for
  the window picture). At most 5 pictures in all, the ticked window picture counting as one. Text on the clipboard
  still pastes as text into the message box.
- **Record the problem:** the dialog steps aside, a small floating "● Recording 0:12 — Stop" strip shows, the person
  repeats the problem in PostTerra, presses Stop (or it stops by itself at 60 s), and the dialog comes back with the
  video attached. Esc is left to PostTerra while recording (it cancels tools); it stops the recording only when the
  strip itself has the focus.
- **What a recording shows (Aniq chose B):** every visible PostTerra window layered as it is on screen — the main
  window, its menus and the ☰ panel, drop-down lists, tooltips and PostTerra's own dialogs — plus a drawn mouse
  pointer, on a plain background the size of the main window. Each frame is made from PostTerra's own window
  pictures; never the desktop, other programs or notifications; no sound. The Recording strip itself is left out.
- **Attach a video…:** a file picker for a recording the person already has (MP4, MOV, WebM, MKV, AVI, WMV). Dropping
  such a file on the dialog does the same. Larger than 25 MB is refused with: "That video is larger than 25 MB. Use
  Record the problem (it keeps videos small), or trim it first."
- One video per report (recorded or attached; a second replaces the first after a question).
- "What will be sent" lists each picture and the video by size. The footer sentence changes to: "Nothing else leaves
  your PC: no projects, no other files, no name."
- **Save to file…** keeps the page it writes today, with every picture in it; a video is saved next to it with the
  same name and its own extension, and the page names that file.

## How it reaches the team (option 1, chosen)

Through the existing Google script (server/feedback_dashboard: server.js, dashboard.html, dashboard.js, built into
PostTerraFeedback.gs by build.py). No new account, nothing secret in the app.

- **Report format v2**, used only when a report has more than one picture or a video; a report with at most one
  picture and no video is still sent as v1 exactly as today, so it keeps working before the owner updates the script.
  v2 = v1's fields without `picture` + `pictures` (list of up to 5 base64 JPEGs, each ≤ 1.5 MB, made with the
  existing `_jpeg` sizing; the ticked window picture, if any, is the first) + optional `video`
  `{id, name, bytes, parts, type}`. Sizes: MB means 1,000,000 bytes (as MAX_PICTURE today); a piece is 4 MiB
  (4,194,304 bytes, a multiple of 256 KiB as Drive's upload in parts needs), the last piece smaller.
- **The video goes in pieces after its report:** each piece is one POST `{v: 2, part_of: <report id>, video: <id>,
  index, parts, data: base64}`. When the report arrives, the script starts one Drive upload-in-parts for
  Videos/<report id>.<ext> (Drive's resumable upload, reached with UrlFetchApp and the script's own token) and keeps
  its address with the report; each piece is passed straight on to it, so nothing is ever joined in memory and no
  piece files are left about. The update adds one Google permission (connect to an external service: used only to
  talk to Google Drive); the owner ticks it once when running setup.
- **Answers to a piece:** `{ok: true, id: <report id>, index}` when taken (also when that piece was taken before);
  `{ok: false, why: "busy"}` to try again later; `{ok: false, why: "no video wanted: …"}` when it never will be
  (the report is unknown, deleted, was kept without its video, or the piece doesn't match the declared parts and
  bytes): the app then drops the video. The script only takes pieces for a stored report that declared that video,
  and checks the pieces add up to `video.bytes`.
- **A dropped video:** when the outbox drops a video (7 days, or past 3 videos) after its report went, the app sends
  `{v: 2, part_of, video, dropped: true}` and the row says "The video did not arrive". If the report itself has not
  gone yet, it goes without the video (as v1 when it then fits), with "A video was attached but could not be sent"
  added to its details.
- **The app's side:** the report goes first (as today). Its video waits in the outbox (outbox/videos/<report id>.*
  plus which pieces were taken) and its pieces go one after another, now and on later flushes, until all are taken.
  A video in the outbox is kept at most 7 days and at most 3 videos are kept; the oldest goes first. A report whose
  video is dropped this way is not resent; its row says "The video did not arrive".
- **Limits on the Google side:** at most 5 pictures and 1 video per report; 25 MB per video; pictures 100 MB a day
  (v1 and v2 together, up from 50 MB) and videos 300 MB a day, charged when the report arrives from its declared
  size; the existing 500 reports a day. Past a day's budget, or when the owner's Drive has under 1 GB free, the
  report is kept without them, with a note, as pictures are today — a full Drive never stops text reports.
- **The dashboard:** a report's pictures show as a row of thumbnails (click: full size); its video shows as a link that
  opens it in Google Drive in a new tab (the page itself still loads nothing from outside), or "Video arriving (3 of
  7 pieces)" until it is complete, or "The video did not arrive". Deleting a report bins its
  pictures and video as it bins the picture today. Moving to another account: forward_ forwards v2 reports and
  pieces like reports; bringOver carries pictures and complete videos (a video still arriving is not carried). An
  owner who has moved updates the old account's script too (the docs say so).
- **If the script is still the old one,** it answers a v2 report "unknown report version": the report waits in the
  outbox (as a refused report does today) and goes out once the script is updated. The sentence shown is "The PostTerra
  feedback page needs an update to take pictures or videos: your report is kept and goes out once it has it."

## The owner's one-time step

docs/feedback-setup.md gets a short "Updating the script" part: paste the new PostTerraFeedback.gs, run setup once
(it makes the new Videos folder and asks for the one new permission, Select all; setup only makes what is missing),
then Deploy › Manage deployments › edit each
deployment › Version: New version. The addresses stay the same, so no new app build is needed for the address.

## Goals, non-goals, anti-goals

- Goals: paste and drop pictures; record the PostTerra window; attach an existing recording; all of it arrives on
  the dashboard next to the report; old app copies and the old script keep working.
- Non-goals: sound; editing or trimming videos; recording other windows or the desktop; videos over 25 MB; a new
  storage service or account.
- Anti-goals: anything that sends a file the person didn't add; a report lost because its video failed (the report
  always goes first and on its own); a frozen dialog while a video is read or sent.

## Constraints

- No new packages: recording uses Qt Multimedia from the installed PySide6 6.12 (MP4/H.264 through its FFmpeg
  backend), feeding it the app's own window pictures at about 10 per second, at most 1280 wide. If Qt Multimedia can't
  make an MP4 on a PC, Record the problem is shown greyed out with that reason; attaching still works.
- Tests make no network calls and never touch real settings (POSTTERRA_HOME); the Node tests cover the script side.
- The app never shows or stores the owner's data; the receiving address can still only add.

## Approaches considered

1. **Through the existing Google script, videos in pieces** — chosen: no account, no secret, fits Google's free
   limits up to 25 MB; costs the owner one script update.
2. A separate file service (Supabase Storage, Cloudflare R2) — larger files, but someone must make an account and
   the app would carry a key: rejected.
3. No upload: Save to file… makes a zip to e-mail — easy, but most people never send it: rejected.

Video source: both Record the problem (main way: small, PostTerra only) and Attach a video… (for a recording made
already), as Aniq chose.

## Left to the builder

The exact recording pipeline in Qt Multimedia (frame input class, encoder settings to land near 1–4 MB a minute),
thumbnail sizes, how pieces are joined in Apps Script within its memory and 6-minute limits, the dashboard's layout
of thumbnails and the player, and test doubles for the recorder.
