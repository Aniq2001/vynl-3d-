# Feedback dashboard: design

Date: 2026-12-09. Builds on `2026-12-09-send-feedback-design.md` (Help › Send feedback… in SketchMapper).

## Why

The owner wants the reports users send from Help › Send feedback… to land in a **private admin dashboard page** that
only the PostTerra team can open. Their words: "i dont want report send to my email. i want the report send to admin
dashboard … html only for us receive an report from users". So the Google Form → Sheet route of the first design is
replaced: no form, no e-mails, one page the team opens to read and work through reports.

## Goals

- A report the user sends shows up on the dashboard within seconds.
- The dashboard looks and works like the sketch the owner approved:

  ```
  PostTerra feedback                               5 new · 87 in all   ↻
  ───────────────────────────────────────────────────────────────────────
   Problems 31    Ideas 24    Praise 18    Criticism 14    ★ 3.9 average
   [All kinds ▾]  [All ▾ / New / Seen / Done]  [Search…               ]
  ───────────────────────────────────────────────────────────────────────
  ● Problem   ★★☆☆☆  9 Dec 14:02  v0.1.0  Push/Pull on a curved roof…  📷
  ● Idea        —    9 Dec 11:40  v0.1.0  More door styles, please
    Praise    ★★★★★  8 Dec 18:15  v0.1.0  The festive themes are lovely…
  ───────────────────────────────────────────────────────────────────────
   Click a report:
   Problem · ★★☆☆☆ · 9 Dec 2026 14:02
   When I push a wall with Push/Pull on a curved roof, the roof disappears…
   [picture of their window — click for full size]
   App 0.1.0 · Balanced graphics (Intel UHD 770) · Windows 11
   Last error: SketchMapper can't open roof.skp…
   Contact: ali@example.com   [Write back]
   Mark:  ( New )  ( Seen )  ( Done )     Note: [fixed in 0.1.2      ]
  ```

  New reports carry a dot; the top line counts each kind and averages the ratings; filters by kind and status; search
  over the text; marks New / Seen / Done and a short private note so the team knows what is handled; **Write back**
  only when the user typed an e-mail, opening the admin's own mail program with that address filled in.
- The window picture travels with the report when the user ticks it (the form could only take text).
- Only the owner, and people the owner shares one Google Drive folder with, can see any report.
- Free, nothing for the owner to run or look after, and no secret in the app.

## Non-goals

- No e-mail of any kind: no alert per report, no digest.
- No replying from inside the dashboard (Write back hands over to the admin's mail program).
- Users never sign in or make accounts.
- No charts beyond the counts and the average in the sketch.
- The dashboard is English only.

## Anti-goals (a failure even if it works)

- A secret, key or token inside the app.
- Report data readable by anyone outside the team, including through the address the app sends to.
- Text a user wrote running as code in an admin's browser (everything from a report is shown as plain text).
- A report counted as sent that Google did not store, or one stored twice because the app tried again.
- A setup the owner cannot do alone in about 15 minutes.

## Approaches

- **A. Google Apps Script (chosen by the owner).** One small script in the owner's Google account receives reports
  and serves the dashboard. Reports are kept in a Sheet and pictures in a Drive folder that the owner never needs to
  open. Free, no server, no secret in the app, pictures included, private by Google sign-in. Costs: Google shows a
  small grey banner on the page, and it takes 1–3 s to load.
- **B. Cloudflare (Worker + database + Cloudflare Access sign-in).** Faster, no banner, can use an own web address.
  Needs a new account and a longer, command-line setup; harder for the owner to change later.
- **C. Keep the Google Form and add a dashboard on top.** Dropped: the form cannot carry pictures, and the page still
  needs Google to host it.
- Ruled out: an HTML file on a PC (nothing online is listening when a user presses Send), and any public website
  (reports carry e-mail addresses).

## How it works

### The pieces

1. **The Google side** (new, kept in the repo under `server/feedback_dashboard/`): one Apps Script project the owner
   pastes into script.google.com. It holds the receiving code and the dashboard page. Its storage is one Drive
   folder, **PostTerra feedback**, holding the Sheet **Reports** (one row per report) and a **Pictures** folder.
2. **The app side**: `feedback.py` sends each report to the receiving address instead of the form; a few sentences in
   the window change.
3. **The setup guide** `docs/feedback-setup.md` is rewritten for this.

### Two addresses from one script

The owner makes two web-app deployments of the same script:

- **Receiving address** — *Execute as: Me*, *Who has access: Anyone*. The app posts reports here. It can only add
  reports. Opened in a browser it shows a plain "nothing here" page.
- **Dashboard address** — *Execute as: User accessing the web app*, *Who has access: Anyone with a Google account*.
  Everything runs with the visitor's own Google rights, so only people who can open the **PostTerra feedback** folder
  see anything. Everyone else gets "You don't have access. Ask the owner to share the PostTerra feedback folder."
  Sharing the folder as *Editor* lets someone mark and write notes; *Viewer* can only read.

**The gate.** The dashboard page and every function that reads or changes reports first check that the visitor's
e-mail is known and is the same account the script runs as. In the dashboard deployment that is always true (the
script runs as the visitor). In the receiving deployment Google gives a blank e-mail for anyone but the owner, so
strangers are refused even if they find the receiving address. A Workspace colleague of the owner's domain is seen
there as a different account and refused too. If Google ever changes these rules the gate refuses rather than
shows.

### Receiving a report (doPost)

- The body is JSON: `v` (1), `id` (the report's 12 hex characters), `created` (ISO time on the user's PC), `kind`,
  `rating` (0 = none, 1–5), `message` (≤ 4,000 characters), `contact` (empty or an e-mail, ≤ 120), `details`
  (≤ 8,000), and `picture` (optional, base64 JPEG, ≤ 1.5 MB once decoded).
- Anything else is refused with `{"ok": false, "why": "…"}`.
- A report whose `id` is already stored answers `{"ok": true, "id": …}` again and adds nothing, so a retry after a
  lost answer never makes a second row.
- Writes happen under a script lock.
- At most **500 reports a day** in all are taken. Past that the answer is `{"ok": false, "why": "busy"}`, and the app
  keeps the report and tries again later. This stops a flood of junk from filling the Drive.
- A picture is saved as `<id>.jpg` in **Pictures**; the row keeps the file's id.
- Row columns: Received (Google's time), Sent (the user's `created`), ID, Kind, Rating, Message, Contact, Details,
  Picture, Status (starts as New), Note, Changed by, Changed at.
- The answer is `{"ok": true, "id": "<id>"}` from the Content service. Google sends it behind a redirect: the app
  follows it.

### Sending from the app

- `RECEIVER_URL = ""` in `feedback.py` replaces `FORM_LINK`. It is filled in when the owner gives the receiving
  address; it is public, not a secret. The setting `feedback/receiver_url` overrides it, for tests and for trying a
  new address. The Google Form code goes (it never shipped with a link).
- A report is a JSON POST, with redirects followed. Checked on 12-09: Qt follows Google's 302 with a GET and reads
  the answer. A report counts as **sent only when the final answer is JSON with `ok: true` and its own `id`**. A
  sign-in page, an HTML error, `ok: false`, or no answer leaves it kept and tried again later, as today.
- The picture, when ticked, is a JPEG at most 1,600 px wide, quality about 80 (about 200–400 KB). It goes in the JSON
  and is kept in the outbox while the report waits.
- New wording in the window: the picture tick reads "A picture of the window". The preview line reads "Picture:
  included (JPEG, N KB)". The bottom note reads "Reports go to the PostTerra team's private feedback page". After
  Save to file the window says "Saved as … It opens in any web browser." (no suggestion to e-mail it).
- Unchanged: the outbox, the limit of 10 an hour, extras unticked by default, the preview, hiding home-folder names,
  and working offline.

### The dashboard page

- Newest first. On opening it loads the text of the newest 2,000 reports (no pictures); a "Show older" button
  fetches more.
- Header: "N new · M in all", a count for each kind, the average of the rated reports, and a ↻ button. The data
  also refreshes when the tab comes back into view.
- Filters: kind, status (All / New / Seen / Done), and search over message, contact, details and note.
- Each row: a dot if New, then kind, stars, date and time in the viewer's own time zone, app version, the first line
  of the message, and 📷 if it has a picture.
- Opening a report shows the whole message; the picture, loaded only then (a click shows it full size); the detail
  lines; the contact with **Write back** (a `mailto:` link, subject "Your SketchMapper feedback"); the marks; the
  note, saved when you leave the box, with "changed by … on …" under it.
- *Claude's call:* opening a New report marks it **Seen** by itself, the way e-mail does. It can be set back to New.
- *Claude's call:* a **Delete** button for junk, with a confirm, for anyone the folder is shared with as Editor
  (Viewers do not see it). It moves the row to a **Deleted** tab of the Sheet, so a mistake can be undone there. The
  picture stays in **Pictures**: Google Drive lets only a file's owner put it in the bin, and the pictures belong to
  the owner (the receiving address runs as them). When the owner deletes, the picture goes to the Drive bin too.
- *Claude's call:* a Viewer's opening a report does not change it (they cannot write), so it stays New for the rest.
- Every piece of report text is put on the page as plain text, never as HTML. The page loads nothing from outside
  (no outside scripts or fonts).
- *Claude's call:* the look is SketchMapper's clean style. Light or dark follows the browser's setting. It works at
  1280×720 and on a laptop, and on a phone it shows the list, then the report.
- When two admins change the same report, the last change wins, field by field. Changes are written under the script
  lock.

### Setup by the owner (about 15 minutes)

1. Go to script.google.com and make a **New project** called "PostTerra feedback".
2. Paste the code in, with as few files and steps as possible (the builder decides how).
3. Run **setup** once. Google asks for permission; because it is the owner's own unpublished script it shows
   "Google hasn't verified this app" (Advanced › Go to PostTerra feedback). Setup makes the folder, the Sheet and
   **Pictures**.
4. Make the first deployment: **Deploy › New deployment › Web app**, *Execute as: Me*, *Anyone*. Copy the address and
   give it to Claude: it becomes `RECEIVER_URL`.
5. Make the second deployment: *Execute as: User accessing the web app*, *Anyone with a Google account*. Bookmark it:
   this is the dashboard. The owner approves once more on first opening.
6. Optional: share the **PostTerra feedback** folder with teammates. They approve once on their first visit.
7. Send a test report from SketchMapper and see it appear on the dashboard.

Later code changes: **Deploy › Manage deployments ›** edit each › **New version**. The addresses stay the same.

### Which Google account, and moving later

The owner starts on their **personal Gmail** for now and wants to move to another account later. So moving must be
easy and must not lose reports or strand copies of the app already installed (they keep the old receiving address
until users update):

1. Set up the same script on the new account (the setup above, about 15 minutes). It gets new addresses.
2. On the old script, run **moveTo** with the new receiving address. From then on the old receiving address passes
   each report on to the new one and gives the app the new one's answer. If that fails, it answers `busy`, so the app
   keeps the report and tries again. Copies of the app already out there keep working without an update. The old
   dashboard shows "This dashboard has moved" with a link to the new one.
3. On the new script, run **bringOver** with the old Sheet's link, after sharing the old **PostTerra feedback** folder
   with the new account. It copies the old reports (skipping any id already there), their marks and notes, and their
   pictures.
4. Claude puts the new receiving address in the next version of the app.

The old account's script costs nothing. It should stay until nearly everyone has the new version. If it is deleted
earlier, reports from old copies wait on users' PCs (up to 60 days, as when offline) until they update. Users never
see the owner's e-mail address. Teammates see it once, on Google's approval screen.

### Testing

- **Server code:** plain JavaScript, run with Node (v24 is installed) against small stand-ins for Google's
  SpreadsheetApp, DriveApp, LockService, Session, ContentService, Utilities and PropertiesService. Tests cover the
  gate, the checks on a report, repeated ids, the daily cap, the row written, marks, notes, Delete and the access
  message.
- **Dashboard page:** shown with made-up reports through a stand-in for `google.script.run`, pictured with headless
  Edge or Chrome (nothing on the user's screen) in light and dark, at 1280×720 and phone width. Moving is tested
  too: passing a report on, a failed pass-on answering `busy`, and bringOver skipping ids already there. A message containing
  `<script>` or `<img onerror>` must show as text.
- **App:** pytest with a local stand-in receiver that answers like Google (302, then a GET returning JSON). Cases:
  sent; a sign-in page means kept; `ok: false` means kept; a repeat send; the picture present only when ticked.
- **Real Google:** Claude cannot sign in. The owner's step 7 is the first real check. After that, and with the
  owner's go-ahead, Claude can send one test report and check the answer is `ok`.

### Privacy and safety

- The app sends only what the user ticked; the picture only when ticked.
- Reports stay in the owner's Google Drive. The dashboard reads them with each visitor's own rights.
- The receiving address is public inside the app (as the form link was), so junk is possible. The checks, the daily
  cap and Delete handle it.
- Contact e-mails are seen only by the team.

### Limits and risks

- Google's banner on the dashboard ("This application was created by a Google Apps Script user").
- The page takes 1–3 s to load.
- Google does not document a size limit for a POST. Reports are kept under about 2 MB (picture ≤ 1.5 MB); the owner's
  test in step 7 is the real check.
- Quotas for a free account: 30 runs at the same time per user and 6 minutes per run. That is plenty for feedback.

## Left to the builder

- How the Google code is laid out and pasted (fewest steps for the owner).
- The exact JSON field names, column order and cap numbers, within the limits above.
- How the dashboard code is structured, and the refresh timing.
- No move-over from the Google Form is needed: `FORM_LINK` was never filled in.
