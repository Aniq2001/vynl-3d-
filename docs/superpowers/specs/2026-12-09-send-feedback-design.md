# Help › Send feedback… (design, 12-09)

## Why
The owner (admin) wants users to report problems, ideas, praise and criticism from inside the app, and to read all
of it in one place. User's words: "an feedback options under help for user to make an report to us (admin) to see
what critics from user".

## Approaches
| Route | Trade-off | |
|---|---|---|
| Community relay → private GitHub issues | screenshots, rate limits, private; needs repo + token + Cloudflare (~15 min) | not picked |
| **Google Form → Google Sheet** | ~10 min setup with only a Google account, no secret in the app; **text only** (no screenshot), no server-side spam limit | **picked by the user** |
| E-mail (mailto) | no setup; no attachments, often no mail program, address visible in the app | not picked |
| Save to a file only | no setup; few users send it | kept as the fallback |

## Goals
- Help › **Send feedback…** opens a window: kind (Problem / Idea / Praise / Criticism), optional 1–5 rating, the
  message, optional contact e-mail.
- Optional extras, **all unticked**: screenshot of the window, app version, graphics mode, Windows version, last
  error. A "What will be sent" box shows the exact text (and the screenshot) before sending.
- Nothing personal and no project file leaves the PC unless ticked/typed. Home-folder paths in the error are shown as `~`.
- **Send** posts to the owner's Google Form. Offline, or before the form is set up: the report waits on this PC and
  goes out later by itself. **Save to file…** writes one readable page (HTML, screenshot inside) to e-mail by hand.
- It says clearly when a report was sent ("Sent — thank you!") or is waiting.
- Admin reads everything in the form's linked Google Sheet (one row per report), the Responses summary (kinds
  chart, average rating) and Google's e-mail alert for each new response.

## Non-goals / anti-goals
- No tokens, keys or passwords in the app; no account for the user.
- No screenshots through the form (Google Forms needs sign-in for files) — only in a saved file.
- No in-app admin inbox, no replies to users.
- No window that pops up by itself; nothing sent without the user pressing Send.

## How (my calls)
- `postterra_sketchmapper/feedback.py` (no Qt): the report, the form body, the outbox (app data `feedback/outbox`,
  kept 60 days, at most 20), a 10-an-hour send limit, the HTML file, the last-error file, and the reader for the
  form's **pre-filled link** (the owner fills Kind=Problem, Rating=1, MESSAGE, CONTACT, DETAILS; the app finds each
  `entry.N` from that).
- Form link: `FORM_LINK` in `feedback.py` (ships to users), a setting `feedback/form_link` overrides it for tests.
- `postterra_sketchmapper/ui/feedback_dialog.py`: the window, themed like the others, scrolls on small screens.
- `gui.py`: the Help item (under Welcome tour), `error()` keeps the last error, the outbox is tried a little after
  start (quietly).
- Sending uses the app's own `NetworkFetcher.post` (urlencoded body; HTTP 200 = recorded).
- `docs/feedback-setup.md`: making the form (5 questions, exact spellings), the pre-filled link, linking the Sheet,
  e-mail alerts.

## Checks
Unit tests (link reader, form body, outbox, limit, HTML escaping, nothing extra unless ticked, path scrub), a
local fake form server end to end, the dialog offscreen, and the real window on a hidden desktop in light, dark,
high-contrast and a festive theme, and at 1280×720 and 1024×600.
