"""Help › Send feedback…: a user's report (a problem, an idea, praise or criticism) for the PostTerra team.

Reports go to the owner's Google Form, whose answers land in a Google Sheet (docs/feedback-setup.md). The app holds
no secret: the form's public "pre-filled link" is the only address, and *FORM_LINK* holds it once the form exists
(a setting, SETTING_KEY, overrides it). Until then, or offline, a report waits in an outbox on this PC and goes out
by itself later; Save to file… writes it as one readable page instead.

Nothing beyond the kind, the rating and the message leaves the PC unless the user ticks it (app version, graphics,
Windows version, the last error) or types a contact e-mail; home-folder paths are shown as ~. The screenshot never
goes to the form (Google Forms takes files only from signed-in people): it is only ever in a saved file.

This module has no Qt: *Sender* posts through a fetcher with post(url, body, content_type, done(data, status,
offline)), the app's ui.mappicker.NetworkFetcher."""
from __future__ import annotations

import base64
import datetime
import html
import json
import os
import re
import secrets
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__

FORM_LINK = ""  # the owner's pre-filled form link (docs/feedback-setup.md); empty: sending is not switched on yet
SETTING_KEY = "feedback/form_link"  # a setting that overrides FORM_LINK (tests, or a new form before an update)

KINDS = ("Problem", "Idea", "Praise", "Criticism")
MAX_MESSAGE = 4000
MAX_CONTACT = 120
MAX_ERROR = 3000  # characters of the last error's details (its end: where the trouble shows)
KEEP_DAYS = 60  # a report that could not go out in this long is dropped
KEEP_MAX = 20  # the outbox keeps the newest this many
PER_HOUR = 10  # sends from one PC in a rolling hour; more wait in the outbox

SENT = "Sent — thank you! The PostTerra team reads every report."
OFFLINE = "No internet just now: your report is kept on this PC and goes out by itself later."
NOT_SET_UP = ("Sending isn't switched on in this copy yet: your report is kept on this PC and goes out once it is. "
              "Save to file… lets you e-mail it now.")
LIMIT = "You've sent a lot in the last hour: this one is kept and goes out a little later."
REFUSED = "The feedback form did not take it (answer {status}). It is kept and tried again later."
NOT_KEPT = ("Your report could not be sent now, and it could not be kept on this PC either (the disk may be full). "
            "Save to file… keeps it.")

_FIELDS = ("kind", "rating", "message", "contact", "details")
_ID = re.compile(r"^[0-9a-f]{12}$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_FORM_PATH = re.compile(r"^/forms/(?:u/\d+/)?d/(e/)?([A-Za-z0-9_-]+)/viewform/?$")
_HOME = re.compile(r"""[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s"'<>|:*?]+""", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


@dataclass
class Report:
    """One report. *rating* 0 = none given; *details* the ticked extras as text (details_text); *screenshot_png*
    only ever goes into a saved file, never into the form or the outbox."""
    kind: str
    message: str
    rating: int = 0
    contact: str = ""
    details: str = ""
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    created: str = field(default_factory=_now_iso)
    screenshot_png: bytes = field(default=b"", repr=False)

    def to_json(self) -> dict:
        return {"kind": self.kind, "message": self.message, "rating": self.rating, "contact": self.contact,
                "details": self.details, "id": self.id, "created": self.created}

    @classmethod
    def from_json(cls, d) -> "Report":
        """A report read back from the outbox; ValueError when anything in it is not what the app writes."""
        if not isinstance(d, dict):
            raise ValueError("not a report")
        kind, message, rating = d.get("kind"), d.get("message"), d.get("rating", 0)
        contact, details, rid, created = d.get("contact", ""), d.get("details", ""), d.get("id"), d.get("created")
        if kind not in KINDS or not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE:
            raise ValueError("bad kind or message")
        if isinstance(rating, bool) or not isinstance(rating, int) or not 0 <= rating <= 5:
            raise ValueError("bad rating")
        if not isinstance(contact, str) or len(contact) > MAX_CONTACT or not isinstance(details, str):
            raise ValueError("bad contact or details")
        if not isinstance(rid, str) or not _ID.match(rid) or not isinstance(created, str) or len(created) > 40:
            raise ValueError("bad id or date")
        return cls(kind=kind, message=message, rating=rating, contact=contact, details=details, id=rid,
                   created=created)


@dataclass
class FormConfig:
    """Where reports are posted (the form's formResponse address) and each answer's entry.N name."""
    action: str
    fields: dict


# ------------------------------------------------------------------ the owner's form link
def parse_form_link(link: str) -> FormConfig:
    """Read the form's pre-filled link (Kind=Problem, Rating=1, Message=MESSAGE, Contact=CONTACT, Details=DETAILS):
    each entry.N is told by its answer. ValueError with a plain sentence when it isn't such a link."""
    link = html.unescape(str(link or "").strip())
    parts = urllib.parse.urlsplit(link)
    m = _FORM_PATH.match(parts.path)
    if parts.scheme != "https" or parts.netloc.lower() != "docs.google.com" or not m:
        raise ValueError("This isn't a Google Forms link: it should start with https://docs.google.com/forms/.")
    fields = {}
    for key, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
        if not re.fullmatch(r"entry\.\d+", key):
            continue
        v = value.strip()
        if v.capitalize() in KINDS:
            name = "kind"
        elif v in ("1", "2", "3", "4", "5"):
            name = "rating"
        elif v.upper() in ("MESSAGE", "CONTACT", "DETAILS"):
            name = v.lower()
        else:
            continue
        fields.setdefault(name, key)
    if "message" not in fields:
        raise ValueError("This link has no MESSAGE answer: make the pre-filled link again with the word MESSAGE "
                         "in the message box.")
    action = f"https://docs.google.com/forms/d/{m.group(1) or ''}{m.group(2)}/formResponse"
    return FormConfig(action=action, fields=fields)


def form_body(report: Report, cfg: FormConfig) -> bytes:
    """The form's answers, urlencoded: only those filled in (never the screenshot)."""
    values = {"kind": report.kind, "rating": str(report.rating) if report.rating else "",
              "message": report.message, "contact": report.contact.strip(), "details": report.details}
    pairs = [(cfg.fields[k], values[k]) for k in _FIELDS if k in cfg.fields and values[k]]
    return urllib.parse.urlencode(pairs).encode("ascii")


# ------------------------------------------------------------------ what goes in a report
def contact_ok(text: str) -> bool:
    """An empty contact is fine; one given must look like an e-mail address and be at most MAX_CONTACT long."""
    t = str(text or "").strip()
    return not t or (len(t) <= MAX_CONTACT and bool(_EMAIL.match(t)))


def scrub(text: str) -> str:
    """Home-folder paths (C:\\Users\\<name>, this PC's home) shown as ~, so no user name leaves the PC."""
    text = str(text or "")
    home = str(Path.home())
    for h in {home, home.replace("\\", "/")}:
        if len(h) > 3:  # only the whole name: home C:\Users\Al must not cut C:\Users\Alice to ~ice
            text = re.sub(re.escape(h) + r"""(?=[\\/"'\s<>|:*?]|$)""", "~", text, flags=re.IGNORECASE)
    return _HOME.sub("~", text)


def details_text(version: str = "", graphics: str = "", windows: str = "", error: dict | None = None) -> str:
    """The ticked extras, one per line (empty: none ticked)."""
    lines = []
    if version:
        lines.append(f"App version: {version}")
    if graphics:
        lines.append(f"Graphics: {graphics}")
    if windows:
        lines.append(f"Windows: {windows}")
    if error:
        lines.append(f"Last error ({error.get('when', '')}): {error.get('message', '')}")
        if error.get("details"):
            lines.append(str(error["details"]))
    return "\n".join(lines)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{secrets.token_hex(3)}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _error_texts(message: str, details: str) -> tuple:
    """Scrubbed, the message at most 300 characters and the details their last MAX_ERROR."""
    details = scrub(details).strip()
    if len(details) > MAX_ERROR:
        details = "…" + details[-(MAX_ERROR - 1):]
    return scrub(message).strip()[:300], details


def remember_error(folder, message: str, details: str = "") -> None:
    """Keep the last error the app showed (scrubbed, its details trimmed to their last MAX_ERROR characters)."""
    message, details = _error_texts(message, details)
    doc = {"when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "message": message, "details": details}
    _write_atomic(Path(folder) / "last_error.json", json.dumps(doc, ensure_ascii=False).encode("utf-8"))


def last_error(folder) -> dict | None:
    """The last error kept by remember_error ({when, message, details}), or None."""
    try:
        doc = json.loads((Path(folder) / "last_error.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not all(isinstance(doc.get(k), str) for k in ("when", "message", "details")):
        return None
    message, details = _error_texts(doc["message"], doc["details"])  # again: the file may not be the app's
    return {"when": doc["when"][:20], "message": message, "details": details}


def app_version() -> str:
    return __version__


def windows_version() -> str:
    """"Windows 11 (build 26300)"; "" off Windows."""
    if sys.platform != "win32":
        return ""
    try:
        v = sys.getwindowsversion()
        name = "11" if v.major == 10 and v.build >= 22000 else str(v.major)
        return f"Windows {name} (build {v.build})"
    except Exception:
        return "Windows"


# ------------------------------------------------------------------ a saved report
_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>SketchMapper feedback: {kind}</title>
<style>
body {{ font: 15px/1.5 "Segoe UI", Arial, sans-serif; color: #1d2330; background: #f6f7f9; margin: 0; }}
main {{ max-width: 860px; margin: 32px auto; background: #fff; border-radius: 12px; padding: 28px 32px;
        box-shadow: 0 2px 12px rgba(0,0,0,.08); }}
h1 {{ font-size: 22px; margin: 0 0 4px; }} .when {{ color: #667; margin: 0 0 20px; }}
th {{ text-align: left; vertical-align: top; padding: 6px 16px 6px 0; color: #556; font-weight: 600; }}
td {{ padding: 6px 0; }} .text {{ white-space: pre-wrap; }} pre {{ white-space: pre-wrap; font-size: 13px;
        background: #f1f3f6; padding: 10px 12px; border-radius: 8px; margin: 0; }}
img {{ max-width: 100%; border: 1px solid #dde; border-radius: 8px; margin-top: 16px; }}
</style></head><body><main>
<h1>SketchMapper feedback: {kind}</h1>
<p class="when">Written {created} · report {rid}</p>
<table>
<tr><th>Kind</th><td>{kind}</td></tr>
<tr><th>Rating</th><td>{rating}</td></tr>
<tr><th>Message</th><td class="text">{message}</td></tr>
<tr><th>Contact</th><td>{contact}</td></tr>
<tr><th>Details</th><td>{details}</td></tr>
</table>
{shot}
</main></body></html>
"""


def report_html(report: Report) -> str:
    """One page to e-mail by hand: every text escaped, nothing it can load or run (only its own picture)."""
    e = html.escape
    rating = f"{'★' * report.rating}{'☆' * (5 - report.rating)} ({report.rating} of 5)" if report.rating else "none given"
    shot = ""
    if report.screenshot_png:
        data = base64.b64encode(report.screenshot_png).decode("ascii")
        shot = f'<img alt="Screenshot of the SketchMapper window" src="data:image/png;base64,{data}">'
    return _PAGE.format(kind=e(report.kind), created=e(report.created.replace("T", " ")), rid=e(report.id),
                        rating=e(rating), message=e(report.message), contact=e(report.contact.strip()) or "none given",
                        details=f"<pre>{e(report.details)}</pre>" if report.details else "none added", shot=shot)


def default_file_name(report: Report) -> str:
    stamp = re.sub(r"[^0-9T]", "", report.created)  # 20261209T140233
    day, _, clock = stamp.partition("T")
    if len(day) == 8 and len(clock) >= 4:
        return f"SketchMapper feedback {day[:4]}-{day[4:6]}-{day[6:]} {clock[:4]}.html"
    return "SketchMapper feedback.html"


# ------------------------------------------------------------------ the outbox
class Outbox:
    """Reports waiting to go out, one JSON file each in *folder*/outbox, oldest first."""

    def __init__(self, folder, now=time.time):
        self.folder = Path(folder) / "outbox"
        self.now = now

    def add(self, report: Report) -> None:
        if not _ID.match(report.id):
            raise ValueError("bad report id")
        doc = {"queued_at": self.now(), "report": report.to_json()}
        _write_atomic(self.folder / f"{report.id}.json", json.dumps(doc, ensure_ascii=False).encode("utf-8"))
        self.prune()

    def _rows(self) -> list:
        rows = []
        if not self.folder.is_dir():
            return rows
        for p in self.folder.glob("*.json"):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                rows.append((float(doc["queued_at"]), Report.from_json(doc["report"]), p))
            except (OSError, ValueError, KeyError, TypeError):
                try:
                    p.unlink()  # half-written or not the app's: it can never be sent
                except OSError:
                    pass
        rows.sort(key=lambda r: (r[0], r[1].created))
        return rows

    def items(self) -> list[Report]:
        return [r for _t, r, _p in self._rows()]

    def drop(self, report_id: str) -> None:
        if _ID.match(str(report_id)):
            try:
                (self.folder / f"{report_id}.json").unlink()
            except OSError:
                pass

    def prune(self) -> None:
        rows = self._rows()
        too_old = self.now() - KEEP_DAYS * 86400
        for i, (t, _r, p) in enumerate(rows):
            if t < too_old or i < len(rows) - KEEP_MAX:
                try:
                    p.unlink()
                except OSError:
                    pass


# ------------------------------------------------------------------ sending
class Sender:
    """Posts reports to the form (*config* None: not set up). Every report is first written to the outbox, so one
    that cannot go out now waits there; flush() sends what waits, oldest first."""

    def __init__(self, fetcher, folder, config: FormConfig | None, now=time.time):
        self.fetcher = fetcher
        self.folder = Path(folder)
        self.config = config
        self.now = now
        self.outbox = Outbox(self.folder, now=now)
        self._in_flight = set()
        self._flushing = False  # one flush at a time: a flush asked for meanwhile joins the running one
        self._waiters, self._tried, self._run_sent = [], set(), 0

    def ready(self) -> bool:
        return self.config is not None

    # the send limit
    def _sent_path(self) -> Path:
        return self.folder / "sent.json"

    def _recent(self) -> list:
        try:
            times = json.loads(self._sent_path().read_text(encoding="utf-8"))
            times = [float(t) for t in times]
        except (OSError, ValueError, TypeError):
            times = []
        hour_ago = self.now() - 3600
        return [t for t in times if hour_ago < t <= self.now() + 60]

    def _limited(self) -> bool:
        return len(self._recent()) + len(self._in_flight) >= PER_HOUR

    def _count_sent(self) -> None:
        try:
            _write_atomic(self._sent_path(), json.dumps(self._recent() + [self.now()]).encode("utf-8"))
        except OSError:
            pass  # the limit just counts one less: never a reason to lose the answer

    # posting
    def _post(self, report: Report, answered) -> None:
        """answered(state, sentence, status) with state "sent" or "queued". Redirects are not followed: a form
        that sends the post on to a sign-in page answers 302, and the report is kept, not counted as sent."""
        self._in_flight.add(report.id)

        def done(data, status, offline):
            self._in_flight.discard(report.id)
            if status == 200:
                self.outbox.drop(report.id)
                self._count_sent()
                answered("sent", SENT, status)
            elif offline or not status:
                answered("queued", OFFLINE, status)
            else:
                answered("queued", REFUSED.format(status=status), status)

        self.fetcher.post(self.config.action, form_body(report, self.config), "application/x-www-form-urlencoded",
                          done, follow_redirects=False)

    def send(self, report: Report, done) -> None:
        """Send *report* now if it can go: done(state, sentence), state "sent", "queued" (offline or refused: it
        waits), "limit" (10 this hour: it waits) or "not_set_up" (no form yet: it waits); "not_kept" when it could
        not go and the outbox could not be written either (Save to file… is left)."""
        try:
            self.outbox.add(report)
            kept = True
        except OSError:
            kept = False
        if not self.ready():
            done("not_set_up", NOT_SET_UP) if kept else done("not_kept", NOT_KEPT)
            return
        if self._limited():
            done("limit", LIMIT) if kept else done("not_kept", NOT_KEPT)
            return

        def answered(state, sentence, _status):
            if state != "sent" and not kept:
                state, sentence = "not_kept", NOT_KEPT
            done(state, sentence)
            if state == "sent":
                self.flush()  # older reports that waited go too, now the form answers

        self._post(report, answered)

    def flush(self, done=None) -> None:
        """Send what waits, oldest first, one after another. done(sent_count). A report the form refuses (a 4xx
        about that report) is kept and the next one tried; no internet, a redirect or a server trouble stops it (the
        rest would fail the same way). A flush asked for while one runs joins it: each report is posted once."""
        if done is not None:
            self._waiters.append(done)
        if self._flushing:
            return
        self._flushing, self._tried, self._run_sent = True, set(), 0
        self._step()

    def _step(self) -> None:
        nxt = None
        if self.ready() and not self._limited():
            # read afresh each time: a report sent meanwhile is gone, one added meanwhile goes too
            nxt = next((r for r in self.outbox.items() if r.id not in self._in_flight and r.id not in self._tried),
                       None)
        if nxt is None:
            self._end_flush()
            return
        self._tried.add(nxt.id)
        self._post(nxt, self._stepped)

    def _stepped(self, state: str, _sentence: str, status: int) -> None:
        if state == "sent":
            self._run_sent += 1
        elif not (400 <= status < 500 and status not in (408, 429)):
            self._end_flush()
            return
        self._step()

    def _end_flush(self) -> None:
        waiters, self._waiters, self._flushing = self._waiters, [], False
        for w in waiters:
            w(self._run_sent)
