"""Help › Send feedback…: a user's report (a problem, an idea, praise or criticism) for the PostTerra team.

Reports go to the PostTerra team's private feedback page: a Google Apps Script in the owner's Google account
(server/feedback_dashboard, docs/feedback-setup.md) whose receiving address takes each report as JSON and whose
dashboard only the team can open. The app holds no secret: the receiving address can only add reports, and
*RECEIVER_URL* holds it once the owner has set it up (a setting, SETTING_KEY, overrides it). Until then, or offline,
a report waits in an outbox on this PC and goes out by itself later; Save to file… writes it as one readable page.

Nothing beyond the kind, the rating and the message leaves the PC unless the user ticks it (a picture of the window,
app version, graphics, Windows version, the last error), adds it (up to 5 pictures, pasted or dropped, and one video
of at most 25 MB, recorded in PostTerra or attached) or types a contact e-mail; home-folder paths are shown as ~.
A report that fits the first version (at most one picture, no video) goes as before (v1); otherwise as v2, and its
video follows in 4 MiB pieces once the report is taken.

This module has no Qt: *Sender* posts through a fetcher with post(url, body, content_type, done(data, status,
offline), follow_redirects), the app's ui.mappicker.NetworkFetcher."""
from __future__ import annotations

import base64
import binascii
import datetime
import html
import json
import os
import re
import math
import secrets
import shutil
import sys
import time
from dataclasses import InitVar, dataclass, field
from pathlib import Path

from . import __version__

# the team's receiving address (docs/feedback-setup.md: Execute as Me, Anyone); empty would mean sending is off.
# The owner's own account again since 2026-12-11. The 2026-12-11 13:25 build sends to a second account's address
# (…AKfycbwxG7l2…), whose script passes every report on here (moveTo): never delete either script.
RECEIVER_URL = ("https://script.google.com/macros/s/"
                "AKfycbxixRYnWJLP_X-fTIS5Vkd7iXkbns5dQ0FTZRbsP-01bgn46n5Tg61uFDfYz95G1CA-/exec")
SETTING_KEY = "feedback/receiver_url"  # a setting that overrides RECEIVER_URL (tests, or a new address early)

KINDS = ("Problem", "Idea", "Praise", "Criticism")
MAX_MESSAGE = 4000
MAX_CONTACT = 120
MAX_DETAILS = 8000  # characters of details sent (the receiving script takes no more)
MAX_PICTURE = 1_500_000  # bytes of JPEG (the receiving script takes no more)
MAX_ERROR = 3000  # characters of the last error's details (its end: where the trouble shows)
KEEP_DAYS = 60  # a report that could not go out in this long is dropped
KEEP_MAX = 20  # the outbox keeps the newest this many
PER_HOUR = 10  # sends from one PC in a rolling hour; more wait in the outbox
MAX_PICTURES = 5  # pictures in one report, the window's picture included
MAX_VIDEO = 25_000_000  # bytes of one video (MB = 1,000,000 bytes)
PIECE = 4_194_304  # a video goes in pieces of this many bytes (4 MiB; the last is smaller)
KEEP_VIDEO_DAYS = 7  # a video that could not go out in this long is dropped (its report still goes)
KEEP_VIDEOS = 3  # the outbox keeps the newest this many videos
MAX_VIDEO_NAME = 200
VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm", ".mkv": "video/x-matroska",
               ".avi": "video/x-msvideo", ".wmv": "video/x-ms-wmv"}

SENT = "Sent — thank you! The PostTerra team reads every report."
SENT_VIDEO = ("Sent — thank you! The video follows in the background: keep PostTerra open for a minute or two "
              "(otherwise it carries on the next time PostTerra starts).")
SENT_NO_VIDEO = "Sent — thank you! The video could not be read on this PC, so it did not go with it."
OFFLINE = "No internet just now: your report is kept on this PC and goes out by itself later."
NOT_SET_UP = ("Sending isn't switched on in this copy yet: your report is kept on this PC and goes out once it is. "
              "Save to file… keeps a copy now.")
LIMIT = "You've sent a lot in the last hour: this one is kept and goes out a little later."
BUSY = "The PostTerra feedback page is busy just now: your report is kept and goes out by itself later."
REFUSED_BY = "The PostTerra feedback page did not take it ({why}). It is kept and tried again later."
ODD = ("The PostTerra feedback page did not answer as expected (answer {status}). Your report is kept and tried again "
       "later.")
TOO_BIG = "That video is larger than 25 MB. Use Record the problem (it keeps videos small), or trim it first."
NOT_A_VIDEO = "PostTerra takes MP4, MOV, WebM, MKV, AVI or WMV videos."
NEEDS_UPDATE = ("The PostTerra feedback page needs an update to take pictures or videos: your report is kept and goes "
                "out once it has it.")
VIDEO_NOT_SENT = "A video was attached but could not be sent"
NOT_KEPT = ("Your report could not be sent now, and it could not be kept on this PC either (the disk may be full). "
            "Save to file… keeps it.")

_ID = re.compile(r"^[0-9a-f]{12}$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RECEIVER = re.compile(r"^https://script\.google\.com/macros/s/[A-Za-z0-9_-]+/exec$")
_HOME = re.compile(r"""[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s"'<>|:*?]+""", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _picture(text) -> bytes:
    """A picture read back from JSON: base64 of JPEG bytes, at most MAX_PICTURE; ValueError otherwise."""
    if not isinstance(text, str):
        raise ValueError("bad picture")
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("bad picture") from None
    if not data.startswith(b"\xff\xd8\xff") or len(data) > MAX_PICTURE:
        raise ValueError("bad picture")
    return data


@dataclass
class Video:
    """A video that goes with a report: *path* the file sent (the outbox's own copy once the report is kept)."""
    name: str
    bytes: int
    type: str
    path: str
    id: str = field(default_factory=lambda: secrets.token_hex(6))

    @property
    def parts(self) -> int:
        return max(1, math.ceil(self.bytes / PIECE))

    def piece(self, index: int) -> bytes:
        """Piece *index* (0-based) of the file: PIECE bytes, the last fewer."""
        with open(self.path, "rb") as f:
            f.seek(index * PIECE)
            return f.read(PIECE)

    def meta(self) -> dict:
        """What the receiving script is told about it."""
        return {"id": self.id, "name": self.name, "bytes": self.bytes, "parts": self.parts, "type": self.type}

    def to_json(self) -> dict:
        return {**self.meta(), "path": self.path}

    @classmethod
    def of_file(cls, path) -> "Video":
        """The video in file *path*; ValueError (a sentence for the user) when it is not one PostTerra takes."""
        p = Path(path)
        kind = VIDEO_TYPES.get(p.suffix.lower())
        if kind is None:
            raise ValueError(NOT_A_VIDEO)
        size = p.stat().st_size
        if size > MAX_VIDEO:
            raise ValueError(TOO_BIG)
        if size <= 0:
            raise ValueError("That video file is empty.")
        name = p.name if len(p.name) <= MAX_VIDEO_NAME else p.stem[:MAX_VIDEO_NAME - len(p.suffix)] + p.suffix
        return cls(name=name, bytes=size, type=kind, path=str(p))

    @classmethod
    def from_json(cls, d) -> "Video":
        if not isinstance(d, dict):
            raise ValueError("not a video")
        vid, name, size, kind, path = d.get("id"), d.get("name"), d.get("bytes"), d.get("type"), d.get("path")
        if not isinstance(vid, str) or not _ID.match(vid) or not isinstance(name, str) or \
                not 0 < len(name) <= MAX_VIDEO_NAME:
            raise ValueError("bad video id or name")
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_VIDEO:
            raise ValueError("bad video size")
        if kind not in VIDEO_TYPES.values() or not isinstance(path, str) or not path:
            raise ValueError("bad video type or file")
        return cls(name=name, bytes=size, type=kind, path=path, id=vid)


@dataclass
class Report:
    """One report. *rating* 0 = none given; *details* the ticked extras as text (details_text); *pictures* JPEGs
    (the window's picture first when ticked: *picture_jpeg* given when it is made goes first), at most MAX_PICTURES;
    *video* one Video or None. All of it is sent with the report and kept with it in the outbox."""
    kind: str
    message: str
    rating: int = 0
    contact: str = ""
    details: str = ""
    id: str = field(default_factory=lambda: secrets.token_hex(6))
    created: str = field(default_factory=_now_iso)
    pictures: list = field(default_factory=list, repr=False)
    video: Video | None = None
    picture_jpeg: InitVar[bytes] = b""

    def __post_init__(self, picture_jpeg: bytes) -> None:
        pictures = [bytes(picture_jpeg)] if picture_jpeg else []
        self.pictures = pictures + [bytes(p) for p in self.pictures if p]
        if len(self.pictures) > MAX_PICTURES:
            raise ValueError(f"at most {MAX_PICTURES} pictures")

    def needs_v2(self) -> bool:
        """More than the first version takes: several pictures, or a video."""
        return len(self.pictures) > 1 or self.video is not None

    def without_video(self) -> "Report":
        """The same report, its video gone and a note saying so in its details."""
        details = f"{self.details}\n{VIDEO_NOT_SENT}" if self.details else VIDEO_NOT_SENT
        return Report(kind=self.kind, message=self.message, rating=self.rating, contact=self.contact, details=details,
                      id=self.id, created=self.created, pictures=list(self.pictures))

    def to_json(self) -> dict:
        d = {"kind": self.kind, "message": self.message, "rating": self.rating, "contact": self.contact,
             "details": self.details, "id": self.id, "created": self.created}
        if len(self.pictures) == 1:  # as the first version kept it: an older PostTerra still reads it
            d["picture"] = base64.b64encode(self.pictures[0]).decode("ascii")
        elif self.pictures:
            d["pictures"] = [base64.b64encode(p).decode("ascii") for p in self.pictures]
        if self.video is not None:
            d["video"] = self.video.to_json()
        return d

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
        if "pictures" in d:  # this version
            if not isinstance(d["pictures"], list) or len(d["pictures"]) > MAX_PICTURES:
                raise ValueError("bad pictures")
            pictures = [_picture(p) for p in d["pictures"]]
        else:  # kept by an earlier version: one picture at most (the form version: none)
            pictures = [_picture(d["picture"])] if "picture" in d else []
        video = Video.from_json(d["video"]) if d.get("video") is not None else None
        return cls(kind=kind, message=message, rating=rating, contact=contact, details=details, id=rid,
                   created=created, pictures=pictures, video=video)


# the window's picture (or the first one added), for code written when a report had at most one
Report.picture_jpeg = property(lambda self: self.pictures[0] if self.pictures else b"")


# ------------------------------------------------------------------ the receiving address and what goes to it
def receiver_ok(url: str) -> bool:
    """Is *url* an Apps Script receiving address (https://script.google.com/macros/s/<id>/exec)?"""
    return bool(_RECEIVER.match(str(url or "").strip()))


def report_body(report: Report) -> bytes:
    """The report as the receiving script reads it (UTF-8 JSON). v1 (as before) when it has at most one picture and
    no video; else v2: every picture in *pictures* (no *picture*) and what its video is (the file follows in pieces)."""
    v2 = report.needs_v2()
    d = {"v": 2 if v2 else 1, "id": report.id, "created": report.created, "kind": report.kind,
         "rating": report.rating, "message": report.message, "contact": report.contact.strip(),
         "details": report.details[:MAX_DETAILS]}
    if v2:
        d["pictures"] = [base64.b64encode(p).decode("ascii") for p in report.pictures]
        if report.video is not None:
            d["video"] = report.video.meta()
    elif report.pictures:
        d["picture"] = base64.b64encode(report.pictures[0]).decode("ascii")
    return json.dumps(d, ensure_ascii=False).encode("utf-8")


def piece_body(report_id: str, video: Video, index: int, data: bytes) -> bytes:
    """Piece *index* of *report_id*'s video, as the receiving script reads it."""
    return json.dumps({"v": 2, "part_of": report_id, "video": video.id, "index": index, "parts": video.parts,
                       "data": base64.b64encode(data).decode("ascii")}).encode("utf-8")


def dropped_body(report_id: str, video_id: str) -> bytes:
    """Tells the receiving script that the rest of *report_id*'s video will never come."""
    return json.dumps({"v": 2, "part_of": report_id, "video": video_id, "dropped": True}).encode("utf-8")


def read_answer(data) -> dict:
    """The receiving script's JSON answer, or {} for anything else (a sign-in page, Google's error page…)."""
    try:
        answer = json.loads(bytes(data or b"").decode("utf-8"))
    except (ValueError, UnicodeDecodeError, TypeError):
        return {}
    return answer if isinstance(answer, dict) else {}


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
    """"0.1.0"; with a BUILD.txt beside the package (a packaged app): "0.1.0 (build 2026-12-10 15:05, a1b2c3d)"."""
    try:
        text = (Path(__file__).resolve().parent / "BUILD.txt").read_text(encoding="utf-8")
    except OSError:
        return __version__
    info = dict(ln.split("=", 1) for ln in text.splitlines() if "=" in ln)
    build = info.get("build", "").strip()
    m = re.fullmatch(r"(\d{4}-\d\d-\d\d)T(\d\d)(\d\d)Z-(\w+)", build)
    if m:
        return f"{__version__} (build {m[1]} {m[2]}:{m[3]}, {m[4]})"
    return f"{__version__} (build {build})" if build else __version__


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
<tr><th>Video</th><td>{video}</td></tr>
</table>
{shot}
</main></body></html>
"""


def report_html(report: Report, video_file: str = "") -> str:
    """One page to e-mail by hand: every text escaped, nothing it can load or run (only its own pictures).
    *video_file*: the name the video was saved under next to the page (Save to file… copies it there)."""
    e = html.escape
    rating = f"{'★' * report.rating}{'☆' * (5 - report.rating)} ({report.rating} of 5)" if report.rating else "none given"
    shots = []
    for i, p in enumerate(report.pictures):
        data = base64.b64encode(p).decode("ascii")
        shots.append(f'<img alt="Picture {i + 1} with the report" src="data:image/jpeg;base64,{data}">')
    video = "none added"
    if report.video is not None:
        video = f"{e(report.video.name)}, {report.video.bytes / 1_000_000:.1f} MB"
        if video_file:
            video += f" — saved next to this page as {e(video_file)}"
    return _PAGE.format(kind=e(report.kind), created=e(report.created.replace("T", " ")), rid=e(report.id),
                        rating=e(rating), message=e(report.message), contact=e(report.contact.strip()) or "none given",
                        details=f"<pre>{e(report.details)}</pre>" if report.details else "none added",
                        video=video, shot="\n".join(shots))


def default_file_name(report: Report) -> str:
    stamp = re.sub(r"[^0-9T]", "", report.created)  # 20261209T140233
    day, _, clock = stamp.partition("T")
    if len(day) == 8 and len(clock) >= 4:
        return f"SketchMapper feedback {day[:4]}-{day[4:6]}-{day[6:]} {clock[:4]}.html"
    return "SketchMapper feedback.html"


# ------------------------------------------------------------------ the outbox
class Outbox:
    """Reports waiting to go out, one JSON file each in *folder*/outbox, oldest first. A report's video is copied to
    *folder*/outbox/videos/<report id><ext>, with <report id>.json beside it: when it was kept, what it is, and how
    far it got ({"report_sent", "taken"}, and "dropped" once given up after its report went). A video stays after its
    report is sent, until its last piece is taken."""

    def __init__(self, folder, now=time.time):
        self.folder = Path(folder) / "outbox"
        self.videos = self.folder / "videos"
        self.now = now

    # reports
    def add(self, report: Report) -> Report:
        """Keep *report* until it is sent; the report as kept (its video is the outbox's own copy) comes back."""
        if not _ID.match(report.id):
            raise ValueError("bad report id")
        if report.video is not None:
            report = Report(kind=report.kind, message=report.message, rating=report.rating, contact=report.contact,
                            details=report.details, id=report.id, created=report.created,
                            pictures=list(report.pictures), video=self._keep_video(report.id, report.video))
        doc = {"queued_at": self.now(), "report": report.to_json()}
        _write_atomic(self.folder / f"{report.id}.json", json.dumps(doc, ensure_ascii=False).encode("utf-8"))
        self.prune()
        return report

    def _keep_video(self, report_id: str, video: Video) -> Video:
        """The outbox's own copy of *video* (made once), and its progress file."""
        ext = Path(video.name).suffix.lower()
        if ext not in VIDEO_TYPES:
            ext = next((k for k, v in VIDEO_TYPES.items() if v == video.type), ".mp4")
        copy = self.videos / f"{report_id}{ext}"
        if not self._inside(video.path) or Path(video.path) != copy:
            self.videos.mkdir(parents=True, exist_ok=True)
            tmp = copy.with_name(copy.name + f".{secrets.token_hex(3)}.tmp")
            try:
                shutil.copyfile(video.path, tmp)
                os.replace(tmp, copy)
            finally:
                tmp.unlink(missing_ok=True)
        kept = Video(name=video.name, bytes=copy.stat().st_size, type=video.type, path=str(copy), id=video.id)
        if self._video_doc(report_id) is None:
            self._write_video_doc(report_id, {"queued_at": self.now(), "video": kept.to_json(),
                                              "state": {"report_sent": False, "taken": 0}})
        return kept

    def _inside(self, path) -> bool:
        try:
            return Path(path).resolve().parent == self.videos.resolve()
        except (OSError, ValueError):
            return False

    def _rows(self) -> list:
        rows = []
        if not self.folder.is_dir():
            return rows
        for p in self.folder.glob("*.json"):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                report = Report.from_json(doc["report"])
                if report.video is not None and not (self._inside(report.video.path) and
                                                     Path(report.video.path).is_file()):
                    report = report.without_video()  # never a file from anywhere else; a lost copy: it goes without
                rows.append((float(doc["queued_at"]), report, p))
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
        """The report is gone (sent, or given up); its video too unless the report went and the video still goes."""
        if _ID.match(str(report_id)):
            try:
                (self.folder / f"{report_id}.json").unlink()
            except OSError:
                pass
            state = self.video_state(report_id)
            if state is not None and not state.get("report_sent"):
                self._remove_video(report_id)

    # videos
    def _video_doc(self, report_id: str) -> dict | None:
        try:
            doc = json.loads((self.videos / f"{report_id}.json").read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) and isinstance(doc.get("state"), dict) else None
        except (OSError, ValueError):
            return None

    def _write_video_doc(self, report_id: str, doc: dict) -> None:
        _write_atomic(self.videos / f"{report_id}.json", json.dumps(doc, ensure_ascii=False).encode("utf-8"))

    def _video_files(self, report_id: str) -> list:
        return [f for f in self.videos.glob(f"{report_id}.*") if f.suffix.lower() in VIDEO_TYPES]

    def _remove_video(self, report_id: str, keep_state: bool = False) -> None:
        for f in self._video_files(report_id):
            f.unlink(missing_ok=True)
        if not keep_state:
            (self.videos / f"{report_id}.json").unlink(missing_ok=True)

    def video_state(self, report_id: str) -> dict | None:
        """How far *report_id*'s video got: {"report_sent": bool, "taken": pieces taken} (and "dropped": True once
        given up after its report went), or None when it has none waiting."""
        doc = self._video_doc(report_id) if _ID.match(str(report_id)) else None
        return dict(doc["state"]) if doc else None

    def set_video_state(self, report_id: str, state: dict) -> None:
        doc = self._video_doc(report_id)
        if doc is not None:
            doc["state"] = dict(state)
            self._write_video_doc(report_id, doc)

    def video_done(self, report_id: str) -> None:
        """Every piece was taken, or the script wants no more: the video and its progress go."""
        if _ID.match(str(report_id)):
            self._remove_video(report_id)

    def waiting_videos(self) -> list:
        """(report id, Video or None when dropped, state) for each video whose report went, oldest first."""
        out = []
        if not self.videos.is_dir():
            return out
        for p in self.videos.glob("*.json"):
            rid = p.stem
            doc = self._video_doc(rid) if _ID.match(rid) else None
            if doc is None or not doc["state"].get("report_sent"):
                continue
            video = None
            if not doc["state"].get("dropped"):
                try:
                    video = Video.from_json(doc["video"])
                except (ValueError, KeyError):
                    video = None
                if video is None or not (self._inside(video.path) and Path(video.path).is_file()):
                    doc["state"]["dropped"] = True  # its file is gone: the script is told
                    video = None
            out.append((float(doc.get("queued_at", 0)), rid, video, dict(doc["state"]), doc.get("video", {})))
        out.sort(key=lambda r: r[0])
        return [(rid, video, state | ({"video_id": meta.get("id")} if video is None else {}))
                for _t, rid, video, state, meta in out]

    def prune(self) -> list[str]:
        """Drop reports past KEEP_DAYS and all but the newest KEEP_MAX, and videos past KEEP_VIDEO_DAYS and all but the
        newest KEEP_VIDEOS. A report whose video is dropped before it went is kept without it (with a note); after
        it went, its progress is marked "dropped" so the receiving script is told. The report ids whose videos were
        dropped."""
        rows = self._rows()
        too_old = self.now() - KEEP_DAYS * 86400
        for i, (t, r, p) in enumerate(rows):
            if t < too_old or i < len(rows) - KEEP_MAX:
                try:
                    p.unlink()
                except OSError:
                    pass
                state = self.video_state(r.id)
                if state is not None and not state.get("report_sent"):
                    self._remove_video(r.id)
        dropped = []
        if not self.videos.is_dir():
            return dropped
        live = []
        for p in self.videos.glob("*.json"):
            doc = self._video_doc(p.stem) if _ID.match(p.stem) else None
            if doc is None:
                p.unlink(missing_ok=True)
            elif not doc["state"].get("dropped"):
                live.append((float(doc.get("queued_at", 0)), p.stem, doc))
        live.sort(key=lambda x: x[0])
        video_too_old = self.now() - KEEP_VIDEO_DAYS * 86400
        for i, (t, rid, doc) in enumerate(live):
            if t >= video_too_old and i >= len(live) - KEEP_VIDEOS:
                continue
            dropped.append(rid)
            if doc["state"].get("report_sent"):
                self._remove_video(rid, keep_state=True)
                doc["state"]["dropped"] = True
                self._write_video_doc(rid, doc)
            else:
                self._remove_video(rid)
                report_file = self.folder / f"{rid}.json"
                try:
                    rdoc = json.loads(report_file.read_text(encoding="utf-8"))
                    rdoc["report"] = Report.from_json(rdoc["report"]).without_video().to_json()
                    _write_atomic(report_file, json.dumps(rdoc, ensure_ascii=False).encode("utf-8"))
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # no report (or a broken one): nothing to keep
        return dropped


# ------------------------------------------------------------------ sending
class Sender:
    """Posts reports to the receiving address *url* (None: not set up). Every report is first written to the
    outbox, so one that cannot go out now waits there; flush() sends what waits, oldest first."""

    def __init__(self, fetcher, folder, url: str | None, now=time.time):
        self.fetcher = fetcher
        self.folder = Path(folder)
        self.url = url
        self.now = now
        self.outbox = Outbox(self.folder, now=now)
        self._in_flight = set()
        self._flushing = False  # one flush at a time: a flush asked for meanwhile joins the running one
        self._waiters, self._tried, self._run_sent, self._tried_videos = [], set(), 0, set()

    def ready(self) -> bool:
        return bool(self.url)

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
        """answered(state, sentence, outcome): state "sent" or "queued"; outcome "sent", "offline", "busy",
        "refused" (the script read it and said no) or "odd" (anything else). Google's answer comes behind a
        redirect, which is followed; the report counts as sent only on the script's own {"ok": true, "id": …}, so a
        sign-in page or an error page keeps it."""
        self._in_flight.add(report.id)

        def done(data, status, offline):
            self._in_flight.discard(report.id)
            answer = read_answer(data) if status == 200 else {}
            if answer.get("ok") is True and answer.get("id") == report.id:
                if report.video is not None:  # its pieces go next: the video stays when the report leaves
                    self.outbox.set_video_state(report.id, {"report_sent": True, "taken": 0})
                self.outbox.drop(report.id)
                self._count_sent()
                answered("sent", SENT_VIDEO if report.video is not None else SENT, "sent")
            elif offline or not status:
                answered("queued", OFFLINE, "offline")
            elif answer.get("ok") is False and answer.get("why") == "busy":
                answered("queued", BUSY, "busy")
            elif answer.get("ok") is False and answer.get("why") == "unknown report version":
                answered("queued", NEEDS_UPDATE, "refused")  # the owner's script predates pictures and videos
            elif answer.get("ok") is False:
                why = " ".join(str(answer.get("why") or "no reason given").split())[:80]
                answered("queued", REFUSED_BY.format(why=why), "refused")
            else:
                answered("queued", ODD.format(status=status), "odd")

        self.fetcher.post(self.url, report_body(report), "application/json; charset=utf-8", done,
                          follow_redirects=True)

    def send(self, report: Report, done) -> None:
        """Send *report* now if it can go: done(state, sentence), state "sent", "queued" (offline or refused: it
        waits), "limit" (10 this hour: it waits) or "not_set_up" (no form yet: it waits); "not_kept" when it could
        not go and the outbox could not be written either (Save to file… is left)."""
        no_video = False
        try:
            report = self.outbox.add(report)  # what goes is what was kept: the pieces come from the same copy
            kept = True
        except OSError:
            kept = False
            if report.video is not None:  # it could not be copied (in use, gone, disk full): never half-sent
                report, no_video = report.without_video(), True
                try:
                    report = self.outbox.add(report)
                    kept = True
                except OSError:
                    pass
        if not self.ready():
            done("not_set_up", NOT_SET_UP) if kept else done("not_kept", NOT_KEPT)
            return
        if self._limited():
            done("limit", LIMIT) if kept else done("not_kept", NOT_KEPT)
            return

        def answered(state, sentence, _outcome):
            if state != "sent" and not kept:
                state, sentence = "not_kept", NOT_KEPT
            elif state == "sent" and no_video:
                sentence = SENT_NO_VIDEO
            done(state, sentence)
            if state == "sent":
                self.flush()  # older reports that waited go too, now the receiving address answers

        self._post(report, answered)

    def flush(self, done=None) -> None:
        """Send what waits, oldest first, one after another. done(sent_count). A report the script refuses (it read
        it and said no) is kept and the next one tried; no internet, "busy" or an odd answer stops it (the rest would
        fail the same way). A flush asked for while one runs joins it: each report is posted once."""
        if done is not None:
            self._waiters.append(done)
        if self._flushing:
            return
        self._flushing, self._tried, self._run_sent, self._tried_videos = True, set(), 0, set()
        try:
            self.outbox.prune()  # a video kept too long is given up (its report still goes, or the script is told)
        except OSError:
            pass
        self._step()

    def _step(self) -> None:
        nxt = None
        if self.ready() and not self._limited():
            # read afresh each time: a report sent meanwhile is gone, one added meanwhile goes too
            nxt = next((r for r in self.outbox.items() if r.id not in self._in_flight and r.id not in self._tried),
                       None)
        if nxt is None:
            self._piece_step()  # the reports that could go went: now the videos of those taken
            return
        self._tried.add(nxt.id)
        self._post(nxt, self._stepped)

    def _stepped(self, _state: str, _sentence: str, outcome: str) -> None:
        if outcome == "sent":
            self._run_sent += 1
        elif outcome != "refused":
            self._end_flush()
            return
        self._step()

    # videos, piece by piece, after their reports
    def _piece_step(self) -> None:
        """Post the next piece of the oldest video whose report was taken (or tell the script a video was given up).
        A piece taken moves its video on; "no video wanted" drops it; busy, offline or an odd answer stops (the
        pieces wait, and go on from the first piece not taken, even after PostTerra starts again)."""
        nxt = None
        if self.ready():
            try:
                nxt = next(((rid, v, st) for rid, v, st in self.outbox.waiting_videos()
                            if rid not in self._tried_videos), None)
            except OSError:
                nxt = None
        if nxt is None:
            self._end_flush()
            return
        rid, video, state = nxt
        if video is None:
            body, index = dropped_body(rid, str(state.get("video_id") or "")), None
        else:
            index = int(state.get("taken", 0))
            if index >= video.parts:
                self.outbox.video_done(rid)
                self._piece_step()
                return
            try:
                body = piece_body(rid, video, index, video.piece(index))
            except OSError:  # the outbox's copy can't be read: the script is told it won't come
                self.outbox.set_video_state(rid, {**state, "dropped": True})
                self._piece_step()
                return

        def done(data, status, _offline):
            answer = read_answer(data) if status == 200 else {}
            why = str(answer.get("why") or "")
            if answer.get("ok") is True and answer.get("id") == rid and (index is None or answer.get("index") == index):
                if index is None or index + 1 >= video.parts:
                    self.outbox.video_done(rid)
                else:
                    self.outbox.set_video_state(rid, {"report_sent": True, "taken": index + 1})
            elif answer.get("ok") is False and why.startswith("no video wanted"):
                self.outbox.video_done(rid)
            elif answer.get("ok") is False and why != "busy":
                self._tried_videos.add(rid)  # refused for another reason: kept, tried again next time
            else:
                self._end_flush()  # busy, no internet or an odd answer: the rest would fare the same
                return
            self._piece_step()

        self.fetcher.post(self.url, body, "application/json; charset=utf-8", done, follow_redirects=True)

    def _end_flush(self) -> None:
        waiters, self._waiters, self._flushing = self._waiters, [], False
        for w in waiters:
            w(self._run_sent)
