"""The online community of presets: the list of approved presets (index.json in the public GitHub repository),
their pictures and files, kept in a folder so they work offline, and sending a preset to the relay for review.

Nothing is public until Anthony or Aniq approves it: sharing sends the .ptpreset to a small relay (a Cloudflare
Worker, community_service/relay) that opens a pull request on the private intake repository; approving = merging
it, which publishes the preset in the public repository (community_service/intake). No account, no e-mail: the
author is a name the sharer types.

This module has no Qt: the *fetcher* is ui.mappicker.NetworkFetcher in the app (get(url, done(data, offline)),
post(url, body, content_type, done(body, status, offline))) and a fake one in the tests.

    python -m postterra_sketchmapper.community --export-checks <intake checkout>

writes tools/presets.py (a byte copy of presets.py: the same checks as the app) and catalogue/designs.json (what a
preset may name) for the review jobs."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import secrets
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import presets as pr

RAW_BASE = "https://raw.githubusercontent.com/Anthony03s/sketchmapper-community/main/"
RELAY_URL = ""  # the relay's address once it is deployed (community_service/SETUP.md); a setting overrides it
RELAY_KEY = "community/relay_url"  # settings: the relay's address ("" = sharing not set up)
AUTHOR_KEY = "community/author"  # settings: the name the user shares under (remembered)
INDEX_AGE = 3600.0  # seconds: index.json is fetched again at most once an hour (unless Refresh)
MAX_THUMB = 300 * 1024
SENT = "Sent. Anthony or Aniq will look at it; it shows in Community once approved."
NOT_SET_UP = ("Sharing is not set up yet: the community's relay address is missing. Export the preset to a file "
              "and send it by hand meanwhile.")
OFFLINE = "No internet: the preset was not sent. Try again when you are online."
_ID = re.compile(r"^[a-z0-9-]{1,48}$")
_PATH = re.compile(r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*$")


@dataclass
class Entry:
    """One approved preset in index.json (thumb and file are paths under RAW_BASE)."""
    id: str
    kind: str
    name: str
    category: str
    author: str = ""
    tags: list = field(default_factory=list)
    description: str = ""
    thumb: str = ""
    file: str = ""
    size: int = 0
    sha256: str = ""
    created: str = ""

    @classmethod
    def from_dict(cls, d) -> "Entry | None":
        """The entry in *d*, or None when it is not a safe, complete entry (it is then left out)."""
        if not isinstance(d, dict):
            return None
        try:
            e = cls(id=str(d["id"]), kind=str(d.get("kind", "")), name=str(d.get("name", ""))[:pr.MAX_NAME],
                    category=str(d.get("category", "")), author=str(d.get("author", ""))[:pr.MAX_AUTHOR],
                    tags=[str(t)[:pr.MAX_TAG] for t in d.get("tags", []) if isinstance(t, str)][:pr.MAX_TAGS],
                    description=str(d.get("description", ""))[:pr.MAX_DESCRIPTION], thumb=str(d.get("thumb", "")),
                    file=str(d["file"]), size=int(d.get("size", 0)), sha256=str(d.get("sha256", "")).lower(),
                    created=str(d.get("created", "")))
        except (KeyError, TypeError, ValueError):
            return None
        safe = all(_PATH.match(p) and ".." not in p.split("/") for p in (e.file, e.thumb) if p)
        if not _ID.match(e.id) or not safe or not e.file or not re.fullmatch(r"[0-9a-f]{64}", e.sha256):
            return None
        return e

    def to_dict(self) -> dict:
        return asdict(self)


def _write_atomic(path: Path, data: bytes) -> None:
    """*data* into *path* by way of path.part: a failure never leaves a half-written file under the real name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(data)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


class Community:
    """The community's presets as this computer knows them, kept in *folder* (index.json, presets/<id>.ptpreset,
    thumbs/<id>.png, shared.json). *relay_url* "" = sharing is not set up. *now*: the clock (tests)."""

    def __init__(self, fetcher, folder, relay_url: str = "", now=time.time):
        self.fetcher = fetcher
        self.folder = Path(folder)
        self.relay_url = str(relay_url or "").strip().rstrip("/")
        self.now = now
        self._catalogue = None

    # ------------------------------------------------------------------ the list
    def _index_path(self) -> Path:
        return self.folder / "index.json"

    def _cached(self) -> dict:
        try:
            doc = json.loads(self._index_path().read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else {}
        except (OSError, ValueError):
            return {}

    def entries(self) -> list[Entry]:
        """The approved presets in the cached index.json (none before the first refresh)."""
        rows = self._cached().get("index", {}).get("presets", [])
        out, seen = [], set()
        for row in rows if isinstance(rows, list) else []:
            e = Entry.from_dict(row)
            if e is not None and e.id not in seen:
                seen.add(e.id)
                out.append(e)
        return out

    def refresh(self, done, force: bool = False) -> None:
        """done(entries, status): "online" (fetched now), "cached" (fetched less than an hour ago) or "offline"
        (couldn't fetch: the cached list). After a fetch, presets no longer listed (taken down) are deleted here."""
        fetched = self._cached().get("fetched")
        if not force and isinstance(fetched, (int, float)) and 0 <= self.now() - fetched < INDEX_AGE:
            done(self.entries(), "cached")
            return

        def got(data, offline):
            index = None
            if data is not None and not offline:
                try:
                    index = json.loads(bytes(data).decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    index = None
            if not isinstance(index, dict) or not isinstance(index.get("presets"), list):
                done(self.entries(), "offline")
                return
            _write_atomic(self._index_path(), json.dumps({"fetched": self.now(), "index": index}).encode("utf-8"))
            entries = self.entries()
            self._forget_taken_down({e.id for e in entries})
            done(entries, "online")

        self.fetcher.get(RAW_BASE + "index.json", got)

    def _forget_taken_down(self, listed: set) -> None:
        for sub, suffix in (("presets", ".ptpreset"), ("thumbs", ".png")):
            folder = self.folder / sub
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.name.endswith(suffix) and path.name[:-len(suffix)] not in listed:
                    path.unlink(missing_ok=True)
                elif path.name.endswith(".part"):
                    path.unlink(missing_ok=True)

    # ------------------------------------------------------------------ pictures and files
    def thumb(self, entry: Entry, done) -> None:
        """done(PNG bytes or None): the tile picture, from the folder or fetched once."""
        path = self.folder / "thumbs" / f"{entry.id}.png"
        if path.is_file():
            done(path.read_bytes())
            return
        if not entry.thumb:
            done(None)
            return

        def got(data, _offline):
            if data is None or len(data) > MAX_THUMB or not bytes(data).startswith(b"\x89PNG"):
                done(None)
                return
            _write_atomic(path, bytes(data))
            done(bytes(data))

        self.fetcher.get(RAW_BASE + entry.thumb, got)

    def _preset_path(self, entry: Entry) -> Path:
        return self.folder / "presets" / f"{entry.id}{pr.SUFFIX}"

    def downloaded(self, entry: Entry) -> bool:
        return self._preset_path(entry).is_file()

    def remove_download(self, entry: Entry) -> None:
        self._preset_path(entry).unlink(missing_ok=True)

    def catalogue(self) -> dict:
        if self._catalogue is None:
            from .preset_use import catalogue

            self._catalogue = catalogue()
        return self._catalogue

    def download(self, entry: Entry, done) -> None:
        """done(preset or None, status): "ok", "newer" (needs a newer SketchMapper), "bad" (changed on the way or
        breaks a rule; nothing is kept) or "offline" (couldn't fetch it; nothing is kept, try again later)."""
        path = self._preset_path(entry)
        if path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == entry.sha256:
                done(*self._checked(data))
                return
            path.unlink(missing_ok=True)  # changed since (a new version): fetch it again

        def got(data, _offline):
            if data is None:
                done(None, "offline")
                return
            data = bytes(data)
            if hashlib.sha256(data).hexdigest() != entry.sha256:
                done(None, "bad")
                return
            preset, status = self._checked(data)
            if preset is not None:
                _write_atomic(path, data)
            done(preset, status)

        self.fetcher.get(RAW_BASE + entry.file, got)

    def _checked(self, data: bytes) -> tuple:
        try:
            return pr.read_preset(data, self.catalogue())[0], "ok"
        except pr.PresetError as e:
            return None, "newer" if e.newer else "bad"

    # ------------------------------------------------------------------ sharing
    def sharing_ready(self) -> bool:
        return bool(self.relay_url)

    def submit(self, data: bytes, meta: dict, thumb_png: bytes, done) -> None:
        """Send the preset *data* (with its preset.json *meta* and tile picture) for review: done(id, SENT), or
        done(None, a plain sentence) when the relay refused it, there is no internet or sharing is not set up."""
        if not self.relay_url:
            done(None, NOT_SET_UP)
            return
        boundary = "ptpreset-" + secrets.token_hex(12)
        body = _multipart(boundary, [("preset", "preset.ptpreset", "application/octet-stream", bytes(data)),
                                     ("meta", None, "application/json", json.dumps(meta).encode("utf-8")),
                                     ("thumb", "thumb.png", "image/png", bytes(thumb_png))])

        def answered(answer, status, offline):
            if offline or (answer is None and not status):
                done(None, OFFLINE)
                return
            try:
                doc = json.loads(bytes(answer or b"").decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                doc = {}
            doc = doc if isinstance(doc, dict) else {}
            pid = doc.get("id")
            if status == 200 and isinstance(pid, str) and _ID.match(pid):
                self._remember(pid, str(meta.get("name", "")))
                done(pid, SENT)
                return
            error = doc.get("error")
            done(None, str(error)[:300] if isinstance(error, str) and error else
                 f"The community could not take the preset (answer {status}). Try again later.")

        self.fetcher.post(self.relay_url + "/submit", body, f"multipart/form-data; boundary={boundary}", answered)

    def _shared_path(self) -> Path:
        return self.folder / "shared.json"

    def _shared(self) -> list:
        try:
            rows = json.loads(self._shared_path().read_text(encoding="utf-8"))
            return [r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]
        except (OSError, ValueError, TypeError):
            return []

    def _remember(self, pid: str, name: str) -> None:
        rows = self._shared() + [{"id": pid, "name": name, "date": datetime.date.today().isoformat()}]
        _write_atomic(self._shared_path(), json.dumps(rows, indent=1).encode("utf-8"))

    def my_shared(self) -> list[dict]:
        """What this computer sent ({id, name, date}), each with "approved": listed in the community now."""
        listed = {e.id for e in self.entries()}
        return [dict(r, approved=r["id"] in listed) for r in self._shared()]


def _multipart(boundary: str, parts) -> bytes:
    out = []
    for name, filename, content_type, data in parts:
        head = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            head += f'; filename="{filename}"'
        out.append(f"--{boundary}\r\n{head}\r\nContent-Type: {content_type}\r\n\r\n".encode("utf-8") + data + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(out)


# ---------------------------------------------------------------------------------------------- for the jobs
def export_checks(folder) -> None:
    """Write <folder>/tools/presets.py (a byte copy of presets.py) and <folder>/catalogue/designs.json."""
    from .preset_use import catalogue

    folder = Path(folder)
    (folder / "tools").mkdir(parents=True, exist_ok=True)
    (folder / "catalogue").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pr.__file__, folder / "tools" / "presets.py")
    (folder / "catalogue" / "designs.json").write_text(json.dumps(catalogue(), indent=1), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postterra_sketchmapper.community",
                                     description="Community presets: files for the review jobs.")
    parser.add_argument("--export-checks", metavar="DIR", required=True,
                        help="write tools/presets.py and catalogue/designs.json into DIR (the intake checkout)")
    args = parser.parse_args(argv)
    export_checks(args.export_checks)
    print(f"Wrote tools/presets.py and catalogue/designs.json in {args.export_checks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
