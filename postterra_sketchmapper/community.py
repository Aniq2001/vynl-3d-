"""The online community of presets: the list of published presets (index.json in the public GitHub repository),
their pictures and files, kept in a folder so they work offline, and sending a preset to the relay to be published.

Sharing sends the .ptpreset to a small relay (a Cloudflare Worker, community_service/relay) that opens a pull
request on the private intake repository. A job there checks the file and, when it passes, publishes it in the
public repository (community_service/intake); nobody approves it first (Anthony's choice, 2026-12-14), so a tile's
⋯ menu has Report…, and the owners can take one down. No account, no e-mail: the author is a name the sharer types.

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

RAW_BASE = "https://raw.githubusercontent.com/Aniq2001/vynl-3d-/main/community_catalog/"
DEFAULT_REPO_URL = "https://github.com/Aniq2001/vynl-3d-/tree/main/community_catalog"
CATALOG_KEY = "community/catalog_url"  # settings: custom GitHub repo (owner/repo) or HTTPS base URL
STREAM_ONLY_KEY = "community/stream_only"  # settings: True = stream online without saving cache files to disk
RELAY_URL = ""  # the relay's address once it is deployed (community_service/SETUP.md); a setting overrides it
RELAY_KEY = "community/relay_url"  # settings: the relay's address ("" = sharing not set up)
AUTHOR_KEY = "community/author"  # settings: the name the user shares under (remembered)
INDEX_AGE = 3600.0  # seconds: index.json is fetched again at most once an hour (unless Refresh)
MAX_THUMB = 300 * 1024
SENT = "Sent. It shows in Community for everyone once the automatic check passes: Refresh in a few minutes."
NOT_SET_UP = ("Sharing is not set up yet: the community's relay address is missing. Export the preset to a file "
              "and send it by hand meanwhile.")
OFFLINE = "No internet: the preset was not sent. Try again when you are online."
_ID = re.compile(r"^[a-z0-9-]{1,48}$")
_PATH = re.compile(r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*$")
_GH_SHORT = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?:@([A-Za-z0-9_./-]+))?$")
_GH_URL = re.compile(r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/tree/([A-Za-z0-9_./-]+))?/?$")


def normalize_catalog_base(raw: str) -> str:
    """Turn a GitHub shorthand (``owner/repo`` or ``owner/repo@branch``), a GitHub repo URL, or an HTTPS URL
    into a normalized raw catalog base URL ending with ``/`` (or ``""`` when empty/invalid)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    m = _GH_SHORT.match(s)
    if m:
        owner, repo, branch = m.group(1), m.group(2), m.group(3) or "main"
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/"
    m = _GH_URL.match(s)
    if m:
        owner, repo, branch = m.group(1), m.group(2), m.group(3) or "main"
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/"
    if s.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        if s.endswith("/index.json"):
            s = s[:-len("index.json")]
        return s if s.endswith("/") else s + "/"
    return ""


def _fetch_catalog_index(url: str, timeout: float) -> tuple[int, dict | None, str]:
    """Fetch and parse one ``index.json`` URL. Returns ``(status_code, doc_or_none, error_kind)``."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "PostTerra-SketchMapper/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            code = int(getattr(resp, "status", 200))
            body = resp.read(2 * 1024 * 1024)
        doc = json.loads(body.decode("utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("presets"), list):
            return code, None, "invalid_format"
        return code, doc, "ok"
    except urllib.error.HTTPError as e:
        return int(e.code), None, "not_found" if e.code == 404 else "error"
    except Exception:
        return 0, None, "offline"


def probe_catalog_url(catalog_url: str = "", timeout: float = 6.0) -> dict:
    """Check whether a Community library address is reachable online."""
    raw = str(catalog_url or "").strip()
    if raw:
        base = normalize_catalog_base(raw)
        if not base:
            return {
                "ok": False,
                "status_code": None,
                "status": "invalid",
                "url": raw,
                "preset_count": 0,
                "reason": "Invalid catalog address — paste the link your team gave you, or leave it blank for the official library.",
            }
    else:
        base = RAW_BASE

    url = base + "index.json"
    code, doc, kind = _fetch_catalog_index(url, timeout)

    # If a user pasted the root of a repository that hosts its catalog under community_catalog/,
    # check that subfolder automatically so they don't need a separate repo.
    if kind == "not_found" and raw and not base.rstrip("/").endswith("/community_catalog"):
        sub_base = base + "community_catalog/"
        sub_url = sub_base + "index.json"
        sub_code, sub_doc, sub_kind = _fetch_catalog_index(sub_url, timeout)
        if sub_kind == "ok" and sub_doc is not None:
            base, url, code, doc, kind = sub_base, sub_url, sub_code, sub_doc, sub_kind

    if kind == "ok" and doc is not None:
        count = len(doc["presets"])
        return {
            "ok": True,
            "status_code": code,
            "status": "online",
            "url": url,
            "resolved_base": base,
            "preset_count": count,
            "reason": f"Connected — {count} community model{'s' if count != 1 else ''} ready to browse.",
        }
    if kind == "invalid_format":
        return {
            "ok": False,
            "status_code": code,
            "status": "invalid_format",
            "url": url,
            "preset_count": 0,
            "reason": "That link responded, but it doesn't look like a SketchMapper community library.",
        }
    if kind == "not_found":
        return {
            "ok": False,
            "status_code": 404,
            "status": "not_found",
            "url": url,
            "preset_count": 0,
            "reason": "That community library isn't online yet. Ask your team for their link, or keep sharing models right on this PC.",
        }
    if kind == "error":
        return {
            "ok": False,
            "status_code": code,
            "status": "error",
            "url": url,
            "preset_count": 0,
            "reason": "That community library couldn't be reached right now. Try again in a moment.",
        }
    return {
        "ok": False,
        "status_code": 0,
        "status": "offline",
        "url": url,
        "preset_count": 0,
        "reason": "No internet right now. Models already saved on this PC still work offline.",
    }


@dataclass
class Entry:
    """One preset in Community: a published one from index.json (local="") or one shared on this PC
    (local="pending" while being checked, or local="local" when online sharing is not set up)."""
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
    local: str = ""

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


def _local_id(name: str, digest: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:32] or "preset"
    return f"{slug}-{digest[:6]}"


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

    def __init__(self, fetcher, folder, relay_url: str = "", now=time.time, raw_base: str = "",
                 stream_only: bool = False):
        self.fetcher = fetcher
        self.folder = Path(folder)
        self.relay_url = str(relay_url or "").strip().rstrip("/")
        self._raw_base = normalize_catalog_base(raw_base)
        self.now = now
        self.stream_only = bool(stream_only)
        self._mem_index: dict = {}
        self._mem_thumbs: dict[str, bytes] = {}
        self._catalogue = None

    @property
    def catalog_base(self) -> str:
        """The active online catalog base URL (custom setting if configured, else module RAW_BASE)."""
        return self._raw_base or RAW_BASE

    def set_endpoints(self, catalog_url: str = "", relay_url: str | None = None) -> None:
        """Update the online catalog base URL and/or relay URL live (clears stale index cache if URL changed)."""
        new_base = normalize_catalog_base(catalog_url)
        if new_base != self._raw_base:
            self._raw_base = new_base
            self._mem_index = {}
            self._mem_thumbs.clear()
            self._index_path().unlink(missing_ok=True)
        if relay_url is not None:
            self.relay_url = str(relay_url or "").strip().rstrip("/")

    def set_stream_only(self, enabled: bool, clear_existing: bool = False) -> tuple[int, int]:
        """Switch between zero-storage online streaming and disk caching."""
        self.stream_only = bool(enabled)
        if clear_existing and self.stream_only:
            return self.clear_cache(include_local=False)
        return (0, 0)

    def _cache_targets(self, include_local: bool = False) -> list[Path]:
        targets = [
            self.folder / "presets",
            self.folder / "thumbs",
            self.folder / "web_cache",
            self._index_path(),
        ]
        if include_local:
            targets += [self.folder / "local", self._local_path()]
        return targets

    def cache_stats(self, include_local: bool = False) -> tuple[int, int]:
        """Return ``(file_count, total_bytes)`` currently stored in re-downloadable cache files."""
        files, total = 0, 0
        for p in self._cache_targets(include_local=include_local):
            if p.is_file():
                try:
                    total += p.stat().st_size
                    files += 1
                except OSError:
                    pass
            elif p.is_dir():
                for child in p.rglob("*"):
                    if child.is_file():
                        try:
                            total += child.stat().st_size
                            files += 1
                        except OSError:
                            pass
        return files, total

    def clear_cache(self, include_local: bool = False) -> tuple[int, int]:
        """Remove re-downloadable cache files from disk and return ``(files_removed, bytes_freed)``."""
        files, total = self.cache_stats(include_local=include_local)
        self._mem_index = {}
        self._mem_thumbs.clear()
        for p in self._cache_targets(include_local=include_local):
            try:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.is_file():
                    p.unlink(missing_ok=True)
            except OSError:
                pass
        return files, total

    # ------------------------------------------------------------------ the list
    def _index_path(self) -> Path:
        return self.folder / "index.json"

    def _cached(self) -> dict:
        if self._mem_index:
            return self._mem_index
        try:
            doc = json.loads(self._index_path().read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else {}
        except (OSError, ValueError):
            return {}

    def _remote_entries(self) -> list[Entry]:
        """The approved presets in the cached index.json (none before the first refresh)."""
        idx = self._cached().get("index")
        rows = idx.get("presets", []) if isinstance(idx, dict) else []
        out, seen = [], set()
        for row in rows if isinstance(rows, list) else []:
            e = Entry.from_dict(row)
            if e is not None and e.id not in seen:
                seen.add(e.id)
                out.append(e)
        return out

    def _local_path(self) -> Path:
        return self.folder / "local.json"

    def local_entries(self) -> list[Entry]:
        """Presets shared from this PC (being checked, or kept locally when online sharing is not set up)."""
        try:
            rows = json.loads(self._local_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        out, seen = [], set()
        for row in rows if isinstance(rows, list) else []:
            e = Entry.from_dict(row)
            if e is None or e.id in seen:
                continue
            state = str(row.get("local", "local"))
            e.local = state if state in ("local", "pending") else "local"
            if not (self.folder / "local" / f"{e.id}{pr.SUFFIX}").is_file():
                continue
            seen.add(e.id)
            out.append(e)
        return out

    def entries(self) -> list[Entry]:
        """Presets to show in Community: locally shared ones not yet published, then approved online ones."""
        remote = self._remote_entries()
        listed_ids = {e.id for e in remote}
        listed_hashes = {e.sha256 for e in remote}
        local = [e for e in self.local_entries() if e.id not in listed_ids and e.sha256 not in listed_hashes]
        return local + remote

    def refresh(self, done, force: bool = False) -> None:
        """done(entries, status): "online" (fetched now), "cached" (fetched less than an hour ago), "offline"
        (no internet) or "unavailable" (online, but the community catalog could not be read). After an online
        fetch, remote presets no longer listed (taken down) are deleted here; locally shared ones stay."""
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
                done(self.entries(), "offline" if offline else "unavailable")
                return
            payload = {"fetched": self.now(), "index": index}
            self._mem_index = payload
            if not self.stream_only:
                _write_atomic(self._index_path(), json.dumps(payload).encode("utf-8"))
            remote = self._remote_entries()
            self._forget_taken_down({e.id for e in remote})
            self._prune_published_local({e.id for e in remote}, {e.sha256 for e in remote})
            done(self.entries(), "online")

        self.fetcher.get(self.catalog_base + "index.json", got)

    def _prune_published_local(self, listed_ids: set, listed_hashes: set) -> None:
        """Drop locally kept pending/shared copies once the same preset is live in the approved catalog."""
        current = self.local_entries()
        kept = [e for e in current if e.id not in listed_ids and e.sha256 not in listed_hashes]
        if len(kept) == len(current):
            return
        for e in current:
            if e.id in listed_ids or e.sha256 in listed_hashes:
                (self.folder / "local" / f"{e.id}{pr.SUFFIX}").unlink(missing_ok=True)
                (self.folder / "local" / f"{e.id}.png").unlink(missing_ok=True)
        _write_atomic(self._local_path(), json.dumps([e.to_dict() for e in kept], indent=1).encode("utf-8"))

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
        """done(PNG bytes or None): the tile picture, from memory/folder or fetched once."""
        if entry.local:
            path = self.folder / "local" / f"{entry.id}.png"
            done(path.read_bytes() if path.is_file() else None)
            return
        mem = self._mem_thumbs.get(entry.id)
        if mem is not None:
            done(mem)
            return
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
            png = bytes(data)
            if self.stream_only:
                if len(self._mem_thumbs) >= 120:
                    self._mem_thumbs.pop(next(iter(self._mem_thumbs)))
                self._mem_thumbs[entry.id] = png
            else:
                _write_atomic(path, png)
            done(png)

        self.fetcher.get(self.catalog_base + entry.thumb, got)

    def _preset_path(self, entry: Entry) -> Path:
        sub = "local" if entry.local else "presets"
        return self.folder / sub / f"{entry.id}{pr.SUFFIX}"

    def downloaded(self, entry: Entry) -> bool:
        return self._preset_path(entry).is_file()

    def remove_download(self, entry: Entry) -> None:
        if entry.local:
            self.remove_local(entry.id)
            return
        self._preset_path(entry).unlink(missing_ok=True)

    def save_local(self, data: bytes, meta: dict, thumb_png: bytes = b"", pid: str = "",
                   state: str = "local") -> Entry:
        """Keep a preset shared from this PC so it shows in Community right away (even while awaiting review or
        before online sharing is configured)."""
        blob = bytes(data)
        digest = hashlib.sha256(blob).hexdigest()
        eid = pid if isinstance(pid, str) and _ID.match(pid) else _local_id(meta.get("name", ""), digest)
        _write_atomic(self.folder / "local" / f"{eid}{pr.SUFFIX}", blob)
        png = bytes(thumb_png or b"")
        has_thumb = bool(png) and len(png) <= MAX_THUMB and png.startswith(b"\x89PNG")
        if has_thumb:
            _write_atomic(self.folder / "local" / f"{eid}.png", png)
        entry = Entry(
            id=eid,
            kind=str(meta.get("kind", "")),
            name=str(meta.get("name", ""))[:pr.MAX_NAME],
            category=str(meta.get("category", "")),
            author=str(meta.get("author", ""))[:pr.MAX_AUTHOR],
            tags=[str(t)[:pr.MAX_TAG] for t in meta.get("tags", []) if isinstance(t, str)][:pr.MAX_TAGS],
            description=str(meta.get("description", ""))[:pr.MAX_DESCRIPTION],
            thumb=f"local/{eid}.png" if has_thumb else "",
            file=f"local/{eid}{pr.SUFFIX}",
            size=len(blob),
            sha256=digest,
            created=datetime.date.today().isoformat(),
            local=state if state in ("local", "pending") else "local",
        )
        rows = [e.to_dict() for e in self.local_entries() if e.id != eid]
        _write_atomic(self._local_path(), json.dumps([entry.to_dict()] + rows, indent=1).encode("utf-8"))
        return entry

    def remove_local(self, eid: str) -> None:
        """Delete a locally shared preset kept on this PC."""
        if not isinstance(eid, str) or not _ID.match(eid):
            return
        (self.folder / "local" / f"{eid}{pr.SUFFIX}").unlink(missing_ok=True)
        (self.folder / "local" / f"{eid}.png").unlink(missing_ok=True)
        kept = [e.to_dict() for e in self.local_entries() if e.id != eid]
        _write_atomic(self._local_path(), json.dumps(kept, indent=1).encode("utf-8"))

    def catalogue(self) -> dict:
        if self._catalogue is None:
            from .preset_use import catalogue

            self._catalogue = catalogue()
        return self._catalogue

    def download(self, entry: Entry, done) -> None:
        """done(preset or None, status): "ok", "newer" (needs a newer SketchMapper), "bad" (changed on the way or
        breaks a rule; nothing is kept), "offline" (no internet) or "unavailable" (server could not serve it)."""
        path = self._preset_path(entry)
        if path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == entry.sha256:
                done(*self._checked(data))
                return
            if entry.local:
                done(None, "bad")
                return
            path.unlink(missing_ok=True)  # changed since (a new version): fetch it again
        if entry.local:
            done(None, "bad")
            return

        def got(data, offline):
            if data is None:
                done(None, "offline" if offline else "unavailable")
                return
            data = bytes(data)
            if hashlib.sha256(data).hexdigest() != entry.sha256:
                done(None, "bad")
                return
            preset, status = self._checked(data)
            if preset is not None and not self.stream_only:
                _write_atomic(path, data)
            done(preset, status)

        self.fetcher.get(self.catalog_base + entry.file, got)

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
                self.save_local(data, meta, thumb_png, pid=pid, state="pending")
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
        listed = {e.id for e in self._remote_entries()}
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
    from .preset_use import full_catalogue

    folder = Path(folder)
    (folder / "tools").mkdir(parents=True, exist_ok=True)
    (folder / "catalogue").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pr.__file__, folder / "tools" / "presets.py")
    (folder / "catalogue" / "designs.json").write_text(json.dumps(full_catalogue(), indent=1), encoding="utf-8")


def _render_starter_thumb(parts, size: int = pr.THUMB) -> bytes:
    """Render a crisp deterministic isometric PNG thumbnail (256x256) from design MeshParts (zero Qt)."""
    import io
    import numpy as np
    from PIL import Image, ImageDraw

    im = Image.new("RGBA", (size, size), (240, 244, 250, 255))
    draw = ImageDraw.Draw(im)
    # Soft vertical sky backdrop
    for y in range(size):
        t = y / max(1, size - 1)
        r = int(230 + 18 * t)
        g = int(237 + 13 * t)
        b = int(247 + 6 * t)
        draw.line([(0, y), (size, y)], fill=(r, g, b, 255))

    tris = []
    cols = []
    for p in parts:
        v = np.asarray(p.vertices, float)
        f = np.asarray(p.faces, np.int64)
        if not len(v) or not len(f):
            continue
        col = tuple(int(c) for c in (p.color if p.color is not None else (160, 175, 195)))[:3]
        t_arr = v[f]
        tris.append(t_arr)
        cols.append(np.tile(np.array(col, float), (len(t_arr), 1)))

    if tris:
        T = np.concatenate(tris, axis=0)
        C = np.concatenate(cols, axis=0)
        # Keep render fast if huge mesh
        if len(T) > 4500:
            step = max(1, len(T) // 4500)
            T = T[::step]
            C = C[::step]
        # Isometric projection (azimuth 38 deg, elevation 26 deg)
        az = np.radians(38.0)
        el = np.radians(26.0)
        ca, sa = np.cos(az), np.sin(az)
        ce, se = np.cos(el), np.sin(el)
        right = np.array([ca, sa, 0.0])
        up = np.array([-sa * se, ca * se, ce])
        view = np.array([sa * ce, -ca * ce, se])

        px = T @ right
        py = T @ up
        pz = T @ view
        lo_x, hi_x = float(px.min()), float(px.max())
        lo_y, hi_y = float(py.min()), float(py.max())
        span = max(hi_x - lo_x, hi_y - lo_y, 1e-3)
        pad = size * 0.12
        scale = (size - 2.0 * pad) / span
        ox = 0.5 * size - 0.5 * (lo_x + hi_x) * scale
        oy = 0.5 * size + 0.5 * (lo_y + hi_y) * scale

        # Simple directional shading
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nl = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n = n / nl
        light = np.array([0.45, -0.55, 0.70])
        light /= np.linalg.norm(light)
        shade = 0.52 + 0.48 * np.abs(n @ light)
        order = np.argsort(pz.mean(axis=1))
        for idx in order:
            pts = [
                (float(px[idx, k] * scale + ox), float(-py[idx, k] * scale + oy))
                for k in range(3)
            ]
            s = float(shade[idx])
            rgb = tuple(max(0, min(255, int(C[idx, k] * s))) for k in range(3)) + (255,)
            draw.polygon(pts, fill=rgb)

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


STARTER_PRESETS: tuple[tuple[str, str, str, list[str]], ...] = (
    ("aframe_cabin", "A-Frame Cabin (Finished)", "Timber & matte-black metal A-Frame cabin on raised piers with front deck.", ["cabin", "aframe", "timber"]),
    ("aframe_frame", "A-Frame Cabin Frame Stage", "Structural timber & C-purlin A-Frame skeleton for stage-by-stage framing.", ["aframe", "frame", "structure"]),
    ("steel_cpurlin", "Galvanized C-Purlin (2x4)", "Cold-formed galvanized steel lipped C-purlin channel for roof & wall framing.", ["steel", "purlin", "framing"]),
    ("house_malay", "Malay Stilt House", "Traditional elevated timber Malay stilt house with pitched roof and veranda.", ["malay", "house", "heritage"]),
    ("shophouse", "Heritage Shophouse", "Two-storey shophouse bay with five-foot walkway and pitched clay roof.", ["shophouse", "commercial", "heritage"]),
    ("villa", "Modern Tropical Villa", "Contemporary architectural villa with clean massing and generous glazing.", ["villa", "modern", "residential"]),
    ("longhouse_section", "Iban Longhouse Section", "Modular Borneo longhouse structural bay on raised timber stilts.", ["longhouse", "sarawak", "heritage"]),
    ("pergola", "Garden Timber Pergola", "Open timber shade pergola for courtyards, decks, and resort pathways.", ["pergola", "outdoor", "timber"]),
)


def build_starter_catalog(output_dir, author: str = "PostTerra Team",
                          repo_slug: str = "Aniq2001/vynl-3d-") -> dict:
    """Build a complete, publish-ready public GitHub Community catalog folder containing ``index.json``,
    ``README.md``, validated ``.ptpreset`` files, 256px PNG thumbnails, and ``publish_to_github.ps1``."""
    import io
    import zipfile
    from . import designs as ds
    from .preset_use import catalogue as _build_catalogue

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cat = _build_catalogue()
    by_key = {d.key: d for d in ds.DESIGNS}
    today = datetime.date.today().isoformat()
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows: list[dict] = []
    for design_key, title, desc, tags in STARTER_PRESETS:
        d = by_key.get(design_key)
        if d is None or design_key not in ds.BUILDERS:
            continue
        parts = ds.build(design_key)
        thumb_png = _render_starter_thumb(parts)
        values = {p.key: float(p.default) for p in d.params}
        meta = {
            "format": pr.FORMAT,
            "kind": "design",
            "name": title[:pr.MAX_NAME],
            "category": d.category,
            "author": str(author or "PostTerra Team")[:pr.MAX_AUTHOR],
            "description": desc[:pr.MAX_DESCRIPTION],
            "tags": list(tags)[:pr.MAX_TAGS],
            "licence": pr.LICENCE,
            "created": today,
            "design": {"key": design_key, "values": values, "parts": {}},
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("preset.json", json.dumps(meta, indent=1))
            z.writestr("thumb.png", thumb_png)
        blob = buf.getvalue()
        # Validate every single generated preset with SketchMapper's strict checker
        pr.read_preset(blob, cat)
        digest = hashlib.sha256(blob).hexdigest()
        pid = _local_id(title, digest)
        pdir = out / "presets" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        rel_file = f"presets/{pid}/{pid}{pr.SUFFIX}"
        rel_thumb = f"presets/{pid}/thumb.png"
        _write_atomic(out / rel_file, blob)
        _write_atomic(out / rel_thumb, thumb_png)
        rows.append({
            "id": pid,
            "kind": "design",
            "name": meta["name"],
            "category": meta["category"],
            "author": meta["author"],
            "tags": meta["tags"],
            "description": meta["description"],
            "thumb": rel_thumb,
            "file": rel_file,
            "size": len(blob),
            "sha256": digest,
            "created": today,
        })

    index_doc = {"format": 1, "updated": now_iso, "presets": rows}
    _write_atomic(out / "index.json", json.dumps(index_doc, indent=2).encode("utf-8"))

    # Copy public README if available
    src_readme = Path(__file__).resolve().parent.parent / "community_service" / "public" / "README.md"
    if src_readme.is_file():
        shutil.copyfile(src_readme, out / "README.md")

    # Write a 1-click PowerShell publish script for GitHub
    ps1 = (
        f"# Publish PostTerra SketchMapper Community Catalog to GitHub\n"
        f"# 1. Create an empty PUBLIC repo at: https://github.com/new?name={repo_slug.split('/')[-1]}&visibility=public\n"
        f"# 2. Run this script in PowerShell from this folder.\n"
        f"$ErrorActionPreference = 'Stop'\n"
        f"if (-not (Test-Path .git)) {{ git init -b main }}\n"
        f"git add -A\n"
        f"git commit -m 'Publish SketchMapper online community catalog ({len(rows)} starter presets)'\n"
        f"git remote remove origin 2>$null\n"
        f"git remote add origin https://github.com/{repo_slug}.git\n"
        f"git push -u origin main\n"
        f"Write-Host 'Done! Your Community catalog is now LIVE online at https://raw.githubusercontent.com/{repo_slug}/main/index.json'\n"
    )
    _write_atomic(out / "publish_to_github.ps1", ps1.encode("utf-8"))
    return {"folder": str(out), "count": len(rows), "index_path": str(out / "index.json"), "presets": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m postterra_sketchmapper.community",
                                     description="Community presets: review jobs and starter online catalog.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export-checks", metavar="DIR",
                       help="write tools/presets.py and catalogue/designs.json into DIR (the intake checkout)")
    group.add_argument("--build-starter", metavar="DIR",
                       help="build a publish-ready online catalog (index.json + starter .ptpreset files) in DIR")
    parser.add_argument("--author", default="PostTerra Team", help="Author name for --build-starter presets")
    args = parser.parse_args(argv)
    if args.export_checks:
        export_checks(args.export_checks)
        print(f"Wrote tools/presets.py and catalogue/designs.json in {args.export_checks}")
    else:
        res = build_starter_catalog(args.build_starter, author=args.author)
        print(f"Built online starter catalog with {res['count']} presets in {res['folder']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
