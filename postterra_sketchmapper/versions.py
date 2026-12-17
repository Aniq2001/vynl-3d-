"""Earlier versions of a project file (no Qt): each save puts the file that was there in the app's own folder first.

``<folder>/<name>-<a number for its place>/2026-03-01 14.05.33.ptsm``, named by when that version was saved, and
``about.json`` with the project's path. Where the disk allows it the version is the old file itself under a second name
(a hard link: nothing is copied), else a copy. At most KEEP for a project and LIMIT bytes for all, the oldest go first.
Nothing here stops a save: :func:`keep` never raises."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)
KEEP = 10
LIMIT = 2 * 1024 ** 3
ABOUT = "about.json"


@dataclass(frozen=True)
class Version:
    file: Path
    when: float  # when it was saved, seconds
    size: int


def place(folder, path) -> Path:
    """Where the versions of project file *path* are."""
    full = os.path.normcase(os.path.abspath(path))
    stem = "".join(c if c.isalnum() or c in " -_" else "_" for c in Path(path).stem)[:40].strip() or "design"
    return Path(folder) / f"{stem}-{hashlib.sha1(full.encode('utf-8')).hexdigest()[:10]}"


def _content(file) -> tuple | None:
    """What tells two project files apart without reading them through: their parts' names, sizes and checksums."""
    try:
        with zipfile.ZipFile(file) as z:
            return tuple(sorted((i.filename, i.file_size, i.CRC) for i in z.infolist()))
    except (OSError, zipfile.BadZipFile):
        return None


def _rows(where: Path) -> list:
    out = []
    try:
        for f in where.glob("*.ptsm"):
            st = f.stat()
            out.append(Version(f, st.st_mtime, st.st_size))
    except OSError:
        pass
    return sorted(out, key=lambda v: (-v.when, v.file.name))


def versions(folder, path) -> list:
    """The kept versions of project file *path*, the newest first."""
    return _rows(place(folder, path))


def projects(folder) -> list:
    """(path of the project file, its newest version) of every project with versions, the last saved first."""
    out = []
    try:
        for where in Path(folder).iterdir():
            rows = _rows(where) if where.is_dir() else []
            if rows:
                try:
                    path = str(json.loads((where / ABOUT).read_text(encoding="utf-8"))["path"])
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                out.append((path, rows[0]))
    except OSError:
        pass
    return sorted(out, key=lambda r: -r[1].when)


def keep(folder, path) -> Path | None:
    """Keep the project file that is at *path* now, before another is saved there. None when there is none, when it is
    the same as the newest version, or when it could not be kept (that is only logged)."""
    try:
        path = Path(path)
        if not path.is_file():
            return None
        content = _content(path)
        if content is None:  # no project file
            return None
        where = place(folder, path)
        old = _rows(where)
        if old and _content(old[0].file) == content:
            return None
        where.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H.%M.%S", time.localtime(path.stat().st_mtime))
        to, k = where / f"{stamp}.ptsm", 2
        while to.exists():
            to, k = where / f"{stamp} ({k}).ptsm", k + 1
        try:
            os.link(path, to)
        except OSError:  # another disk, or one without hard links
            part = to.with_suffix(".part")
            try:
                shutil.copy2(path, part)
                os.replace(part, to)
            finally:
                part.unlink(missing_ok=True)
        (where / ABOUT).write_text(json.dumps({"path": os.path.abspath(path)}), encoding="utf-8")
        tidy(folder, where)
        return to if to.exists() else None
    except Exception as e:  # noqa: BLE001 - the save goes on whatever happens here
        log.warning("The version before of %s was not kept: %s", path, e)
        return None


def tidy(folder, where=None) -> None:
    """Delete the oldest past KEEP in *where* and past LIMIT in all."""
    if where is not None:
        for v in _rows(where)[KEEP:]:
            _delete(v.file)
    rows = []
    for d in Path(folder).iterdir():
        if d.is_dir():
            rows += _rows(d)
    total = 0
    for v in sorted(rows, key=lambda v: -v.when):
        total += v.size
        if total > LIMIT:
            _delete(v.file)


def _delete(file: Path) -> None:
    try:
        file.unlink()
    except OSError:  # open in another program: next time
        pass
