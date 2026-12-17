"""More than one scan in a design (no Qt): the first one stays the main one (``project.data``: outlines and the one
click model are made from it); the others are kept in ``project.more_scans`` and their points in ``project.scan_clouds``.

Each is read from its own file, and only where the file is gets saved with the design, as for the main scan. Scans in
the same coordinates come out in the right place to each other, also with big map coordinates: the points are kept near 0
as the main scan's are, moved by the difference of the two files' offsets ("shift").

An entry of ``more_scans``: {"id", "name", "path", "visible", "color" (r, g, b) or None, "shift" [x, y, z]}.
``project.scan_main``: {"visible", "color", "shift"} of the main one (shift: only after another scan was made the main
one)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .loaders import PointCloud, load_file

SCAN_FILTER = "Scans (*.las *.laz *.bin *.xyz *.pts)"
FAR = 20_000.0  # metres between two scans' middles that are worth a warning
MAIN = {"visible": True, "color": None, "shift": [0.0, 0.0, 0.0]}


# ------------------------------------------------------------------------------------------------- the saved part
def _colour(value):
    try:
        c = [int(v) for v in value]
        return c if len(c) == 3 and all(0 <= v <= 255 for v in c) else None
    except (TypeError, ValueError):
        return None


def _shift(value) -> list:
    try:
        s = [float(v) for v in value]
        return s if len(s) == 3 and np.isfinite(s).all() else [0.0, 0.0, 0.0]
    except (TypeError, ValueError):
        return [0.0, 0.0, 0.0]


def to_doc(prj) -> dict | None:
    """What the project file keeps (None: nothing, a design with one scan is saved as before)."""
    rows = [{k: e[k] for k in ("id", "name", "path", "visible", "color", "shift")} for e in prj.more_scans]
    main = {k: v for k, v in prj.scan_main.items() if v != MAIN[k]}
    return {"scans": rows, "main": main} if rows or main else None


def with_places(doc: dict, project_path) -> dict:
    """*doc* with where each scan is as seen from the project file, so a folder with both can be moved."""
    home = Path(project_path).resolve().parent
    rows = []
    for e in doc.get("scans", ()):
        try:
            rel = os.path.relpath(e["path"], home)
        except (ValueError, KeyError, TypeError):  # another drive
            rel = None
        rows.append(dict(e, near=Path(rel).as_posix()) if rel else dict(e))
    return dict(doc, scans=rows)


def from_doc(prj, doc, project_path=None, read=True) -> None:
    """The scans of a project file into *prj*, after its main scan (and the main scan's turn) are there. A file that
    isn't found stays in the list without points."""
    prj.more_scans, prj.scan_main, prj.scan_clouds = [], dict(MAIN), {}
    if not isinstance(doc, dict):
        return
    main = doc.get("main") if isinstance(doc.get("main"), dict) else {}
    prj.scan_main = {"visible": main.get("visible") is not False, "color": _colour(main.get("color")),
                     "shift": _shift(main.get("shift"))}
    pc = prj.points_data
    if pc is not None and any(prj.scan_main["shift"]):
        _move(pc, _turn(prj)[:3, :3] @ np.asarray(prj.scan_main["shift"]))
    rows = doc.get("scans")
    for e in rows if isinstance(rows, list) else ():
        if not isinstance(e, dict) or not e.get("path"):
            continue
        path = Path(str(e["path"]))
        if e.get("near") and isinstance(project_path, (str, os.PathLike)):  # beside the project file first
            near = Path(project_path).resolve().parent / str(e["near"])
            path = near.resolve() if near.is_file() else path
        row = {"id": _next_id(prj), "name": str(e.get("name") or path.stem), "path": str(path),
               "visible": e.get("visible") is not False, "color": _colour(e.get("color")), "shift": _shift(e.get("shift"))}
        prj.more_scans.append(row)
        if read:
            _read_again(prj, row)


def _read_again(prj, row) -> bool:
    try:
        pc = cloud_of(load_file(row["path"]))
    except Exception:  # not there, or not a scan any more
        return False
    _place(prj, row, pc)
    return True


# ------------------------------------------------------------------------------------------------- helpers
def _next_id(prj) -> int:
    return max((e["id"] for e in prj.more_scans), default=0) + 1


def entry(prj, sid) -> dict:
    e = next((e for e in prj.more_scans if e["id"] == sid), None)
    if e is None:
        raise ValueError("That scan is not in the design any more.")
    return e


def missing(prj) -> list:
    """The scans whose file wasn't found (their entries)."""
    return [e for e in prj.more_scans if e["id"] not in prj.scan_clouds]


def cloud_of(data) -> PointCloud:
    """The point cloud in what loaders.load_file gave."""
    pc = data if isinstance(data, PointCloud) else getattr(data, "cloud", None)
    if pc is None or not len(pc.points):
        raise ValueError("There are no scan points in this file.")
    return pc


def _turn(prj) -> np.ndarray:
    """How the main scan is turned (4x4): the other scans turn along."""
    t = getattr(prj.data, "turned", None)
    return np.eye(4) if t is None else np.asarray(t, float)


def _move(pc, by):
    by = np.asarray(by, float)
    if by.any():
        pc.points = pc.points + by


def _place(prj, row, pc):
    """File coordinates (near 0) -> the design's: the shift, then the main scan's turn."""
    _move(pc, row["shift"])
    pc.turned = None
    prj.scan_clouds[row["id"]] = pc
    follow_turn(prj)


def follow_turn(prj) -> bool:
    """The other scans turned as the main one is now (Turn the scan, its undo and redo). True when any moved."""
    if prj.points_data is None:
        return False
    want, moved = _turn(prj), False
    for pc in prj.scan_clouds.values():
        have = np.eye(4) if getattr(pc, "turned", None) is None else pc.turned
        if np.allclose(want, have, atol=1e-12):
            continue
        a = want @ np.linalg.inv(have)
        pc.points = pc.points @ a[:3, :3].T + a[:3, 3]
        pc.turned, moved = want.copy(), True
    return moved


def shift_for(prj, pc) -> np.ndarray:
    """What to add to a new scan's points so that it lies beside the main one as the two files say."""
    off = np.asarray(pc.offset, float)
    places = [np.asarray(prj.offset, float)]
    main = prj.points_data
    if main is None:
        return off - places[0]
    if not np.allclose(main.offset, places[0]):  # a file beside the main scan gave it its place on the map
        places.append(np.asarray(main.offset, float))
    back = np.linalg.inv(_turn(prj))
    m = main.points[::max(1, len(main.points) // 5000)]
    here = np.median(m, axis=0) @ back[:3, :3].T + back[:3, 3]
    there = np.median(pc.points[::max(1, len(pc.points) // 5000)], axis=0)
    return min((off - p for p in places), key=lambda s: float(np.linalg.norm((there + s - here)[:2])))


# ------------------------------------------------------------------------------------------------- what the user does
def add(prj, path, data=None) -> tuple:
    """(entry, warning text): the scan of file *path* beside the others. *data*: the file, read already."""
    path = Path(path).resolve()
    if any(Path(e["path"]) == path and e["id"] in prj.scan_clouds for e in prj.more_scans) or \
            (prj.source and Path(prj.source) == path and prj.points_data is not None):
        raise ValueError(f"{path.name} is in the design already.")
    pc = cloud_of(load_file(path) if data is None else data)
    here = prj.location.epsg if prj.location.is_set else None
    if pc.epsg and here and int(pc.epsg) != int(here):
        raise ValueError(f"{path.name} is in another coordinate system (EPSG:{pc.epsg}) than the design (EPSG:{here}), "
                         "so it would land in the wrong place. Save it in the design's system first.")
    note = ""
    main = prj.points_data
    if main is None and not prj.buildings and not prj.models and not prj.more_scans and not prj.location.is_set \
            and not np.any(prj.offset):
        prj.offset = np.asarray(pc.offset, float).copy()  # an empty design: the first scan gives the place
        if pc.epsg:
            prj.location = type(prj.location)(epsg=pc.epsg)
    shift = shift_for(prj, pc)
    if main is not None:
        back = np.linalg.inv(_turn(prj))
        here_xy = (np.array([*main.xy_middle(), 0.0]) @ back[:3, :3].T + back[:3, 3])[:2]
        far = float(np.linalg.norm(pc.xy_middle() + shift[:2] - here_xy))
        if far > FAR:
            note = (f"{path.name} is {far / 1000:,.0f} km from the main scan. Its file is probably in other coordinates.")
    row = {"id": _next_id(prj), "name": path.stem, "path": str(path), "visible": True, "color": None,
           "shift": [float(v) for v in shift]}
    if prj.data is None and not prj.source:  # no scan yet: this is the main one
        prj.scan_main = {"visible": True, "color": None, "shift": row["shift"]}
        _move(pc, shift)
        pc.offset = np.asarray(prj.offset, float).copy()
        prj.data, prj.source, prj._ground = pc, str(path), None
        prj.up_axis = prj.bin_layout = "auto"
        return dict(row, id=0), note
    prj.more_scans.append(row)
    _place(prj, row, pc)
    return row, note


def find_again(prj, sid, path, data=None) -> dict:
    """The file of a scan that was not found: *path* is where it is now."""
    row = entry(prj, sid)
    pc = cloud_of(load_file(path) if data is None else data)
    row["path"] = str(Path(path).resolve())
    _place(prj, row, pc)
    return row


def find_main(prj, path, data=None) -> None:
    """The main scan's file, when it was not found on opening: *path* is where it is now."""
    data = load_file(path) if data is None else data
    _move(cloud_of(data), prj.scan_main["shift"])
    prj.data, prj.source, prj._ground = data, str(Path(path).resolve()), None


def remove(prj, sid) -> dict:
    row = entry(prj, sid)
    prj.more_scans = [e for e in prj.more_scans if e["id"] != sid]
    prj.scan_clouds.pop(sid, None)
    return row


def make_main(prj, sid) -> dict:
    """Scan *sid* becomes the main one; the main one until now takes its place in the list."""
    from .loaders import OutlineFile

    row = entry(prj, sid)
    pc = prj.scan_clouds.get(sid)
    if pc is None:
        raise ValueError(f"The file of {row['name']} was not found, so it can't be the main scan.")
    if isinstance(prj.data, OutlineFile) or prj.mesh_data is not None:
        raise ValueError("The main file holds saved outlines or a mesh too, so it has to stay the main one.")
    old, at = prj.data, prj.more_scans.index(row)
    prj.scan_clouds.pop(sid)
    look = prj.scan_main
    if old is not None:
        back = {"id": _next_id(prj), "name": Path(prj.source).stem, "path": str(prj.source), "visible": look["visible"],
                "color": look["color"], "shift": list(look["shift"])}
        prj.more_scans[at] = back
        prj.scan_clouds[back["id"]] = old
    else:
        prj.more_scans.pop(at)
    prj.scan_main = {"visible": row["visible"], "color": row["color"], "shift": list(row["shift"])}
    pc.offset = np.asarray(prj.offset, float).copy()
    prj.data, prj.source, prj._ground = pc, row["path"], None
    prj.up_axis = prj.bin_layout = "auto"
    return row


def shown(prj) -> list:
    """[(key, name, PointCloud, colour)] of the scans that show: key 0 is the main one."""
    out = []
    if prj.points_data is not None and prj.scan_main["visible"]:
        out.append((0, Path(prj.source).stem if prj.source else "Scan", prj.points_data, prj.scan_main["color"]))
    return out + [(e["id"], e["name"], prj.scan_clouds[e["id"]], e["color"]) for e in prj.more_scans
                  if e["visible"] and e["id"] in prj.scan_clouds]
