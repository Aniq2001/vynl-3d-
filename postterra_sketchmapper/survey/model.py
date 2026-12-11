"""Plain data model for survey items (no Qt): survey points, contours and long profiles.

The project keeps these as JSON-ready dicts under the top-level keys "survey_points", "contours" and
"profiles" (like "sheets"). The dataclasses here read and write those dicts. Reading is tolerant: bad entries
are skipped, and keys this copy does not know are kept in ``extra`` and written back unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SURVEY_LAYER = "Survey"


def _int(v, default=None):
    try:
        if isinstance(v, bool):
            raise TypeError
        f = float(v)
        if not math.isfinite(f) or f != int(f):
            raise ValueError
        return int(f)
    except (TypeError, ValueError):
        return default


def _float(v, default=None):
    try:
        if isinstance(v, bool):
            raise TypeError
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _row(r, n):
    """*r* as *n* finite floats, or None."""
    if not isinstance(r, (list, tuple)) or len(r) != n:
        return None
    vals = [_float(c) for c in r]
    return None if any(v is None for v in vals) else vals


def _rows(seq, n):
    """(array (k, n), index of each kept row) from a list of rows; bad rows dropped."""
    keep, idx = [], []
    if isinstance(seq, (list, tuple)):
        for i, r in enumerate(seq):
            v = _row(r, n)
            if v is not None:
                keep.append(v)
                idx.append(i)
    return np.asarray(keep, float).reshape(-1, n), idx


def _strs(seq) -> list:
    return [("" if s is None else str(s)) for s in seq] if isinstance(seq, (list, tuple)) else []


def _extra(d: dict, known) -> dict:
    return {k: v for k, v in d.items() if k not in known}


@dataclass
class SurveyPoints:
    id: int
    name: str
    ids: list
    xyz: np.ndarray  # (N, 3) design coordinates
    codes: list
    show_codes: bool = False
    layer: str = SURVEY_LAYER
    extra: dict = field(default_factory=dict)

    _KEYS = ("id", "name", "ids", "xyz", "codes", "show_codes", "layer")

    def to_dict(self) -> dict:
        d = dict(self.extra)
        d.update(id=int(self.id), name=str(self.name), ids=[str(s) for s in self.ids],
                 xyz=np.asarray(self.xyz, float).reshape(-1, 3).tolist(), codes=[str(s) for s in self.codes],
                 show_codes=bool(self.show_codes), layer=str(self.layer))
        return d

    @classmethod
    def from_dict(cls, d) -> SurveyPoints | None:
        if not isinstance(d, dict):
            return None
        pid = _int(d.get("id"))
        if pid is None:
            return None
        xyz, idx = _rows(d.get("xyz"), 3)
        ids, codes = _strs(d.get("ids")), _strs(d.get("codes"))
        ids = [ids[i] if i < len(ids) else str(i + 1) for i in idx]
        codes = [codes[i] if i < len(codes) else "" for i in idx]
        return cls(pid, str(d.get("name") or "Survey points"), ids, xyz, codes, d.get("show_codes") is True,
                   str(d.get("layer") or SURVEY_LAYER), _extra(d, cls._KEYS))


@dataclass
class Contours:
    id: int
    name: str
    terrain_id: int
    interval: float = 1.0
    index_every: int = 5
    lines: list = field(default_factory=list)  # [(level, pts (N, 3))]
    layer: str = SURVEY_LAYER
    extra: dict = field(default_factory=dict)

    _KEYS = ("id", "name", "terrain_id", "interval", "index_every", "lines", "layer")

    def to_dict(self) -> dict:
        d = dict(self.extra)
        d.update(id=int(self.id), name=str(self.name), terrain_id=int(self.terrain_id),
                 interval=float(self.interval), index_every=int(self.index_every),
                 lines=[[float(lv), np.asarray(p, float).reshape(-1, 3).tolist()] for lv, p in self.lines],
                 layer=str(self.layer))
        return d

    @classmethod
    def from_dict(cls, d) -> Contours | None:
        if not isinstance(d, dict):
            return None
        cid, tid = _int(d.get("id")), _int(d.get("terrain_id"))
        if cid is None or tid is None:
            return None
        lines = []
        raw = d.get("lines")
        for item in raw if isinstance(raw, (list, tuple)) else []:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            lv = _float(item[0])
            pts, _ = _rows(item[1], 3)
            if lv is not None and len(pts) >= 2:
                lines.append((lv, pts))
        interval = _float(d.get("interval"), 1.0)
        every = _int(d.get("index_every"), 5)
        return cls(cid, str(d.get("name") or "Contours"), tid, interval if interval > 0 else 1.0,
                   every if every >= 1 else 5, lines, str(d.get("layer") or SURVEY_LAYER), _extra(d, cls._KEYS))


@dataclass
class Profile:
    id: int
    name: str
    path: np.ndarray  # (N, 2) plan
    terrain_id: int | None = None
    exaggeration: int = 1
    extra: dict = field(default_factory=dict)

    _KEYS = ("id", "name", "path", "terrain_id", "exaggeration")

    def to_dict(self) -> dict:
        d = dict(self.extra)
        d.update(id=int(self.id), name=str(self.name), path=np.asarray(self.path, float).reshape(-1, 2).tolist(),
                 terrain_id=None if self.terrain_id is None else int(self.terrain_id),
                 exaggeration=int(self.exaggeration))
        return d

    @classmethod
    def from_dict(cls, d) -> Profile | None:
        if not isinstance(d, dict):
            return None
        pid = _int(d.get("id"))
        path, _ = _rows(d.get("path"), 2)
        if pid is None or len(path) < 2:
            return None
        ex = _int(d.get("exaggeration"), 1)
        return cls(pid, str(d.get("name") or "Profile"), path, _int(d.get("terrain_id")), ex if ex >= 1 else 1,
                   _extra(d, cls._KEYS))


def _from_dicts(cls, items) -> list:
    out = []
    for d in items if isinstance(items, (list, tuple)) else []:
        try:
            x = cls.from_dict(d)
        except (TypeError, ValueError, KeyError, AttributeError):  # one bad item never sinks the list
            x = None
        if x is not None:
            out.append(x)
    return out


def survey_points_from_dicts(items) -> list[SurveyPoints]:
    return _from_dicts(SurveyPoints, items)


def contours_from_dicts(items) -> list[Contours]:
    return _from_dicts(Contours, items)


def profiles_from_dicts(items) -> list[Profile]:
    return _from_dicts(Profile, items)


def survey_layer(prj):
    """The project's Survey layer, created (no undo step of its own) when missing."""
    lay = next((x for x in prj.layers if x.name.lower() == SURVEY_LAYER.lower()), None)
    if lay is None:
        from ..project import Layer

        lay = Layer(SURVEY_LAYER, prj._next_layer_color())
        prj.layers.append(lay)
    return lay
