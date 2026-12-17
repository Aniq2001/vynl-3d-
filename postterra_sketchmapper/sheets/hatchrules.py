"""Which hatch what is cut gets: by its material, its tag or its group (no Qt); and the patterns read from files.

Kept on every sheet of a project (as the title block is), in Sheet.extra["hatches"]::

    {"rules": [{"by": "material" | "tag" | "group" | "all", "of": the material's key, the tag's name or the group's number,
                "name": as it was called, "hatch": a name of hatches.NAMES or "pat:" and a pattern's name}],
     "patterns": {name: a pattern (patfile.py), with "size": 1.0}}

The first rule that fits counts. Only patterns that a rule or a view uses are kept. What has no rule looks as the view's
own option says.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import shapely

from . import hatches, patfile, settings

KEY = "hatches"
PAT = "pat:"
BY = {"material": "Material", "tag": "Tag", "group": "Group", "all": "Everything"}


@dataclass
class HatchSet:
    rules: list = field(default_factory=list)
    patterns: dict = field(default_factory=dict)

    @classmethod
    def of(cls, sheet) -> HatchSet:
        d = sheet.extra.get(KEY) if sheet is not None else None
        out = cls()
        if not isinstance(d, dict):
            return out
        for r in d.get("rules") if isinstance(d.get("rules"), list) else []:
            if isinstance(r, dict) and r.get("by") in BY and r.get("of") is not None and isinstance(r.get("hatch"), str):
                out.rules.append({"by": r["by"], "of": str(r["of"]), "name": str(r.get("name") or r["of"]),
                                  "hatch": r["hatch"]})
        for name, p in (d.get("patterns") if isinstance(d.get("patterns"), dict) else {}).items():
            got = patfile.clean(p)
            if got is not None:
                s = p.get("size")
                got["size"] = min(max(float(s), 0.01), 100.0) if settings.finite(s) else 1.0
                out.patterns[str(name)] = got
        return out

    def to_dict(self) -> dict:
        return {"rules": copy.deepcopy(self.rules), "patterns": copy.deepcopy(self.patterns)}

    def names(self) -> dict:
        """{what a rule or a view keeps: what the user reads} of every hatch there is."""
        return {**hatches.NAMES, **{PAT + n: f"{n} (from a file)" for n in self.patterns}}

    def add(self, pattern: dict, size: float = 1.0) -> str:
        """Take a pattern in; the hatch's name."""
        self.patterns[pattern["name"]] = {**copy.deepcopy(pattern), "size": float(size)}
        return PAT + pattern["name"]


def of_project(sheets) -> HatchSet:
    return next((HatchSet.of(s) for s in sheets if isinstance(s.extra.get(KEY), dict)), HatchSet())


def put(sheets, hs: HatchSet) -> None:
    """The same on every sheet, with only the patterns in use."""
    used = {r["hatch"] for r in hs.rules} | {str(v.options.get("hatch")) for s in sheets for v in s.views}
    keep = HatchSet(hs.rules, {n: p for n, p in hs.patterns.items() if PAT + n in used})
    for s in sheets:
        if keep.rules or keep.patterns:
            s.extra[KEY] = keep.to_dict()
        else:
            s.extra.pop(KEY, None)


def targets(prj) -> dict:
    """{"material" | "tag" | "group" | "all": [(of, name)]} to choose from in this design."""
    from .. import materials

    out = {"tag": [(lay.name, "Untagged" if lay.name == "0" else lay.name) for lay in getattr(prj, "layers", ()) or ()]}
    try:
        out["material"] = [(m.key, m.name) for m in materials.materials_in(prj) if m.used]
    except Exception:  # noqa: BLE001 - one odd material must not close the window
        out["material"] = []
    out["all"] = [("*", "Everything else")]
    out["group"] = [(str(g.id), prj.group_label(g.id)) for g in getattr(prj, "groups", ()) or ()]
    return out


# ---- drawing --------------------------------------------------------------------------------------------------------

def pattern_lines(name: str, polys):
    """The lines of a "pat:" hatch of the sheet being drawn; None when there is no such pattern."""
    hs = settings.current().hatches
    p = hs.patterns.get(name[len(PAT):]) if hs is not None and name.startswith(PAT) else None
    return None if p is None else patfile.lines(p, polys, p.get("size", 1.0))


class Finder:
    """Says which hatch an item, or which parts of it, has by the rules of the sheet being drawn."""

    def __init__(self, ctx):
        hs = settings.current().hatches
        self.ctx, self.rules = ctx, hs.rules if hs is not None else []
        self.prj = ctx.project
        self._mats = self._chains = None
        self._cuts: dict = {}

    def _materials(self) -> dict:
        if self._mats is None:
            from .. import materials

            self._mats = {m.key: m for m in materials.materials_in(self.prj)}
        return self._mats

    def _groups(self, key) -> set:
        if self._chains is None:
            self._chains = {}
            for g in self.prj.groups:
                chain = {str(i) for i in self.prj.group_chain(g.id)}
                for k, ids in (("b", g.buildings), ("m", g.models)):
                    self._chains.update({(k, int(i)): chain for i in ids})
        return self._chains.get(tuple(key), set())

    def _tag(self, item):
        if item.tag is not None:
            return str(item.tag)
        if item.key[0] == "x" and str(item.key[1]).startswith("rooms:"):
            ids = {int(i) for i in str(item.key[1])[6:].split(",") if i.strip().isdigit()}
            tags = {str(r.layer) for r in getattr(self.prj, "rooms", None) or [] if r.id in ids}
            return tags.pop() if len(tags) == 1 else None
        return None

    def parts(self, item) -> list:
        """[(hatch, polygons)] of what the rules say; polygons None: all of the item's cut. First come first."""
        out = []
        for r in self.rules:
            if r["by"] == "tag":
                hit = self._tag(item) == r["of"]
            elif r["by"] == "all":
                hit = True
            elif r["by"] == "group":
                hit = r["of"] in self._groups(item.key)
            else:
                hit = self._of_material(item, r["of"])
            if hit is True:
                out.append((r["hatch"], None))
                return out
            if hit:
                out.append((r["hatch"], hit))
        return out

    def _of_material(self, item, key: str):
        """True (all of it), the polygons cut of the parts that are, or False."""
        m = self._materials().get(key)
        if m is None or item.key[0] not in ("b", "m"):
            return False
        i = int(item.key[1])
        if item.key[0] == "b":
            return i in m.buildings
        model = next((x for x in self.prj.models if x.id == i), None)
        mine = set(m.models.get(i, ()))
        if not mine or model is None:
            return False
        if all(j in mine for j, p in enumerate(model.parts) if len(p.faces)):
            return True
        if (i, key) not in self._cuts:
            self._cuts[i, key] = self._cut_parts(item, model, mine)
        return self._cuts[i, key] or False

    def _cut_parts(self, item, model, mine) -> list:
        from . import section
        from .edges import feature_edges
        from .scene import GeomItem

        ctx, polys = self.ctx, []
        tris = []
        for j, (_n, v, f, *_rest) in enumerate(model.world_parts()):
            if j in mine and len(f):
                tris.append(np.asarray(v, float)[np.asarray(f, np.int64)])
        if not tris or ctx.clip is None:
            return []
        T = np.concatenate(tris)
        T = T[np.isfinite(T).all(axis=(1, 2))]
        V, F = T.reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)
        got = section.cut([GeomItem(item.key, item.name, T, feature_edges(V, F), 0.0)], ctx.clip[0], ctx.clip[1], ctx.proj)
        polys = [r.polygon for r in got.regions]
        return hatches.valid(polys)


def split(region, parts) -> tuple:
    """([(hatch, [polygons])], [what is left of the region])."""
    out, left = [], [region]
    for name, polys in parts:
        if polys is None:
            return [*out, (name, left)], []
        shape = shapely.union_all(polys)
        hit = hatches.valid([g.intersection(shape) for g in left])
        if hit:
            out.append((name, hit))
            left = hatches.valid([g.difference(shape) for g in left])
    return out, left
