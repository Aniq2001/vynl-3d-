"""Components with options: one fence, window or shelf that can be wider, higher, with more posts or another colour
from copy to copy. No Qt.

A component keeps its options and its rules (formulas, formulas.py) as text in ``ComponentDef.attributes``, so they go
with it into project files and the warehouse. The component as it was drawn stays as it is (the *original*). A copy
whose options are changed gets a definition of its own, made from the original by the rules; copies with the same
values share it. So everything else (drawing, export, undo, Explode) sees ordinary components.

spec = {"options": [{"name", "label", "kind", "value", "choices", "ask"}], "parts": {part key: {what: formula}}}
A part is a thing directly in the component: "b3" (building 3 of its content), "m2" (model), "g5" (group), or "all":
everything together. What a rule can set: RULES.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, replace

import numpy as np

from .formulas import Formula, FormulaError, is_name, number
from .groups import ComponentDef, content_signature

KINDS = {"length": "Length", "number": "Number", "choice": "Choice", "yesno": "Yes or no", "material": "Material",
         "text": "Text"}
RULES = {"size_x": "Length X", "size_y": "Length Y", "size_z": "Length Z", "x": "Place X", "y": "Place Y",
         "z": "Place Z", "copies": "Copies", "gap_x": "Spacing X", "gap_y": "Spacing Y", "gap_z": "Spacing Z",
         "material": "Material", "hidden": "Hidden"}
ALL = "all"  # the part key of everything together (its lengths only)
MAX_COPIES = 500  # of one part
MAX_THINGS = 5000  # in one copy of the component
MAX_OPTIONS = 60


@dataclass
class Part:
    key: str
    name: str  # as the user sees it
    word: str  # its name in formulas: "left_post"
    lo: np.ndarray  # its box in the component's axes
    hi: np.ndarray

    @property
    def size(self) -> np.ndarray:
        return self.hi - self.lo


# =========================================================================== the rules of a component
def spec_of(d) -> dict | None:
    """The options and rules of a component (None when it has none, or they can't be read)."""
    try:
        return checked(json.loads(d.attributes["options"])) if d is not None and "options" in d.attributes else None
    except (ValueError, TypeError, RecursionError):
        return None


def checked(spec) -> dict:
    """*spec* with only what is understood in it. ValueError in plain words when a name is wrong."""
    rows, seen = [], set()
    for o in (spec.get("options") or [])[:MAX_OPTIONS] if isinstance(spec, dict) else []:
        name = str(o.get("name", "")).strip().lower()
        if not is_name(name):
            raise ValueError(f'"{name}" can\'t be the name of an option: use letters, digits and _, and not the name '
                             "of a function or a unit.")
        if name in seen or name in RULES:
            raise ValueError(f'There are two things called "{name}".' if name in seen else
                             f'"{name}" already means something in the rules: choose another name.')
        seen.add(name)
        kind = o.get("kind") if o.get("kind") in KINDS else "number"
        value = o.get("value", "")
        choices = [str(c).strip()[:80] for c in o.get("choices") or [] if str(c).strip()][:50]
        rows.append({"name": name, "label": str(o.get("label") or name.replace("_", " ").capitalize())[:60],
                     "kind": kind, "value": value if isinstance(value, (int, float)) else str(value)[:500],
                     "choices": choices, "ask": bool(o.get("ask", True))})
    parts = {}
    for key, rules in (spec.get("parts") or {}).items() if isinstance(spec, dict) else ():
        if key != ALL and not re.fullmatch(r"[bmg]\d{1,9}", str(key)) or not isinstance(rules, dict):
            continue
        own = {w: str(f).strip()[:2000] for w, f in rules.items()
               if w in RULES and str(f).strip() and (key != ALL or w.startswith("size_"))}
        if own:
            parts[str(key)] = own
    return {"options": rows, "parts": parts}


def original_of(prj, d):
    """The component *d* was made from by its options (itself when it is an original); None when that is gone."""
    if d is None:
        return None
    want = d.attributes.get("options_of")
    if not want:
        return d
    return next((o for o in prj.definitions if o.attributes.get("options_id") == want and "options_of" not in o.attributes),
                None)


def values_of(d) -> dict:
    """What was filled in on a copy with this definition ({} for an original)."""
    try:
        v = json.loads(d.attributes.get("option_values", "{}"))
    except ValueError:
        return {}
    return {str(k): x for k, x in v.items() if isinstance(x, (int, float, str))} if isinstance(v, dict) else {}


def made_from(prj, original) -> list:
    """The definitions made from *original* by its options."""
    i = original.attributes.get("options_id")
    return [d for d in prj.definitions if i and d.attributes.get("options_of") == i]


# =========================================================================== its parts
def _corners(b) -> np.ndarray:
    c = np.asarray(b.polygon.exterior.coords)[:, :2]
    z = [b.base_z, b.roof_z if b.top_z is None else max(b.roof_z, b.top_z)]
    out = np.vstack([np.column_stack([c, np.full(len(c), h)]) for h in z])
    if b.solid is not None:
        out = np.vstack([out, b.solid.vertices])
    if getattr(b, "roof", None) is not None:
        out = np.vstack([out, b.roof.solid.vertices])
    return out


def _model_corners(m) -> np.ndarray:
    V = np.vstack([p.vertices for p in m.parts]) if m.parts else np.zeros((1, 3))
    if len(V) > 64:
        lo, hi = V.min(axis=0), V.max(axis=0)
        r = m.matrix[:3, :3]
        if np.count_nonzero(np.abs(r) > 1e-9) <= 3:  # along the axes: its box is enough
            V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return V @ m.matrix[:3, :3].T + m.matrix[:3, 3]


def _members(content: dict, key: str) -> tuple:
    """(building ids, model ids, group records) of a part; the records with everything inside them."""
    kind, i = key[0], int(key[1:])
    if kind != "g":
        return ([i], [], []) if kind == "b" else ([], [i], [])
    rows = [r for r in content.get("groups", []) if r["id"] == i]
    k = 0
    while k < len(rows):
        rows += [r for r in content["groups"] if r.get("parent") == rows[k]["id"]]
        k += 1
    return [x for r in rows for x in r.get("buildings", [])], [x for r in rows for x in r.get("models", [])], rows


def _box(prj, content, key, depth: int = 0) -> tuple | None:
    bids, mids, rows = _members(content, key)
    P = [_corners(b) for b in content.get("buildings", []) if b.id in bids]
    P += [_model_corners(m) for m in content.get("models", []) if m.id in mids]
    for r in rows:
        inner = prj.definition(r.get("definition", "")) if r.get("ref") else None
        if inner is not None and depth < 8:
            for k in part_keys(inner.content):
                b = _box(prj, inner.content, k, depth + 1)
                if b is not None:
                    c = np.array([[x, y, z] for x in (b[0][0], b[1][0]) for y in (b[0][1], b[1][1])
                                  for z in (b[0][2], b[1][2])])
                    m = np.asarray(r["matrix"], float)
                    P.append(c @ m[:3, :3].T + m[:3, 3])
    if not P:
        return None
    P = np.vstack(P)
    return P.min(axis=0), P.max(axis=0)


def part_keys(content: dict) -> list:
    return ([f"b{i}" for i in content.get("top_buildings", [])] + [f"m{i}" for i in content.get("top_models", [])]
            + [f"g{r['id']}" for r in content.get("groups", []) if r.get("parent") is None])


def parts_of(prj, d) -> list:
    """The things directly in a component, as Part; the first one is everything together."""
    c = d.content
    names = {f"b{b.id}": (getattr(b, "name", "") or "").strip() or f"Building {n}"
             for n, b in enumerate(c.get("buildings", []), 1)}
    names.update({f"m{m.id}": m.name or f"Model {m.id}" for m in c.get("models", [])})
    names.update({f"g{r['id']}": r.get("name") or r.get("definition") or "Group" for r in c.get("groups", [])})
    out, taken = [], {"whole"} | set(RULES)
    for key in part_keys(c):
        box = _box(prj, c, key)
        if box is None:
            continue
        # without the number at its end: copies number their things anew ("Post 4")
        stem = re.sub(r"[^a-z0-9_]+", "_", _stem(names.get(key, ""))).strip("_") or "part"
        stem = stem if is_name(stem[:36]) else f"part_{stem}"
        word, n = stem[:36], 2
        while word in taken:
            word, n = f"{stem[:33]}_{n}", n + 1
        taken.add(word)
        out.append(Part(key, names.get(key, "Part"), word, *box))
    if out:
        out.insert(0, Part(ALL, "Everything", "whole", np.min([p.lo for p in out], axis=0),
                           np.max([p.hi for p in out], axis=0)))
    return out


# =========================================================================== working it out
class Sheet:
    """The options and the rules of a component worked out for some values."""

    def __init__(self, parts, spec: dict, values: dict | None = None):
        self.parts = {p.word: p for p in parts}
        self.spec, self.values = spec, values or {}
        self.options = {o["name"]: o for o in spec["options"]}
        self._known: dict = {}
        self._busy: list = []
        self._read: dict = {}

    def _formula(self, text) -> Formula:
        got = self._read.get(text)
        if got is None:
            got = self._read[text] = Formula(text)
        return got

    def option(self, name: str):
        """An option's value: what was filled in, else its own value or formula."""
        o = self.options[name]
        v = self.values.get(name) if o["ask"] else None
        v = o["value"] if v is None or v == "" else v
        kind = o["kind"]
        if kind in ("choice", "material", "text"):
            s = str(v).strip()
            if s.startswith("="):
                v = self.work(s, f'the option "{o["label"]}"')
                s = v if isinstance(v, str) else f"{v:g}"
            return self._as_number(s) if kind == "choice" else s
        if isinstance(v, (int, float)):
            return float(v)
        if not str(v).strip():
            return 0.0
        v = self.work(v, f'the option "{o["label"]}"')
        return v if kind == "yesno" and isinstance(v, str) else number(v, f'"{o["label"]}"')

    @staticmethod
    def _as_number(s: str):
        """A choice that is a number or a length counts as one ("900 mm"), else it is a text."""
        try:
            return Formula(s).value() if re.match(r"^[-+.\d]", s) else s
        except FormulaError:
            return s

    def work(self, text, what: str, local: dict | None = None):
        """The answer of a formula; FormulaError says which one is wrong."""
        try:
            return self._formula(str(text)).value(lambda n: self.look(n, local))
        except FormulaError as e:
            said = str(e)
            raise FormulaError(said if said.startswith("In ") else f"In {what}: {said}.") from e

    def look(self, name: str, local=None):
        if local and name in local:
            return local[name]
        if name in self._known:
            return self._known[name]
        if name in self._busy:
            raise FormulaError(f'"{name}" depends on itself')
        if len(self._busy) > 100:
            raise FormulaError("too many values hang on each other")
        self._busy.append(name)
        try:
            if name in self.options:
                v = self.option(name)
            elif "." in name:
                word, what = name.split(".", 1)
                p = self.parts.get(word)
                if p is None or what not in RULES or what in ("material", "hidden"):
                    raise KeyError(name)
                v = self.rule(p, what, {"copy": 0.0})
            else:
                raise KeyError(name)
        finally:
            self._busy.pop()
        self._known[name] = v
        return v

    def rule(self, p: Part, what: str, local: dict | None = None):
        """What a rule gives for part *p* (as it was drawn when there is no rule)."""
        k = "xyz".find(what[-1]) if what[-2:-1] in ("", "_") else -1
        drawn = {"size_": p.size, "": p.lo, "gap_": np.zeros(3)}
        plain = float(drawn[what[:-1]][k]) if k >= 0 else {"copies": 1.0, "hidden": 0.0, "material": ""}[what]
        text = self.spec["parts"].get(p.key, {}).get(what)
        if not text:
            return plain
        # inside a part's own rules, size_x, x ... are the part as it was drawn
        own = {f"size_{a}": float(p.size[i]) for i, a in enumerate("xyz")}
        own.update({a: float(p.lo[i]) for i, a in enumerate("xyz")})
        what_said = f'"{RULES[what]}" of {p.name}'
        if what == "material" and not text.startswith("="):
            name = text.strip().strip('"')  # the name of a material, or of an option that holds one
            return self.look(name.lower()) if name.lower() in self.options else name
        v = self.work(text, what_said, {**own, **(local or {})})
        if what == "material":
            return v if isinstance(v, str) else f"{v:g}"
        return number(v, what_said)


def _scaled(p: Part, size, place) -> np.ndarray:
    """4x4: part *p* from where it was drawn to a box of *size* with its low corner at *place*."""
    s = np.where(p.size > 1e-9, np.asarray(size, float) / np.where(p.size > 1e-9, p.size, 1.0), 1.0)
    m = np.diag([*s, 1.0])
    m[:3, 3] = np.asarray(place, float) - p.lo * s
    return m


def results(prj, d, spec: dict, values: dict | None = None) -> list:
    """What the rules give: [(part, [4x4 of each copy], material name, hidden)], the parts with nothing to change
    too. FormulaError when a formula is wrong."""
    parts = parts_of(prj, d)
    sheet = Sheet(parts, spec, values)
    for o in spec["options"]:
        sheet.look(o["name"])
    out, things = [], 0
    for p in parts[1:]:
        n = int(round(sheet.rule(p, "copies")))
        if n > MAX_COPIES:
            raise FormulaError(f"{p.name} would have {n:,} copies: at most {MAX_COPIES} are possible.")
        hidden = bool(sheet.rule(p, "hidden", {"copy": 0.0, "copies": float(max(n, 0))})) or n < 1
        mats = []
        for k in range(n if not hidden else 0):
            local = {"copy": float(k), "copies": float(n)}
            size = [sheet.rule(p, f"size_{a}", local) for a in "xyz"]
            for a, want, drawn in zip("XYZ", size, p.size):
                if want <= 0 < drawn or not want < 1e5:
                    raise FormulaError(f"{p.name}: its length {a} would be {want:g} m. It must be more than 0.")
            place = [sheet.rule(p, a, local) + k * sheet.rule(p, f"gap_{a}", local) for a in "xyz"]
            if max(map(abs, place)) > 1e6:
                raise FormulaError(f"{p.name} would be too far away.")
            mats.append(_scaled(p, size, place))
        things += len(mats)
        if things > MAX_THINGS:
            raise FormulaError(f"That would make more than {MAX_THINGS:,} things.")
        out.append((p, mats, str(sheet.rule(p, "material", {"copy": 0.0, "copies": float(max(n, 0))})).strip(), hidden))
    if parts:
        whole = parts[0]
        rules = spec["parts"].get(ALL, {})
        size = [sheet.rule(whole, f"size_{a}") if f"size_{a}" in rules else whole.size[i] for i, a in enumerate("xyz")]
        if any(want <= 0 < drawn or not want < 1e5 for want, drawn in zip(size, whole.size)):
            raise FormulaError("Everything: a length must be more than 0.")
        m = _scaled(whole, size, whole.lo)
        if not np.allclose(m, np.eye(4)):
            out = [(p, [m @ k for k in mats], mat, hid) for p, mats, mat, hid in out]
    return out


def option_values(prj, d, spec, values=None) -> dict:
    """{option name: its value worked out}."""
    sheet = Sheet(parts_of(prj, d), spec, values)
    return {o["name"]: sheet.look(o["name"]) for o in spec["options"]}


# =========================================================================== making the copy's content
def _look(prj, name: str):
    """The material or colour called *name*: a SurfaceTexture."""
    from . import materials, ral_colours

    m = materials.find(prj, name)
    if m is not None:
        return m.texture(), m.rgb
    rgb = materials.rgb_of(name)
    if rgb is None:
        got = ral_colours.colour(name)
        rgb = got[1] if got is not None else None
    if rgb is None:
        raise FormulaError(f'There is no material or colour called "{name}" in the design.')
    return materials.SurfaceTexture(materials.colour_picture(rgb), 1.0, 1.0, name), rgb


def build(prj, d, spec: dict, values: dict | None = None) -> tuple:
    """(content, changed): the component's content with the rules worked out; *changed* is False when it is just as it
    was drawn. The project is not changed."""
    from .design_materials import painted
    from .project import ModelObject, _scale_of, _transform_building, _transform_sticker_frame

    c = d.content
    rows = results(prj, d, spec, values)
    if not any(mats for _p, mats, _m, _h in rows):
        raise FormulaError("With these values nothing of the component is left to see.")
    by_b, by_m = {b.id: b for b in c.get("buildings", [])}, {m.id: m for m in c.get("models", [])}
    out = {"top_buildings": [], "top_models": [], "buildings": [], "models": [], "stickers": [], "groups": [],
           "textures": {}, "face_textures": {}}
    ids = {"b": 0, "m": 0, "g": 0}
    looks, done, changed = {}, {}, False

    def new(kind):
        ids[kind] += 1
        return ids[kind]

    for p, mats, mat, _hidden in rows:
        changed |= len(mats) != 1 or bool(mat) or not np.allclose(mats[0], np.eye(4), atol=1e-7)
        if mat and mat not in looks:
            looks[mat] = _look(prj, mat)
        bids, mids, recs = _members(c, p.key)
        for a in mats:
            bmap, mmap, gmap = {}, {}, {}
            for i in bids:
                if i not in by_b:
                    continue
                bmap[i] = new("b")
                out["buildings"].append(replace(_transform_building(by_b[i], a), id=bmap[i]))
                if mat:
                    out["textures"][bmap[i]] = {k: looks[mat][0] for k in ("walls", "roof", "floor")}
                else:
                    for what in ("textures", "face_textures"):
                        if i in c.get(what, {}):
                            out[what][bmap[i]] = dict(c[what][i])
            for i in mids:
                if i not in by_m:
                    continue
                m = by_m[i]
                mmap[i] = new("m")
                parts = list(m.parts)
                if mat:
                    tex, rgb = looks[mat]
                    for k, q in enumerate(parts):
                        key = (id(q), mat)
                        if key not in done:
                            done[key] = painted(q, colour=rgb) if rgb is not None else \
                                painted(q, tex.image, (tex.tile_w, tex.tile_h))
                        parts[k] = done[key]
                out["models"].append(ModelObject(id=mmap[i], name=m.name, parts=parts, matrix=a @ m.matrix,
                                                 layer=m.layer, source=m.source, color=m.color))
            for r in recs:
                gmap[r["id"]] = new("g")
                out["groups"].append(dict(
                    r, id=gmap[r["id"]], parent=gmap.get(r.get("parent")), matrix=a @ np.asarray(r["matrix"], float),
                    buildings=[bmap[i] for i in r.get("buildings", []) if i in bmap],
                    models=[mmap[i] for i in r.get("models", []) if i in mmap]))
            s = _scale_of(a)
            for st in c.get("stickers", []):
                if st.building_id in bmap or st.model_id in mmap:
                    at, n = _transform_sticker_frame(a, st.center, st.normal)
                    out["stickers"].append(replace(st, center=at, normal=n, width=st.width * s, height=st.height * s,
                                                   building_id=bmap.get(st.building_id), model_id=mmap.get(st.model_id),
                                                   decal=None))
            out["top_buildings"] += [bmap[i] for i in bids if p.key[0] == "b" and i in bmap]
            out["top_models"] += [mmap[i] for i in mids if p.key[0] == "m" and i in mmap]
    return (out, True) if changed else (c, False)


# =========================================================================== in the project
def _token(prj) -> str:
    """A word of this very project object: content hashes are only worth comparing while it is open."""
    got = getattr(prj, "_options_token", None)
    if got is None:
        got = prj._options_token = uuid.uuid4().hex[:12]
    return got


def _mark(prj, original) -> str:
    return f"{_token(prj)}:{original.signature}"


def _made_mark(prj, original) -> str:
    """What a definition made from *original* was made for: its content and its rules."""
    rules = hashlib.sha1(original.attributes.get("options", "").encode("utf-8", "replace")).hexdigest()[:12]
    return f"{_mark(prj, original)}:{rules}"


def _stem(name) -> str:
    return re.sub(r"[ _]*\(?\d*\)?$", "", str(name or "").strip().lower())


def _traits(content: dict) -> dict:
    """{part key: what tells the part from others}: its shape, where it is, its name and its place in the list."""
    out, B, M = {}, {b.id: b for b in content.get("buildings", [])}, {m.id: m for m in content.get("models", [])}
    G = {r["id"]: r for r in content.get("groups", [])}
    for n, key in enumerate(part_keys(content)):
        i = int(key[1:])
        if key[0] == "b" and i in B:
            b = B[i]
            at = np.round([*b.polygon.centroid.coords[0], b.base_z], 3).tolist()
            out[key] = ((round(b.polygon.area, 3), round(b.roof_z - b.base_z, 3)), at, _stem(getattr(b, "name", "")), n)
        elif key[0] == "m" and i in M:
            m = M[i]
            out[key] = (tuple(id(p) for p in m.parts), np.round(m.matrix, 3).tolist(), _stem(m.name), n)
        elif key[0] == "g" and i in G:
            r = G[i]
            out[key] = ((len(r.get("models", [])), len(r.get("buildings", []))), np.round(r["matrix"], 3).tolist(),
                        _stem(r.get("definition") or r.get("name")), n)
    return out


def same_parts(old: dict, new: dict) -> dict:
    """{part key in content *old*: the key of the same part in *new*}. (An edit inside a copy numbers the parts anew:
    the rules have to find theirs again.)"""
    a, b = _traits(old), _traits(new)
    pairs = []
    for k, (shape, at, name, n) in a.items():
        for j, (shape2, at2, name2, n2) in b.items():
            if k[0] == j[0]:
                score = 3 * (shape == shape2) + 3 * (at == at2) + 2 * (name == name2)
                if score >= 2:
                    pairs.append((-score, abs(n - n2), n, n2, k, j))
    out, taken = {}, set()
    for _s, _d, _n, _m, k, j in sorted(pairs):
        if k not in out and j not in taken:
            out[k] = j
            taken.add(j)
    return out


def _seen(prj, d) -> None:
    """Remember the content its rules are written for."""
    got = prj.__dict__.setdefault("_options_seen", {})
    got[d.signature] = d.content
    while len(got) > 200:
        got.pop(next(iter(got)))


def _rekey(prj) -> None:
    """The rules of components that were edited since find their parts again."""
    for d in list(prj.definitions):
        if "options" not in d.attributes:
            continue
        was, now = d.attributes.get("options_for", ""), _mark(prj, d)
        if was != now:
            attrs = {**d.attributes, "options_for": now}
            old = prj.__dict__.get("_options_seen", {}).get(was.partition(":")[2]) if was.startswith(_token(prj)) else None
            spec = spec_of(d)
            if old is not None and spec is not None:
                to = {**same_parts(old, d.content), ALL: ALL}
                spec["parts"] = {to[k]: r for k, r in spec["parts"].items() if k in to}
                attrs["options"] = json.dumps(spec, ensure_ascii=False)
            _put(prj, replace(d, attributes=attrs))
        _seen(prj, d)


def _put(prj, d) -> None:
    """Definition *d* in place of the one with its name (never changed in place: undo keeps the old one)."""
    prj.definitions = [d if x.name == d.name else x for x in prj.definitions]


def _with_id(prj, d):
    """*d* with a mark of its own (Make Unique gives a copy of a component the same one)."""
    i = d.attributes.get("options_id")
    if i and next(o for o in prj.definitions if o.attributes.get("options_id") == i).name == d.name:
        return d
    d = replace(d, attributes={**d.attributes, "options_id": uuid.uuid4().hex[:12]})
    _put(prj, d)
    return d


def _clean(spec: dict, values: dict) -> dict:
    """Only the values that differ from what the options say anyway."""
    out = {}
    for o in spec["options"]:
        v = values.get(o["name"])
        if not o["ask"] or v is None or str(v).strip() == "" or str(v).strip() == str(o["value"]).strip():
            continue
        out[o["name"]] = v if isinstance(v, (int, float)) else str(v).strip()[:500]
    return out


def _short(spec: dict, values: dict) -> str:
    """"width 1.2, colour Red": the values in a few words."""
    rows = []
    for o in spec["options"]:
        if o["name"] in values:
            v = values[o["name"]]
            rows.append(f"{o['label'].lower()} {v:g}" if isinstance(v, (int, float)) else f"{o['label'].lower()} {v}")
    s = ", ".join(rows)
    return s if len(s) <= 40 else s[:37] + "..."


def _definition_for(prj, original, spec, values: dict):
    """The definition for these values: the original, one that is there, or a new one."""
    values = _clean(spec, values)
    for d in made_from(prj, original):
        if values_of(d) == values and d.attributes.get("made_from") == _made_mark(prj, original):
            return d
    content, changed = build(prj, original, spec, values)
    if not changed and not values:
        return original
    name = f"{original.name} ({_short(spec, values) or 'standard'})"
    attrs = {k: v for k, v in original.attributes.items() if k not in ("options", "options_id", "options_for")}
    attrs.update(options_of=original.attributes["options_id"], option_values=json.dumps(values, ensure_ascii=False),
                 made_from=_made_mark(prj, original))
    d = replace(original, name=prj.unique_definition_name(name), attributes=attrs, content=content,
                signature=content_signature(content))
    prj.definitions.append(d)
    return d


def _refill(prj, g, d) -> None:
    prj._clear_group(g)
    g.definition = d.name
    prj._unpack_into(g, d.content)


def _drop_unused(prj, original) -> None:
    used = prj.used_definitions()
    gone = {d.name for d in made_from(prj, original) if d.name not in used}
    prj.definitions = [d for d in prj.definitions if d.name not in gone]


def set_spec(prj, name: str, spec: dict) -> int:
    """Give component *name* these options and rules (one undo step; an empty spec takes them away). Its copies
    follow. Returns how many copies there are."""
    _rekey(prj)
    d = original_of(prj, prj._need_definition(name))
    if d is None:
        raise ValueError("The component this one was made from is no longer in the design.")
    spec = checked(spec)
    build(prj, d, spec, {})  # raises when a formula is wrong: nothing was changed yet
    copies = [(g, values_of(x)) for x in [d, *made_from(prj, d)] for g in prj.instances(x.name)]
    names = {o["name"] for o in spec["options"]}
    for _g, v in copies:
        build(prj, d, spec, {k: x for k, x in v.items() if k in names})
    copies = [(g.id, v) for g, v in copies]
    prj.checkpoint()
    d = _with_id(prj, d)
    attrs = {k: v for k, v in d.attributes.items() if k != "options"}
    if spec["options"] or spec["parts"]:
        attrs.update(options=json.dumps(spec, ensure_ascii=False), options_for=_mark(prj, d))
        _seen(prj, d)
    nd = replace(d, attributes=attrs)
    _put(prj, nd)
    for gid, v in copies:
        g = prj.group(gid)
        if g is not None:
            _refill(prj, g, _definition_for(prj, nd, spec, {k: x for k, x in v.items() if k in names}))
    _drop_unused(prj, nd)
    prj._after_group_change()
    return len(copies)


def set_values(prj, gids, values: dict) -> str:
    """Fill in the options of the component copies *gids* (one undo step). Returns their definition's name."""
    _rekey(prj)
    groups = [prj._need_group(g) for g in gids]
    if not groups:
        raise ValueError("Select a copy of a component first.")
    original = original_of(prj, prj.definition(groups[0].definition))
    spec = spec_of(original)
    if spec is None or any(original_of(prj, prj.definition(g.definition)) is not original for g in groups):
        raise ValueError("Select copies of one component that has options.")
    if any(prj.group(i) is not None and prj.group(i).locked for g in groups for i in prj.group_chain(g.id)):
        raise ValueError("It is locked: unlock it first.")
    build(prj, original, spec, _clean(spec, values))  # raises before anything changes
    prj.checkpoint()
    original = _with_id(prj, original)
    d = _definition_for(prj, original, spec, values)
    for g in [prj.group(g.id) for g in groups]:
        _refill(prj, g, d)
    _drop_unused(prj, original)
    prj._after_group_change()
    return d.name


def follow(prj) -> int:
    """After an edit of an original, the copies made from it are made again (part of that edit, no undo step of its
    own). Returns how many definitions changed."""
    _rekey(prj)
    done = 0
    for d in list(prj.definitions):
        if not d.attributes.get("options_of"):
            continue
        original = original_of(prj, d)
        spec = spec_of(original)
        if spec is None:
            continue
        was, now = d.attributes.get("made_from", ""), _made_mark(prj, original)
        if was == now:
            continue
        if not was.startswith(_token(prj) + ":"):  # from a file: it was right when it was saved
            _put(prj, replace(d, attributes={**d.attributes, "made_from": now}))
            continue
        try:
            content, _changed = build(prj, original, spec, values_of(d))
        except ValueError:
            continue  # the rules no longer fit what is drawn: the copy stays as it is
        nd = replace(d, content=content, signature=content_signature(content),
                     attributes={**d.attributes, "made_from": now})
        _put(prj, nd)
        for g in prj.instances(d.name):
            if prj.group(g.id) is not None:
                _refill(prj, g, nd)
        done += 1
    if done:
        prj._after_group_change()
    return done


def has_options(prj, d) -> bool:
    return spec_of(original_of(prj, d)) is not None


def is_made(d: ComponentDef) -> bool:
    return bool(d.attributes.get("options_of"))
