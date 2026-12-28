"""Groups and components, the way SketchUp has them.

A group is a named set of buildings and models that is selected, moved, copied and deleted as one thing;
double-click it to edit inside it. A component is a group with a definition: every copy (instance) of it
shows the same content, so an edit inside one copy changes them all. The definition also says how it is
placed: what it glues to, whether it cuts an opening in the face it sits on, and whether it always turns to
face the camera. Groups and instances can hold other groups and instances.

The items stay in the project's own lists, in world coordinates. A Group only records its direct members,
its parent group and its axes (*matrix*). A definition keeps its content in its own axes
(ComponentDef.content, made by GroupOps._pack), so a copy can be placed even when no instance is left."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

from . import copy_rows, door_holes, group_tags, opening_fit, soft_look

GLUE_CHOICES = ("none", "any", "horizontal", "vertical", "sloped")
GLUE_LABELS = {"none": "None", "any": "Any", "horizontal": "Horizontal", "vertical": "Vertical", "sloped": "Sloped"}
MAX_DEPTH = 16  # components inside components, at most this deep
WALL_SNAP = 0.05  # metres: a selection this close to a wall counts as sitting on it


@dataclass
class ComponentDef:
    """What all copies of a component share."""

    name: str
    description: str = ""
    glue: str = "none"  # none / any / horizontal / vertical / sloped
    cut_opening: bool = False
    face_camera: bool = False  # always turn to face the camera (about its blue axis)
    shadows_face_sun: bool = True  # with face_camera: cast the shadow as if facing the sun
    attributes: dict = field(default_factory=dict)  # advanced attributes: price, size, url, type
    content: dict = field(default_factory=dict, repr=False)  # see GroupOps._pack
    signature: str = field(default="", repr=False)  # of the content, to tell when an edit changed it


@dataclass(eq=False)
class Group:
    """A group (definition == "") or one copy of a component."""

    id: int
    name: str = ""  # a group's name; for a component copy its own (instance) name, often empty
    definition: str = ""
    parent: int | None = None  # the group it is inside
    buildings: list = field(default_factory=list)  # direct members
    models: list = field(default_factory=list)
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))  # its axes, in world coordinates
    locked: bool = False
    tag: str = ""  # its tag (a layer's name): it hides and locks all in the group; "" is Untagged
    glue_axis: tuple = (0.0, 0.0, 1.0)  # in its own axes: the side that touches the face it is glued to

    def __post_init__(self):
        self.matrix = np.array(self.matrix, float).reshape(4, 4)
        self.glue_axis = tuple(float(c) for c in self.glue_axis)

    @property
    def is_component(self) -> bool:
        return bool(self.definition)

    def copy(self) -> "Group":
        return replace(self, buildings=list(self.buildings), models=list(self.models),
                       matrix=np.array(self.matrix, float))

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "definition": self.definition, "parent": self.parent,
                "buildings": list(self.buildings), "models": list(self.models),
                "matrix": np.asarray(self.matrix, float).tolist(), "locked": self.locked,
                "glue_axis": list(self.glue_axis), **({"tag": self.tag} if self.tag else {})}

    @classmethod
    def from_dict(cls, d) -> "Group":
        return cls(id=int(d["id"]), name=str(d.get("name", "")), definition=str(d.get("definition", "")),
                   parent=None if d.get("parent") is None else int(d["parent"]),
                   buildings=[int(i) for i in d.get("buildings", [])], models=[int(i) for i in d.get("models", [])],
                   matrix=np.asarray(d.get("matrix", np.eye(4)), float), locked=bool(d.get("locked", False)),
                   glue_axis=tuple(d.get("glue_axis", (0.0, 0.0, 1.0))), tag=str(d.get("tag") or ""))


def _r(a, digits=4) -> bytes:
    return np.round(np.asarray(a, float), digits).tobytes()


def content_signature(content: dict) -> str:
    """A short hash of a definition's content: equal content, equal hash (tiny rounding noise ignored)."""
    h = hashlib.sha1()
    for b in content.get("buildings", []):
        coords = [np.asarray(r.coords) for r in [b.polygon.exterior, *b.polygon.interiors]]
        h.update(repr((b.id, b.name, b.layer, round(b.base_z, 4), round(b.roof_z, 4),
                       None if b.top_z is None else round(b.top_z, 4))).encode())
        for c in coords:
            h.update(_r(c))
        if b.solid is not None:
            h.update(_r(b.solid.vertices))
            h.update(repr(b.solid.faces).encode())
        if b.exploded:
            h.update(b"exploded")
        if getattr(b, "roof", None) is not None:  # its roof piece (roofs.py): settings and faces
            h.update(repr(sorted(b.roof.spec.to_dict().items())).encode())
            h.update(_r(b.roof.solid.vertices))
            h.update(repr(b.roof.solid.faces).encode())
    for m in content.get("models", []):
        h.update(repr((m.id, m.name, m.layer, m.color, tuple(id(p) for p in m.parts))).encode())
        h.update(_r(m.matrix))
    for st in content.get("stickers", []):
        h.update(repr((st.name, st.building_id, st.model_id, id(st.image), round(st.width, 4), round(st.height, 4),
                       round(st.rotation, 3), round(st.opacity, 3), st.wrap, st.two_sided)).encode())
        h.update(_r(st.center))
        h.update(_r(st.normal))
    for bid, d in sorted(content.get("textures", {}).items()):
        h.update(repr((bid, sorted((k, id(t)) for k, t in d.items()))).encode())
    for bid, d in sorted(content.get("face_textures", {}).items()):
        h.update(repr(("face", bid, sorted((k, id(t)) for k, t in d.items()))).encode())
    for g in content.get("groups", []):
        h.update(repr({k: v for k, v in g.items() if k != "matrix"}).encode())
        h.update(_r(g["matrix"]))
    if content.get("soft"):  # softened edges of its own (soft_look.py)
        h.update(repr(sorted((k, sorted(v.items())) for k, v in content["soft"].items())).encode())
    h.update(repr((content.get("top_buildings"), content.get("top_models"))).encode())
    return h.hexdigest()[:16]


def _upright(a: np.ndarray) -> bool:
    """Keeps walls vertical: Z only scaled, nothing tilted."""
    a = np.asarray(a, float)
    return bool(np.allclose(a[2, :2], 0, atol=1e-9) and np.allclose(a[:2, 2], 0, atol=1e-9))


class GroupOps:
    """Mixed into Project: everything about groups and component definitions."""

    groups: list
    definitions: list

    # ------------------------------------------------------------------ looking things up
    def group(self, gid) -> Group | None:
        if gid is None:
            return None
        return next((g for g in self.groups if g.id == int(gid)), None)

    def _need_group(self, gid) -> Group:
        g = self.group(gid)
        if g is None:
            raise ValueError(f"There is no group #{gid}.")
        return g

    def definition(self, name) -> ComponentDef | None:
        return next((d for d in self.definitions if d.name == name), None)

    def _need_definition(self, name) -> ComponentDef:
        d = self.definition(name)
        if d is None:
            raise ValueError(f"There is no component called '{name}'.")
        return d

    def children(self, gid) -> list:
        """Groups directly inside *gid* (None: the top-level groups)."""
        return [g for g in self.groups if g.parent == gid]

    def subtree(self, gid) -> list:
        """The group and every group inside it, outer ones first."""
        g = self.group(gid)
        if g is None:
            return []
        out, i = [g], 0
        while i < len(out):
            out += self.children(out[i].id)
            i += 1
        return out

    def group_items(self, gid) -> tuple:
        """(building ids, model ids) of everything inside the group, nested groups included."""
        bids, mids = set(), set()
        for g in self.subtree(gid):
            bids.update(g.buildings)
            mids.update(g.models)
        return bids, mids

    def _owner_maps(self) -> tuple:
        """{building id: group id}, {model id: group id} for items that are directly in a group."""
        ob, om = {}, {}
        for g in self.groups:
            for i in g.buildings:
                ob[i] = g.id
            for i in g.models:
                om[i] = g.id
        return ob, om

    def owner_of(self, kind: str, iid) -> int | None:
        """The group an item ("building" or "model") is directly in, or None."""
        ob, om = self._owner_maps()
        return (ob if kind == "building" else om).get(int(iid))

    def group_chain(self, gid) -> list:
        """[gid, its parent, ..., the outermost group]."""
        out = []
        g = self.group(gid)
        while g is not None and g.id not in out:
            out.append(g.id)
            g = self.group(g.parent)
        return out

    def item_chain(self, kind: str, iid) -> list:
        """The groups an item is inside, innermost first."""
        return self.group_chain(self.owner_of(kind, iid))

    def is_inside(self, kind: str, iid, context) -> bool:
        """Is the item inside the open group *context* (None: always)?"""
        return context is None or int(context) in self.item_chain(kind, iid)

    def pick_target(self, kind: str, iid, context=None) -> int | None:
        """What a click on an item selects while *context* is open (None: no group open): the group directly
        inside the context that holds it, or None for the item itself (also for an item outside the context)."""
        chain = self.item_chain(kind, iid)
        if not chain:
            return None
        if context is None:
            return chain[-1]
        if int(context) not in chain:
            return None
        k = chain.index(int(context))
        return chain[k - 1] if k > 0 else None

    def groups_within(self, bids, mids, picked=None) -> list:
        """Ids of the groups all of whose (non-empty) contents are among the items, outer ones first. *picked*: those of
        *mids* that were chosen themselves. The others only go along: a group with something chosen in it is not chosen
        as a whole because of them (a house alone with its doors in an open group). What was made on a building is a
        part of that."""
        bids, mids = set(bids or ()), set(mids or ())
        if picked is not None:
            picked = set(picked) | {m for m, b in self.attached.items() if b in bids}
        out = []
        for g in self.groups:
            gb, gm = self.group_items(g.id)
            if (gb or gm) and gb <= bids and gm <= mids and (
                    picked is None or gm <= picked or not (gb or gm & picked)):
                out.append(g.id)
        depth = {gid: len(self.group_chain(gid)) for gid in out}
        return sorted(out, key=lambda gid: depth[gid])

    def selected_groups(self, bids, mids, context=None) -> list:
        """The groups directly inside *context* whose whole contents are selected."""
        return [gid for gid in self.groups_within(bids, mids) if self.group(gid).parent == context]

    def instances(self, name) -> list:
        return [g for g in self.groups if g.definition == name]

    def group_label(self, gid) -> str:
        g = self.group(gid)
        if g is None:
            return ""
        if g.is_component:
            return f"{g.name} <{g.definition}>" if g.name else f"<{g.definition}>"
        return g.name or "Group"

    def group_bounds(self, gid) -> tuple | None:
        bids, mids = self.group_items(gid)
        return self._items_bounds(bids, mids)

    def _items_bounds(self, bids, mids) -> tuple | None:
        lo, hi = [], []
        for b in self.buildings:
            if b.id in bids:
                x0, y0, x1, y1 = b.polygon.bounds
                lo.append([x0, y0, b.base_z])
                hi.append([x1, y1, max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z)])
        for m in self.models:
            if m.id in mids:
                a, b = m.bounds()
                lo.append(a)
                hi.append(b)
        if not lo:
            return None
        return np.min(lo, axis=0), np.max(hi, axis=0)

    def _items_points(self, bids, mids, cap: int = 20000) -> np.ndarray:
        """Corner points of the items (building rings at base and roof, model vertices, thinned out)."""
        pts = []
        for b in self.buildings:
            if b.id in bids:
                if getattr(b, "roof", None) is not None:  # its roof piece (roofs.py), eaves and all
                    pts.append(np.asarray(b.roof.solid.vertices, float))
                if b.solid is not None:
                    pts.append(np.asarray(b.solid.vertices, float))
                    continue
                xy = np.vstack([np.asarray(r.coords)[:, :2] for r in [b.polygon.exterior, *b.polygon.interiors]])
                for z in (b.base_z, b.roof_z if b.top_z is None else b.top_z):
                    pts.append(np.column_stack([xy, np.full(len(xy), z)]))
        for m in self.models:
            if m.id in mids:
                for p in m.parts:
                    v = np.asarray(p.vertices, float)
                    if len(v) > cap:
                        v = v[:: int(np.ceil(len(v) / cap))]
                    if len(v):
                        pts.append(m._to_world(v))
        return np.vstack(pts) if pts else np.zeros((0, 3))

    def locked_group_items(self) -> tuple:
        """(building ids, model ids) inside locked groups."""
        bids, mids = set(), set()
        for g in self.groups:
            if g.locked:
                b, m = self.group_items(g.id)
                bids |= b
                mids |= m
        return bids, mids

    # ------------------------------------------------------------------ names
    def _next_group_id(self) -> int:
        return max((g.id for g in self.groups), default=0) + 1

    def next_group_name(self) -> str:
        """"Group#1", "Group#2", ... the first one not in use."""
        taken = {g.name for g in self.groups}
        k = 1
        while f"Group#{k}" in taken:
            k += 1
        return f"Group#{k}"

    def next_component_name(self) -> str:
        k = 1
        while self.definition(f"Component#{k}") is not None:
            k += 1
        return f"Component#{k}"

    def unique_definition_name(self, base: str) -> str:
        """*base* if free, else "base#1", "base#2", ... (as SketchUp numbers copies of a name)."""
        base = str(base).strip() or "Component"
        if self.definition(base) is None:
            return base
        stem = base.rsplit("#", 1)[0] if "#" in base and base.rsplit("#", 1)[1].isdigit() else base
        k = 1
        while self.definition(f"{stem}#{k}") is not None:
            k += 1
        return f"{stem}#{k}"

    # ------------------------------------------------------------------ making groups and components
    def _picked(self, bids, mids, context) -> tuple:
        """What of the selection goes into a new group inside *context*: (loose buildings, loose models,
        child groups). Items outside the context, or in a group only partly selected, are left where they are."""
        if context is not None:
            self._need_group(context)
        bids = {int(i) for i in (bids or ())} & {b.id for b in self.buildings}
        mids = {int(i) for i in (mids or ())} & {m.id for m in self.models}
        whole = [self.group(gid) for gid in self.selected_groups(bids, mids, context)]
        covered_b, covered_m = set(), set()
        for g in whole:
            b, m = self.group_items(g.id)
            covered_b |= b
            covered_m |= m
        ob, om = self._owner_maps()
        loose_b = [b.id for b in self.buildings if b.id in bids - covered_b and ob.get(b.id) == context]
        loose_m = [m.id for m in self.models if m.id in mids - covered_m and om.get(m.id) == context]
        if not loose_b and not loose_m and not whole:
            raise ValueError("Select buildings, models or groups first." if context is None else
                             "Select something inside the group you are editing.")
        return loose_b, loose_m, whole

    def default_axes(self, bids, mids) -> np.ndarray:
        """Axes along X, Y and Z with the origin at the lowest corner of the items' box."""
        bounds = self._items_bounds(set(bids), set(mids))
        a = np.eye(4)
        if bounds is not None:
            a[:3, 3] = bounds[0]
        return a

    def _new_group(self, bids, mids, context, **fields) -> Group:
        loose_b, loose_m, whole = self._picked(bids, mids, context)
        all_b, all_m = set(loose_b), set(loose_m)
        for g in whole:
            b, m = self.group_items(g.id)
            all_b |= b
            all_m |= m
        axes = fields.pop("axes", None)
        g = Group(id=self._next_group_id(), parent=context, buildings=loose_b, models=loose_m,
                  matrix=self.default_axes(all_b, all_m) if axes is None else axes, **fields)
        outer = self.group(context)
        if outer is not None:
            outer.buildings = [i for i in outer.buildings if i not in set(loose_b)]
            outer.models = [i for i in outer.models if i not in set(loose_m)]
        for child in whole:
            child.parent = g.id
        self.groups.append(g)
        return g

    def make_group(self, bids, mids, name: str = "", context=None) -> Group:
        """Group the selected items (and whole groups) inside *context* (one undo step)."""
        self._picked(bids, mids, context)  # may raise: nothing changed
        self.checkpoint()
        return self._new_group(bids, mids, context, name=str(name).strip() or self.next_group_name())

    def make_component(self, bids, mids, name: str = "", description: str = "", glue: str = "none",
                       cut_opening: bool = False, face_camera: bool = False, shadows_face_sun: bool = True,
                       axes=None, replace_selection: bool = True, context=None) -> tuple:
        """Make a component definition from the selection (one undo step). With *replace_selection* the
        selection becomes its first copy, else it stays as it was and the component is only in the list.
        Returns (definition, the new copy or None)."""
        glue = str(glue).lower()
        if glue not in GLUE_CHOICES:
            raise ValueError(f"Glue to must be one of: {', '.join(GLUE_CHOICES)}.")
        self._picked(bids, mids, context)
        name = str(name).strip() or self.next_component_name()
        glue_axis = (0.0, 0.0, 1.0)
        if axes is None and glue in ("vertical", "any", "sloped"):
            found = self.wall_axes(bids, mids)
            if found is not None:
                axes, glue_axis = found, (0.0, -1.0, 0.0)
        elif axes is not None and glue == "vertical":
            glue_axis = (0.0, -1.0, 0.0)
        if axes is not None and not _upright(axes):
            raise ValueError("Component axes must keep the blue axis pointing up.")
        self.checkpoint()
        d = ComponentDef(name=self.unique_definition_name(name), description=str(description).strip(), glue=glue,
                         cut_opening=bool(cut_opening), face_camera=bool(face_camera),
                         shadows_face_sun=bool(shadows_face_sun))
        self.definitions.append(d)
        g = self._new_group(bids, mids, context, definition=d.name, axes=axes, glue_axis=glue_axis)
        d.content = self._pack(g.id)
        d.signature = content_signature(d.content)
        if not replace_selection:
            self._explode(g)
            g = None
        self._after_group_change()
        return d, g

    def wall_axes(self, bids, mids) -> np.ndarray | None:
        """Axes for a component that sits on a wall: origin on the wall at the selection's lower-left end, red
        along the wall, green into it (so the component's -green side faces out). None when the selection
        does not touch a wall of another building."""
        bids, mids = set(bids or ()), set(mids or ())
        pts = self._items_points(bids, mids)
        if len(pts) < 3:
            return None
        best, best_n = None, 2
        for b in self.buildings:
            if b.id in bids:
                continue
            z0, z1 = b.base_z, (b.roof_z if b.top_z is None else b.top_z)
            for ring in [b.polygon.exterior, *b.polygon.interiors]:
                c = np.asarray(ring.coords)[:, :2]
                for p, q in zip(c[:-1], c[1:]):
                    d = q - p
                    length = float(np.hypot(*d))
                    if length < 1e-6:
                        continue
                    d = d / length
                    n = np.array([d[1], -d[0]])  # outward for a counter-clockwise outer ring
                    rel = pts[:, :2] - p
                    off = rel @ n
                    along = rel @ d
                    on = ((np.abs(off) <= WALL_SNAP) & (along >= -WALL_SNAP) & (along <= length + WALL_SNAP)
                          & (pts[:, 2] >= z0 - WALL_SNAP) & (pts[:, 2] <= z1 + WALL_SNAP))
                    k = int(on.sum())
                    if k > best_n:
                        best_n, best = k, (p, d, n, along)
        if best is None:
            return None
        p, d, n, along = best
        a = np.eye(4)
        a[:2, 0] = d  # red along the wall
        a[:2, 1] = -n  # green into the wall
        origin = p + d * float(along.min())
        a[:3, 3] = (origin[0], origin[1], float(pts[:, 2].min()))
        return a

    def _explode(self, g: Group) -> tuple:
        parent = self.group(g.parent)
        group_tags.hand_down(self, g)
        kids = self.children(g.id)
        for c in kids:
            c.parent = g.parent
        if parent is not None:
            parent.buildings += [i for i in g.buildings if i not in parent.buildings]
            parent.models += [i for i in g.models if i not in parent.models]
        self.groups = [x for x in self.groups if x is not g]
        return list(g.buildings), list(g.models), [c.id for c in kids]

    def explode(self, gid) -> tuple:
        """Take a group or component copy apart (one undo step): its contents stay where they are, in the group
        it was in. Returns (building ids, model ids, group ids) that were directly inside it."""
        g = self._need_group(gid)
        if g.locked:
            raise ValueError(f"'{self.group_label(g.id)}' is locked: unlock it first.")
        self.checkpoint()
        out = self._explode(g)
        self._after_group_change()
        return out

    def merge_items(self, bids, mids, name: str = "", context=None) -> tuple:
        """Merge the selection into one thing (one undo step), like ArcGIS's Merge or Blender's Join.

        The groups and component copies wholly selected are taken apart, all the way down; their models and the
        selected models become ONE model, with a part for each picture and each plain colour (so 54 one-part
        models draw as a handful of parts). A model's paint stays its colour. Stickers on them move to the new
        model. When buildings are among them, the buildings and that model go into one group, so the Scene list
        shows one row. Returns (the merged model or None, the group or None)."""
        loose_b, loose_m, whole = self._picked(bids, mids, context)  # raises when nothing usable is selected
        all_b, all_m = set(loose_b), set(loose_m)
        for g in whole:
            b, m = self.group_items(g.id)
            all_b |= b
            all_m |= m
        if len(all_b) + len(all_m) < 2:
            raise ValueError("Select two or more things to merge (or a group with several models in it).")
        if any(s.locked for g in whole for s in self.subtree(g.id)):
            raise ValueError("Something selected is locked: unlock it first.")
        lb, lm = self.locked_items()
        if (all_b & lb) or (all_m & lm):
            raise ValueError("Something selected is on a locked layer: unlock the layer first.")
        label = str(name).strip() or self._merge_name(whole, all_m)
        self.checkpoint()
        for g in whole:  # outer groups first: everything ends up in the open group (context) or loose
            for s in self.subtree(g.id):
                self._explode(s)
        model = None
        models = [m for m in self.models if m.id in all_m]
        if len(models) >= 2:
            model = self._joined_model(models, label)
            ids = {m.id for m in models}
            at = self.models.index(models[0])
            self.models = [m for m in self.models if m.id not in ids]
            model.name = self._unique_model_name(label)  # its own name once the merged ones are gone
            self.models.insert(min(at, len(self.models)), model)
            owner = self.group(context)
            if owner is not None:
                owner.models = [i for i in owner.models if i not in ids] + [model.id]
            self.stickers = [replace(st, model_id=model.id) if st.model_id in ids else st for st in self.stickers]
            all_m = {model.id}
        group = None
        if all_b:  # buildings stay buildings: they and the model become one group
            group = self._new_group(sorted(all_b), sorted(all_m), context, name=label)
        self._after_group_change()
        return model, group

    def _merge_name(self, whole, mids) -> str:
        """A name for merged things: the component they are copies of, else the first group's, else the first
        model's."""
        defs = {g.definition for g in whole}
        if len(defs) == 1 and "" not in defs:
            return next(iter(defs))
        named = [g for g in whole if not g.is_component and g.name]
        if named:
            return named[0].name
        if whole and whole[0].is_component:
            return whole[0].definition
        first = next((m for m in self.models if m.id in mids), None)
        return first.name if first is not None else "Merged"

    def _joined_model(self, models, name):
        """One model holding *models* as they stand: world positions kept, its axes at the middle of their base;
        parts with the same picture (and colour) or the same plain colour are joined into one part."""
        from .loaders import MeshPart
        from .project import ModelObject, _translation

        lo = np.min([m.bounds()[0] for m in models], axis=0)
        hi = np.max([m.bounds()[1] for m in models], axis=0)
        base = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]])
        buckets, order = {}, []
        for m in models:
            for _n, v, f, uv, image, color in m.world_parts():  # faces already turned round for mirrored models
                if m.color is not None:  # painted: the paint is what shows
                    uv, image, color = None, None, tuple(int(c) for c in m.color[:3])
                if image is None or uv is None:
                    uv, image = None, None
                color = None if color is None else tuple(int(c) for c in color[:3])
                key = ("picture", id(image), color) if image is not None else ("colour", color)
                b = buckets.get(key)
                if b is None:
                    b = buckets[key] = {"v": [], "f": [], "uv": [], "n": 0, "image": image, "color": color}
                    order.append(key)
                b["v"].append(np.asarray(v, float) - base)
                b["f"].append(np.asarray(f, np.int64) + b["n"])
                if image is not None:
                    b["uv"].append(np.asarray(uv, float))
                b["n"] += len(v)
        parts = []
        for k, key in enumerate(order):
            b = buckets[key]
            parts.append(MeshPart(vertices=np.vstack(b["v"]), faces=np.vstack(b["f"]).astype(np.int64),
                                  uv=np.vstack(b["uv"]) if b["image"] is not None else None, image=b["image"],
                                  color=b["color"], name=name if len(order) == 1 else f"{name} {k + 1}"))
        sources = {m.source for m in models}
        return ModelObject(id=self._next_model_id(), name=name, parts=parts, matrix=_translation(*base),
                           layer=models[0].layer, source=sources.pop() if len(sources) == 1 else "")

    def make_unique(self, gid) -> ComponentDef:
        """Give this copy its own definition (one undo step), so editing it leaves the other copies alone."""
        g = self._need_group(gid)
        if not g.is_component:
            raise ValueError("Make Unique is for component copies; a group is already on its own.")
        d = self._need_definition(g.definition)
        if len(self.instances(d.name)) < 2:
            return d
        self.checkpoint()
        nd = replace(d, name=self.unique_definition_name(d.name))
        g.definition = nd.name
        nd.content = self._pack(g.id)
        nd.signature = content_signature(nd.content)
        self.definitions.append(nd)
        return nd

    def rename_group(self, gid, name: str):
        """A group's name, or a component copy's own (instance) name."""
        g = self._need_group(gid)
        self.checkpoint()
        g.name = str(name).strip()

    def set_group_locked(self, gid, locked: bool = True):
        g = self._need_group(gid)
        self.checkpoint()
        g.locked = bool(locked)

    # ------------------------------------------------------------------ reparenting (Outliner drag-and-drop)
    def can_reparent(self, kind: str, item_id: int, target_gid: int | None = None) -> tuple[bool, str]:
        """Validate moving a building, model, group or component into *target_gid* (None: top level).
        Returns ``(allowed, reason)`` where ``reason == "noop"`` indicates the item is already at *target_gid*."""
        k = str(kind or "").lower()
        iid = int(item_id)
        tgt = None if target_gid is None else int(target_gid)
        target_group = None
        if tgt is not None:
            target_group = self.group(tgt)
            if target_group is None:
                return False, f"There is no target group #{tgt}."
            if target_group.locked:
                return False, f"'{self.group_label(tgt)}' is locked: unlock it first."

        if k in ("group", "component"):
            g = self.group(iid)
            if g is None:
                return False, f"There is no group #{iid}."
            if g.locked:
                return False, f"'{self.group_label(iid)}' is locked: unlock it first."
            old_parent = self.group(g.parent)
            if old_parent is not None and old_parent.locked:
                return False, f"'{self.group_label(old_parent.id)}' is locked: unlock it first."
            if tgt == g.id:
                return False, "Cannot move a group into itself."
            if tgt is not None:
                subtree_ids = {x.id for x in self.subtree(g.id)}
                if tgt in subtree_ids:
                    return False, "Cannot move a group into its own descendant."
                inner_defs = {x.definition for x in self.subtree(g.id) if x.definition}
                if inner_defs & self._definitions_around(tgt):
                    return False, "Cannot place a component inside a copy of itself."
            if g.parent == tgt:
                return False, "noop"
            return True, ""

        if k == "building":
            if self.building(iid) is None:
                return False, f"There is no building #{iid}."
            cur = self.owner_of("building", iid)
            cur_g = self.group(cur)
            if cur_g is not None and cur_g.locked:
                return False, f"'{self.group_label(cur_g.id)}' is locked: unlock it first."
            if cur == tgt:
                return False, "noop"
            return True, ""

        if k == "model":
            if self.model(iid) is None:
                return False, f"There is no model #{iid}."
            cur = self.owner_of("model", iid)
            cur_g = self.group(cur)
            if cur_g is not None and cur_g.locked:
                return False, f"'{self.group_label(cur_g.id)}' is locked: unlock it first."
            if cur == tgt:
                return False, "noop"
            return True, ""

        return False, f"Unsupported Outliner item kind: {kind!r}."

    def _reparent_single(self, kind: str, item_id: int, target_gid: int | None) -> list[int]:
        """Move one validated item without checkpointing; returns parent group ids whose chains may need sync."""
        k = str(kind or "").lower()
        iid = int(item_id)
        tgt = None if target_gid is None else int(target_gid)
        affected: list[int] = []
        if tgt is not None:
            affected.extend(self.group_chain(tgt))
        if k in ("group", "component"):
            g = self._need_group(iid)
            if g.parent is not None:
                affected.extend(self.group_chain(g.parent))
            g.parent = tgt
        elif k == "building":
            cur = self.owner_of("building", iid)
            if cur is not None:
                affected.extend(self.group_chain(cur))
                cg = self.group(cur)
                if cg is not None:
                    cg.buildings = [i for i in cg.buildings if i != iid]
            if tgt is not None:
                tg = self._need_group(tgt)
                if iid not in tg.buildings:
                    tg.buildings.append(iid)
        elif k == "model":
            cur = self.owner_of("model", iid)
            if cur is not None:
                affected.extend(self.group_chain(cur))
                cg = self.group(cur)
                if cg is not None:
                    cg.models = [i for i in cg.models if i != iid]
            if tgt is not None:
                tg = self._need_group(tgt)
                if iid not in tg.models:
                    tg.models.append(iid)
        return affected

    def reparent_item(self, kind: str, item_id: int, target_gid: int | None = None, *, checkpoint: bool = True) -> bool:
        """Move a single building, model, group or component into *target_gid* (None: top level), one undo step.
        Returns True if moved, False if already in *target_gid*; raises ValueError on cycles or invalid moves."""
        return self.reparent_items([(kind, item_id)], target_gid, checkpoint=checkpoint) > 0

    def reparent_items(self, items, target_gid: int | None = None, *, checkpoint: bool = True) -> int:
        """Move one or more ``(kind, id)`` items into *target_gid* (None: top level) in a single atomic undo step.
        Prunes redundant descendants when an ancestor group is also moved. Raises ValueError on invalid cycles."""
        if isinstance(items, tuple) and len(items) == 2 and isinstance(items[0], str):
            items = [items]
        normalized: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        for entry in items or ():
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                continue
            k = "group" if str(entry[0]).lower() == "component" else str(entry[0]).lower()
            pair = (k, int(entry[1]))
            if pair not in seen:
                seen.add(pair)
                normalized.append(pair)
        if not normalized:
            return 0

        # If a group is being moved, skip items already nested inside it (they move with the group)
        moving_groups = {iid for k, iid in normalized if k == "group"}
        pruned: list[tuple[str, int]] = []
        for k, iid in normalized:
            if k == "group":
                ancestors = set(self.group_chain(iid)[1:])
                if ancestors & moving_groups:
                    continue
            elif k in ("building", "model"):
                if set(self.item_chain(k, iid)) & moving_groups:
                    continue
            pruned.append((k, iid))

        to_move: list[tuple[str, int]] = []
        for k, iid in pruned:
            ok, reason = self.can_reparent(k, iid, target_gid)
            if ok:
                to_move.append((k, iid))
            elif reason != "noop":
                raise ValueError(reason)
        if not to_move:
            return 0

        if checkpoint:
            self.checkpoint()
        affected: list[int] = []
        for k, iid in to_move:
            affected.extend(self._reparent_single(k, iid, target_gid))
        self._tidy_groups()
        synced: set[int] = set()
        for gid in affected:
            if gid not in synced and self.group(gid) is not None:
                synced.add(gid)
                self.sync_definition(gid)
        self._after_group_change()
        return len(to_move)

    def update_definition(self, name, new_name=None, **changes) -> ComponentDef:
        """Change a component's name, description or behaviour (glue, cut_opening, face_camera,
        shadows_face_sun) for all its copies (one undo step)."""
        d = self._need_definition(name)
        allowed = {"description", "glue", "cut_opening", "face_camera", "shadows_face_sun"}
        bad = set(changes) - allowed
        if bad:
            raise ValueError(f"Unknown component setting: {', '.join(sorted(bad))}.")
        if "glue" in changes and str(changes["glue"]).lower() not in GLUE_CHOICES:
            raise ValueError(f"Glue to must be one of: {', '.join(GLUE_CHOICES)}.")
        if new_name is not None:
            new_name = str(new_name).strip()
            if not new_name:
                raise ValueError("Give the component a name.")
            if new_name != d.name and self.definition(new_name) is not None:
                raise ValueError(f"There is already a component called '{new_name}'.")
        self.checkpoint()
        nd = replace(d, **{k: (str(v).lower() if k == "glue" else (str(v).strip() if k == "description"
                                                                     else bool(v))) for k, v in changes.items()})
        if new_name is not None and new_name != d.name:
            nd.name = new_name
            for g in self.instances(d.name):
                g.definition = new_name
            for other in self.definitions:  # copies of it inside other components
                if other is not d and any(r.get("definition") == d.name for r in other.content.get("groups", [])):
                    other.content = dict(other.content, groups=[
                        dict(r, definition=new_name) if r.get("definition") == d.name else r
                        for r in other.content["groups"]])
        self.definitions = [nd if x is d else x for x in self.definitions]
        if changes.get("cut_opening") is not None and self.building_mesh is not None:
            self._rebuild()
        return nd

    def used_definitions(self) -> set:
        """Names of the components that have a copy in the model, directly or inside another component."""
        used, stack = set(), [g.definition for g in self.groups if g.definition]
        while stack:
            name = stack.pop()
            if name in used:
                continue
            used.add(name)
            d = self.definition(name)
            if d is not None:
                stack += [r["definition"] for r in d.content.get("groups", []) if r.get("definition")]
                made = d.attributes.get("options_of")  # made by its options from another one, which stays too
                stack += [o.name for o in self.definitions if made and o.attributes.get("options_id") == made]
        return used

    def purge_definitions(self) -> list:
        """Remove the components that have no copy in the model (one undo step); returns their names."""
        used = self.used_definitions()
        gone = [d.name for d in self.definitions if d.name not in used]
        if gone:
            self.checkpoint()
            self.definitions = [d for d in self.definitions if d.name in used]
        return gone

    # ------------------------------------------------------------------ placing copies of a component
    def place_component(self, name, matrix=None, parent=None, glue_axis=None) -> Group:
        """A new copy of a component at *matrix* (its axes in world coordinates; default: at the origin),
        inside group *parent* (one undo step)."""
        d = self._need_definition(name)
        if parent is not None:
            self._need_group(parent)
            if d.name in self._definitions_around(parent):
                raise ValueError(f"'{d.name}' can't go inside a copy of itself.")
        a = np.eye(4) if matrix is None else np.array(matrix, float).reshape(4, 4)
        if d.content.get("buildings") and not _upright(a):
            raise ValueError(f"'{d.name}' has buildings in it, so it must stand upright.")
        self.checkpoint()
        g = Group(id=self._next_group_id(), definition=d.name, parent=parent, matrix=a,
                  glue_axis=tuple(glue_axis) if glue_axis is not None else self._glue_axis_of(d))
        self.groups.append(g)
        self._unpack_into(g, d.content)
        self._after_group_change()
        return g

    def _glue_axis_of(self, d: ComponentDef) -> tuple:
        g = next((x for x in self.instances(d.name) if any(x.glue_axis)), None)  # (0, 0, 0): unglued (opening_fit.py)
        return g.glue_axis if g is not None else ((0.0, -1.0, 0.0) if d.glue == "vertical" else (0.0, 0.0, 1.0))

    def _definitions_around(self, gid) -> set:
        return {self.group(x).definition for x in self.group_chain(gid) if self.group(x).definition}

    def glue_matrix(self, name, point, normal, heading=None) -> tuple:
        """Where a copy of the component goes when placed at *point* on a face with *normal*, following its
        Glue to setting. Returns (matrix, glue axis), or raises ValueError when the face is the wrong kind.
        Copies with buildings in them stay upright; a copy of models only tilts onto sloped faces."""
        d = self._need_definition(name)
        n = np.asarray(normal, float)
        n = n / (np.linalg.norm(n) or 1.0)
        nz = float(n[2])
        flat, wall = nz > 0.95, abs(nz) < 0.2
        kind = "horizontal" if flat else ("vertical" if wall else "sloped")
        if d.glue not in ("none", "any") and d.glue != kind:
            raise ValueError(f"'{d.name}' glues to {d.glue} faces; this face is {kind}.")
        a = np.eye(4)
        a[:3, 3] = point
        axis = (0.0, 0.0, 1.0)
        if d.glue == "none" or flat or nz < -0.95:
            if heading is not None:
                c, s = np.cos(heading), np.sin(heading)
                a[:2, :2] = [[c, -s], [s, c]]
            return a, axis
        horiz = n[:2] / (np.linalg.norm(n[:2]) or 1.0)
        a[:2, 1] = -horiz  # green into the face, so -green faces out of it
        a[:2, 0] = (-horiz[1], horiz[0])
        if wall or d.content.get("buildings"):
            return a, (0.0, -1.0, 0.0)
        # a sloped face and only models inside: tilt so the blue axis is the face's normal
        z = n
        y = np.array([-horiz[0], -horiz[1], 0.0])
        y = y - z * float(y @ z)
        y /= np.linalg.norm(y) or 1.0
        x = np.cross(y, z)
        a[:3, 0], a[:3, 1], a[:3, 2] = x, y, z
        return a, axis

    # ------------------------------------------------------------------ edits inside a copy reach the others
    def sync_definition(self, gid) -> bool:
        """After an edit inside component copy *gid*: its definition takes the new content and every other copy
        follows. Not an undo step of its own (it belongs to the edit). True when anything changed."""
        g = self.group(gid)
        if g is None or not g.is_component:
            return False
        d = self.definition(g.definition)
        if d is None:
            return False
        content = self._pack(g.id)
        sig = content_signature(content)
        if sig == d.signature:
            return False
        d.content, d.signature = content, sig
        around = set(self.group_chain(g.id))
        inside = {x.id for x in self.subtree(g.id)}
        others = [x.id for x in self.instances(d.name) if x.id not in around and x.id not in inside]
        holes = door_holes.start(self, *self._all_in(others))  # doors in them that go elsewhere take theirs along
        for other in self.instances(d.name):
            if other.id in around or other.id in inside:
                continue
            self._clear_group(other)
            self._unpack_into(other, content)
        self._after_group_change()
        door_holes.made_again(self, holes, *self._all_in(others))
        return True

    def _all_in(self, gids) -> tuple:
        """(the groups *gids* and all groups in them, the buildings in them): ids."""
        inside = [g for gid in gids if self.group(gid) is not None for g in self.subtree(gid)]
        return {g.id for g in inside}, {i for g in inside for i in g.buildings}

    def _clear_group(self, g: Group):
        """Remove everything inside *g* (its items, their stickers and the groups in it); *g* itself stays."""
        bids, mids = self.group_items(g.id)
        inner = {x.id for x in self.subtree(g.id)} - {g.id}
        self.buildings = [b for b in self.buildings if b.id not in bids]
        self.models = [m for m in self.models if m.id not in mids]
        self.stickers = [st for st in self.stickers if st.building_id not in bids and st.model_id not in mids]
        for bid in bids:
            self.building_textures.pop(bid, None)
            self.building_face_textures.pop(bid, None)
        self.groups = [x for x in self.groups if x.id not in inner]
        soft_look.forget(self, bids, mids)
        g.buildings, g.models = [], []
        self._prune_links()  # the content comes back with new ids

    def _pack(self, gid) -> dict:
        """The content of group *gid* in its own axes. Copies of other components inside it are kept as a
        reference (definition and placement) and filled in from their own definition when unpacked."""
        g = self._need_group(gid)
        return self._pack_items(g.matrix, g.buildings, g.models, self.children(g.id), top=g.id)

    def pack_selection(self, bids, mids) -> tuple:
        """(content, axes): the selection as a component definition's content in its own axes, the origin at the
        lowest corner of its box (as Make Component would make it), whole groups in it kept as groups. The
        project is not changed."""
        loose_b, loose_m, whole = self._picked(bids, mids, None)
        all_b, all_m = set(loose_b), set(loose_m)
        for g in whole:
            b, m = self.group_items(g.id)
            all_b |= b
            all_m |= m
        axes = self.default_axes(all_b, all_m)
        return self._pack_items(axes, loose_b, loose_m, whole, top=None), axes

    def _pack_items(self, matrix, top_b, top_m, children, top) -> dict:
        """The content of buildings *top_b*, models *top_m* and groups *children* (with what is inside them) in the
        axes *matrix*; *top* is the group they are directly in (None: the top level)."""
        from .project import ModelObject, _transform_building, _transform_sticker_frame, _scale_of

        inv = np.linalg.inv(matrix)
        scale = _scale_of(inv)
        records, inc_b, inc_m = [], set(top_b), set(top_m)
        queue = list(children)
        while queue:
            c = queue.pop(0)
            ref = c.is_component
            records.append({"id": c.id, "name": c.name, "definition": c.definition,
                            "parent": None if c.parent == top else c.parent,
                            "buildings": [] if ref else list(c.buildings), "models": [] if ref else list(c.models),
                            "matrix": inv @ c.matrix, "locked": c.locked, "glue_axis": list(c.glue_axis),
                            "ref": ref, **({"tag": c.tag} if c.tag else {})})
            if not ref:
                inc_b |= set(c.buildings)
                inc_m |= set(c.models)
                queue += self.children(c.id)
        buildings = [_transform_building(b, inv) for b in self.buildings if b.id in inc_b]
        models = [ModelObject(id=m.id, name=m.name, parts=list(m.parts), matrix=inv @ m.matrix, layer=m.layer,
                              source=m.source, color=m.color) for m in self.models if m.id in inc_m]
        stickers = []
        for st in self.stickers:
            if (st.building_id is not None and st.building_id in inc_b) or (st.model_id is not None
                                                                           and st.model_id in inc_m):
                c, n = _transform_sticker_frame(inv, st.center, st.normal)
                stickers.append(replace(st, center=c, normal=n, width=st.width * scale, height=st.height * scale,
                                        decal=None))
        soft = soft_look.packed(self, inc_b, inc_m)
        return {**({"soft": soft} if soft else {}),
                "top_buildings": list(top_b), "top_models": list(top_m), "buildings": buildings,
                "models": models, "stickers": stickers, "groups": records,
                "textures": {bid: dict(self.building_textures[bid]) for bid in inc_b
                             if bid in self.building_textures},
                "face_textures": {bid: dict(self.building_face_textures[bid]) for bid in inc_b
                                  if bid in self.building_face_textures}}

    def _unpack_into(self, g: Group, content: dict, depth: int = 0):
        """Fill group *g* with a definition's *content*, placed by g.matrix, with new ids."""
        from .project import ModelObject, Layer, _transform_building, _transform_sticker_frame, _scale_of

        if depth > MAX_DEPTH:
            raise ValueError("Components are nested too deep (a component inside itself?).")
        a = g.matrix
        scale = _scale_of(a)
        next_b = max((b.id for b in self.buildings), default=0) + 1
        next_m = self._next_model_id()
        bmap, mmap = {}, {}
        for b in content.get("buildings", []):
            nb = replace(_transform_building(b, a), id=next_b)
            bmap[b.id] = next_b
            next_b += 1
            self.buildings.append(nb)
            if b.id in content.get("textures", {}):
                self.building_textures[nb.id] = dict(content["textures"][b.id])
            if b.id in content.get("face_textures", {}):
                self.building_face_textures[nb.id] = dict(content["face_textures"][b.id])
        for m in content.get("models", []):
            self.models.append(ModelObject(id=next_m, name=self._unique_model_name(m.name), parts=list(m.parts),
                                           matrix=a @ m.matrix, layer=m.layer, source=m.source, color=m.color))
            mmap[m.id] = next_m
            next_m += 1
        soft_look.unpacked(self, content.get("soft") or {}, bmap, mmap)
        for lay in ({b.layer for b in content.get("buildings", [])} | {m.layer for m in content.get("models", [])}
                    | {r["tag"] for r in content.get("groups", []) if r.get("tag")}):
            if self.layer(lay) is None:
                self.layers.append(Layer(lay, self._next_layer_color()))
        for st in content.get("stickers", []):
            c, n = _transform_sticker_frame(a, st.center, st.normal)
            self.stickers.append(replace(st, center=c, normal=n, width=st.width * scale, height=st.height * scale,
                                         building_id=bmap.get(st.building_id), model_id=mmap.get(st.model_id),
                                         decal=None))
        g.buildings += [bmap[i] for i in content.get("top_buildings", []) if i in bmap]
        g.models += [mmap[i] for i in content.get("top_models", []) if i in mmap]
        gmap = {}
        for r in content.get("groups", []):
            ng = Group(id=self._next_group_id(), name=r.get("name", ""), definition=r.get("definition", ""),
                       parent=gmap.get(r.get("parent"), g.id) if r.get("parent") is not None else g.id,
                       buildings=[bmap[i] for i in r.get("buildings", []) if i in bmap],
                       models=[mmap[i] for i in r.get("models", []) if i in mmap],
                       matrix=a @ np.asarray(r["matrix"], float), locked=bool(r.get("locked", False)),
                       glue_axis=tuple(r.get("glue_axis", (0.0, 0.0, 1.0))), tag=str(r.get("tag") or ""))
            self.groups.append(ng)
            gmap[r["id"]] = ng.id
            if r.get("ref"):
                inner = self.definition(ng.definition)
                if inner is not None:
                    self._unpack_into(ng, inner.content, depth + 1)

    # ------------------------------------------------------------------ keeping groups in step with the items
    def _tidy_groups(self):
        """Drop deleted items from the groups, then groups left empty, and dangling parents."""
        if not self.groups:
            copy_rows.tidy(self)
            return
        bset, mset = {b.id for b in self.buildings}, {m.id for m in self.models}
        for g in self.groups:
            g.buildings = [i for i in g.buildings if i in bset]
            g.models = [i for i in g.models if i in mset]
        while True:
            ids = {g.id for g in self.groups}
            for g in self.groups:
                if g.parent is not None and g.parent not in ids:
                    g.parent = None
            parents = {g.parent for g in self.groups}
            keep = [g for g in self.groups if g.buildings or g.models or g.id in parents]
            if len(keep) == len(self.groups):
                break
            self.groups = keep
        copy_rows.tidy(self)  # rows of copies (copy_rows.py) know their groups by number

    def _forget_grouped_buildings(self):
        """The buildings were replaced (new outlines): the old groups' buildings are gone, and so are the links of
        models and dimensions to them."""
        self._prune_links(buildings_replaced=True)
        for g in self.groups:
            g.buildings = []
        self._tidy_groups()

    def _after_group_change(self):
        """Redo the 3D blocks and stickers after items were added or removed by a group operation."""
        self._tidy_groups()
        if self.building_mesh is not None:
            self._rebuild()
        else:
            self._refresh_stickers()

    def _copy_groups(self, full, owners, bmap, mmap, a):
        """For _copy_with: copy the groups whose whole contents were copied (component copies stay copies of
        the same component); a copied item whose group was not copied joins that same group."""
        gmap = {}
        for gid in full:  # outer groups first
            g = self.group(gid)
            ng = g.copy()
            ng.id = self._next_group_id()
            ng.matrix = a @ g.matrix
            ng.parent = gmap.get(g.parent, g.parent)
            ng.buildings = [bmap[i] for i in g.buildings if i in bmap]
            ng.models = [mmap[i] for i in g.models if i in mmap]
            self.groups.append(ng)
            gmap[gid] = ng.id
        ob, om = owners
        for old, new in bmap.items():
            owner = self.group(ob.get(old))
            if owner is not None and owner.id not in gmap:
                owner.buildings.append(new)
        for old, new in mmap.items():
            owner = self.group(om.get(old))
            if owner is not None and owner.id not in gmap:
                owner.models.append(new)
        return list(gmap.values())

    def adopt_items(self, gid, known_b, known_m) -> tuple:
        """Items made while group *gid* is open (ids not in *known_b* / *known_m* and in no group) join it.
        Not an undo step of its own. Returns the (building ids, model ids) it took in."""
        g = self.group(gid)
        if g is None:
            return [], []
        ob, om = self._owner_maps()
        new_b = [b.id for b in self.buildings if b.id not in known_b and b.id not in ob]
        new_m = [m.id for m in self.models if m.id not in known_m and m.id not in om]
        g.buildings += new_b
        g.models += new_m
        return new_b, new_m

    def component_openings(self) -> list:
        """An openings.Opening for every copy of a component set to cut an opening: the hole is the outline of the
        copy on the plane through its origin across its glue axis (the face it sits on)."""
        from .openings import Opening

        out = []
        for g in self.groups:
            d = self.definition(g.definition)
            if d is None or not d.cut_opening:
                continue
            bids, mids = self.group_items(g.id)
            pts = self._items_points(bids, mids)
            n = opening_fit._out(g)
            if len(pts) < 3 or n is None:
                continue
            out.append(Opening(origin=np.array(g.matrix[:3, 3], float), normal=n, outline=pts,
                               skip_ids=frozenset(bids)))
        return out
