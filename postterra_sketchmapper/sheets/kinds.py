"""View kinds of drawing sheets and the registries other features extend (no Qt).

A ViewKind turns a ViewSpec into a Drawing in view mm: `setup` picks the projection and the clip plane from the
gathered scene, `build` draws into `ctx.drawing`, `title` names the view. build_view runs one view: scene, setup,
the section cut (only when there is a clip plane; doors are left out of it), build, then every contributor
registered for the kind. Two optional hooks serve the Drawing sheets window: `new_options` (the options of a view
of the kind when it is added) and `extent` (its size in world metres, for the suggested scale and Fit).
Every register_* call returns its own unregister function; calling it twice is harmless. An extension (contributor,
chain-point source, hook) that raises is left out with one line on stderr.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import scene as _scene
from . import settings
from .drawing import Drawing
from .model import ViewSpec
from .scene import SceneGeometry

if TYPE_CHECKING:  # linework (Task 4) and section (Task 6) are imported only where they are used
    from .linework import Projection
    from .section import Cut

NOTE_UNKNOWN = "This view ({kind}) needs a newer SketchMapper."
NOTE_EMPTY = "Nothing to draw in this view."


@dataclass
class ViewContext:
    project: object
    spec: ViewSpec
    scene: SceneGeometry
    proj: Projection
    clip: tuple | None  # (origin (3,), normal (3,)): keep normal·(p - origin) >= 0
    cut: Cut | None
    drawing: Drawing  # view mm
    scale: int
    segments: list = field(default_factory=list)  # (cls, world a (3,), world b (3,)) of every drawn span
    scale_text: str | None = None  # a build may say "Not to scale"; None: its scale, "": no scale line
    crop: object | None = None  # a detail's circle or box (shapely, view mm): only what is in it is drawn

    def to_view(self, pts) -> np.ndarray:
        """World points (N, 3) or (3,) to view mm (N, 2); world XY points (N, 2) are taken at z = 0."""
        p = np.asarray(pts, float)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        if p.shape[1] == 2:
            p = np.column_stack([p, np.zeros(len(p))])
        return np.asarray(self.proj.to_view(p), float).reshape(-1, 2)


@dataclass(frozen=True)
class ViewKind:
    name: str
    label: str
    setup: Callable  # (prj, spec, scene) -> (Projection, clip (origin, normal) | None)
    build: Callable  # (ctx) -> None, draws into ctx.drawing
    title: Callable  # (ctx) -> str
    available: Callable = lambda prj: True  # (prj) -> bool: can this project draw the kind at all
    new_options: Callable | None = None  # (prj, items) -> dict: the options of a view of this kind when it is added
    extent: Callable | None = None  # (prj, spec) -> (width_m, height_m) | None: what the view covers, for its scale
    listed: bool = True  # in the window's plain "Add view" list; the others have an entry (and a dialog) of their own
    bare: bool = False  # a picture, a table, a note: no title and no scale under it


@dataclass
class ViewResult:
    drawing: Drawing  # view mm
    title: str
    label: str
    scale: int
    note: str = ""
    scale_text: str | None = None  # what stands for its scale: None "Scale 1:n", "" nothing, else this text
    bare: bool = False  # no title and no scale under it
    ctx: ViewContext | None = field(default=None, repr=False)  # what it was drawn in


# ---- registries -------------------------------------------------------------------------------------------------------

VIEW_KINDS: dict = {}  # name -> ViewKind (the most recently registered one of that name)
_KIND_STACK: dict = {}  # name -> [(token, ViewKind)], oldest first
_CONTRIBUTORS: list = []  # [(token, frozenset of kind names | None for every kind, fn)]
_CONTRIBUTOR_EXTENTS: list = []  # [(token, frozenset of kind names | None, extent fn)]
_CHAIN_SOURCES: list = []  # [(token, fn)]


def _remove(lst: list, token) -> bool:
    for i, entry in enumerate(lst):
        if entry[0] is token:
            del lst[i]
            return True
    return False


def register_view_kind(kind: ViewKind) -> Callable[[], None]:
    """Add a view kind; one of the same name is stood in for until this one is unregistered."""
    token = object()
    _KIND_STACK.setdefault(kind.name, []).append((token, kind))
    VIEW_KINDS[kind.name] = kind

    def unregister():
        stack = _KIND_STACK.get(kind.name, [])
        if not _remove(stack, token):
            return
        if stack:
            VIEW_KINDS[kind.name] = stack[-1][1]
        else:
            _KIND_STACK.pop(kind.name, None)
            VIEW_KINDS.pop(kind.name, None)

    return unregister


def register_contributor(kinds, fn: Callable, extent: Callable | None = None) -> Callable[[], None]:
    """fn(ctx) draws into ctx.drawing after the kind's own build, for the kinds named ("*" for every kind).
    extent(prj, spec) -> (x0, y0, x1, y1) world XY | None, optional: what fn draws, so a site plan's suggested scale
    and Fit cover it."""
    names = frozenset((kinds,) if isinstance(kinds, str) else kinds)
    token = object()
    names = None if "*" in names else names
    _CONTRIBUTORS.append((token, names, fn))
    if extent is not None:
        _CONTRIBUTOR_EXTENTS.append((token, names, extent))

    def unregister():
        _remove(_CONTRIBUTORS, token)
        _remove(_CONTRIBUTOR_EXTENTS, token)

    return unregister


def register_chain_points(fn: Callable) -> Callable[[], None]:
    """fn(ctx) -> world XY points (N, 2) that dimension chains should stop at."""
    token = object()
    _CHAIN_SOURCES.append((token, fn))

    def unregister():
        _remove(_CHAIN_SOURCES, token)

    return unregister


def chain_points(ctx: ViewContext) -> np.ndarray:
    """Every registered source's points stacked, world XY (N, 2); (0, 2) when there are none."""
    out = []
    for _token, fn in list(_CHAIN_SOURCES):
        try:
            got = fn(ctx)
            if got is None:
                continue
            p = np.asarray(got, float)
            if p.size == 0:
                continue
            p = p.reshape(1, -1) if p.ndim == 1 else p.reshape(len(p), -1)
            if p.shape[1] < 2:
                continue
            p = p[:, :2]
            out.append(p[np.isfinite(p).all(1)])
        except Exception as e:  # a broken extension source must not stop a drawing
            _scene.note(f"chain point source {_name(fn)} left out", e)
    return np.concatenate(out) if out else np.zeros((0, 2))


def _name(fn) -> str:
    return str(getattr(fn, "__name__", None) or fn)


# ---- the window's hooks -------------------------------------------------------------------------------------------

def new_options(prj, kind_name: str, items) -> dict:
    """The options a new view of the kind starts with (its new_options hook), {} without one or when it fails."""
    kind = VIEW_KINDS.get(kind_name)
    if kind is None or kind.new_options is None:
        return {}
    try:
        got = kind.new_options(prj, items)
    except Exception as e:
        _scene.note(f"new_options of the {kind_name} view kind left out", e)
        return {}
    return dict(got) if isinstance(got, dict) else {}


def _size(got):
    """(w, h) of finite non-negative numbers, else None."""
    try:
        w, h = (float(v) for v in got)
    except (TypeError, ValueError):
        return None
    return (w, h) if math.isfinite(w) and math.isfinite(h) and w >= 0 and h >= 0 else None


def contributor_boxes(prj, spec: ViewSpec) -> list:
    """The world XY boxes (x0, y0, x1, y1) the contributors registered for spec's kind say they draw."""
    out = []
    for _token, names, fn in list(_CONTRIBUTOR_EXTENTS):
        if names is not None and spec.kind not in names:
            continue
        try:
            got = fn(prj, spec)
            if got is None:
                continue
            x0, y0, x1, y1 = (float(v) for v in got)
        except Exception as e:
            _scene.note(f"contributor extent {_name(fn)} left out", e)
            continue
        if all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            out.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
    return out


def view_extent(prj, spec: ViewSpec):
    """(width_m, height_m) the view covers by its kind's extent hook, or None (no hook, nothing, or it failed):
    then the window measures the gathered scene."""
    kind = VIEW_KINDS.get(spec.kind)
    if kind is None or kind.extent is None:
        return None
    try:
        got = kind.extent(prj, spec)
    except Exception as e:
        _scene.note(f"extent of the {spec.kind} view kind left out", e)
        return None
    return None if got is None else _size(got)


# ---- building a view ----------------------------------------------------------------------------------------------

def run_view(prj, spec: ViewSpec) -> tuple[ViewResult, ViewContext | None]:
    """build_view plus the context it was drawn in (None for an unknown kind): for tests and checks."""
    with settings.use(k=1000.0 / spec.scale if spec.scale else None):
        return _run_view(prj, spec)


def _run_view(prj, spec: ViewSpec) -> tuple[ViewResult, ViewContext | None]:
    from . import details

    part = None
    if spec.kind == "detail":  # a part of another view
        part = spec.options
        real = details.effective(prj, spec)
        if real is None:
            return ViewResult(Drawing(), spec.title or "DETAIL", "Detail", spec.scale, details.GONE), None
        spec = real
    kind = VIEW_KINDS.get(spec.kind)
    if kind is None:
        res = ViewResult(Drawing(), spec.title or spec.kind.upper(), spec.kind, spec.scale,
                         NOTE_UNKNOWN.format(kind=spec.kind))
        return res, None
    sc = _scene.gather(prj, spec.items)
    proj, clip = kind.setup(prj, spec, sc)
    cut = None
    if clip is not None:
        from . import section
        # doors get their swing symbols instead: a door leaf cut as solid wall would be wrong
        cut = section.cut([i for i in sc.items if not i.door], clip[0], clip[1], proj)
    ctx = ViewContext(project=prj, spec=spec, scene=sc, proj=proj, clip=clip, cut=cut, drawing=Drawing(),
                      scale=spec.scale)
    if part is not None:
        ctx.crop = details.shape_on(prj, part, ctx)
        if ctx.crop is None:
            return ViewResult(Drawing(), spec.title or "DETAIL", "Detail", spec.scale, NOTE_EMPTY), None
    kind.build(ctx)
    for _token, names, fn in list(_CONTRIBUTORS):
        if names is None or kind.name in names:
            try:
                fn(ctx)
            except Exception as e:  # a broken extension must not stop a drawing
                _scene.note(f"contributor {_name(fn)} left out of the {kind.name} view", e)
    if ctx.crop is not None:
        ctx.drawing = details.crop_drawing(ctx.drawing, ctx.crop)
    note = "" if ctx.drawing.prims else NOTE_EMPTY
    if ctx.crop is not None and ctx.drawing.prims:
        ctx.drawing.line("outline", list(ctx.crop.exterior.coords)[:-1], closed=True)
    if kind.name not in ("plan", "site") and details.turn(spec):  # those turn their projection (views.py)
        ctx.drawing = ctx.drawing.turned(details.turn(spec))
        if ctx.crop is not None:
            from shapely import affinity

            ctx.crop = affinity.rotate(ctx.crop, details.turn(spec), origin=(0, 0))
        ctx.proj = details.turned(ctx.proj, details.turn(spec))
    text = "" if kind.bare and ctx.scale_text is None else ctx.scale_text
    title = spec.title or ("DETAIL" if part is not None else kind.title(ctx))
    return ViewResult(ctx.drawing, title, "Detail" if part is not None else kind.label, spec.scale, note, text, kind.bare,
                      ctx), ctx


def build_view(prj, spec: ViewSpec) -> ViewResult:
    """Draw one view in view mm. An unknown kind gives an empty drawing with a note; a view with nothing drawn
    (deleted items, an emptied design) gives "Nothing to draw in this view." Contributors run for every known kind."""
    return run_view(prj, spec)[0]


def visible_segments(prj, spec: ViewSpec) -> list:
    """The world segments (cls, a (3,), b (3,)) of every span the view's build drew."""
    ctx = run_view(prj, spec)[1]
    return [] if ctx is None else list(ctx.segments)
