"""View kinds of drawing sheets and the registries other features extend (no Qt).

A ViewKind turns a ViewSpec into a Drawing in view mm: `setup` picks the projection and the clip plane from the
gathered scene, `build` draws into `ctx.drawing`, `title` names the view. build_view runs one view: scene, setup,
the section cut (only when there is a clip plane; doors are left out of it), build, then every contributor
registered for the kind.
Every register_* call returns its own unregister function; calling it twice is harmless.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import scene as _scene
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


@dataclass
class ViewResult:
    drawing: Drawing  # view mm
    title: str
    label: str
    scale: int
    note: str = ""


# ---- registries -------------------------------------------------------------------------------------------------------

VIEW_KINDS: dict = {}  # name -> ViewKind (the most recently registered one of that name)
_KIND_STACK: dict = {}  # name -> [(token, ViewKind)], oldest first
_CONTRIBUTORS: list = []  # [(token, frozenset of kind names | None for every kind, fn)]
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


def register_contributor(kinds, fn: Callable) -> Callable[[], None]:
    """fn(ctx) draws into ctx.drawing after the kind's own build, for the kinds named ("*" for every kind)."""
    names = frozenset((kinds,) if isinstance(kinds, str) else kinds)
    token = object()
    _CONTRIBUTORS.append((token, None if "*" in names else names, fn))

    def unregister():
        _remove(_CONTRIBUTORS, token)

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
        except Exception:
            pass  # a broken extension source must not stop a drawing
    return np.concatenate(out) if out else np.zeros((0, 2))


# ---- building a view ----------------------------------------------------------------------------------------------

def run_view(prj, spec: ViewSpec) -> tuple[ViewResult, ViewContext | None]:
    """build_view plus the context it was drawn in (None for an unknown kind): for tests and checks."""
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
    kind.build(ctx)
    for _token, names, fn in list(_CONTRIBUTORS):
        if names is None or kind.name in names:
            try:
                fn(ctx)
            except Exception:
                pass  # a broken extension must not stop a drawing
    note = "" if ctx.drawing.prims else NOTE_EMPTY
    return ViewResult(ctx.drawing, spec.title or kind.title(ctx), kind.label, spec.scale, note), ctx


def build_view(prj, spec: ViewSpec) -> ViewResult:
    """Draw one view in view mm. An unknown kind gives an empty drawing with a note; a view with nothing drawn
    (deleted items, an emptied design) gives "Nothing to draw in this view." Contributors run for every known kind."""
    return run_view(prj, spec)[0]


def visible_segments(prj, spec: ViewSpec) -> list:
    """The world segments (cls, a (3,), b (3,)) of every span the view's build drew."""
    ctx = run_view(prj, spec)[1]
    return [] if ctx is None else list(ctx.segments)
