"""A 3D view on a drawing sheet (no Qt): the model seen by a camera, parallel at a scale or in perspective.

Options (ViewSpec.options):
- "scene": the id of a saved view; its camera, hidden things and section are used while it exists.
- "camera": {position, focal_point, up, parallel, parallel_scale, view_angle}: used without a (found) saved view;
  without either, the design is seen from the south-east, from above.
- "projection": "parallel" or "perspective" (default: what the camera has).
- "draw": "lines" (hidden-line drawing, the default), "picture" (the model's own colours and textures) or "both".
- "map": with the map photo on the ground, in pictures (default not).
- "width_mm": how wide a perspective is on the paper; "aspect": width / height of what the camera sees.
- "hidden": hidden lines dashed. "labels": the model's text labels.

A parallel view is true to ViewSpec.scale along the paper (a top, front or side view measures right; a slanted one is
foreshortened like any axonometric) and shows the whole design. A perspective has no scale; it shows what the camera
sees. Its lines come from the same hidden-line engine: the perspective map (x D/z, y D/z, -D²/z) turns straight lines
and flat faces into straight lines and flat faces and keeps their order in depth, so the parallel engine is exact on
the mapped model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .. import depth_order
from . import kinds, linework, section
from . import scene as _scene
from . import settings
from .drawing import Line, Picture
from .edges import CREASE_DEG, EdgeSet, feature_edges

WIDTH_MM = 180.0
ASPECT = 1.5
DRAWS = ("lines", "picture", "both")
SMOOTH_DEG = 0.5  # faces that meet at less than this are one flat face: never a silhouette
MAX_PIXELS = 4000  # of a picture's longer side
MAX_SMOOTH_TRIS = 400_000  # a thing with more triangles gets its sharp edges only, not the outline of its round parts
_COS_CREASE = math.cos(math.radians(CREASE_DEG))


# ---- the camera -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Camera:
    """A camera as a projection onto the paper: to_view() gives view mm, like linework.Projection."""
    eye: np.ndarray
    right: np.ndarray
    up: np.ndarray
    look: np.ndarray
    dist: float  # from the eye to the point it looks at
    k: float  # mm per metre (a perspective: of things as far away as that point)
    perspective: bool
    half: tuple  # half the width and height of what it sees, in metres at that distance
    anchor: np.ndarray
    near: float = 0.05

    def axes(self, pts) -> np.ndarray:
        q = np.asarray(pts, float).reshape(-1, 3) - self.eye
        return np.stack([q @ self.right, q @ self.up, q @ self.look], axis=1)

    def mapped(self, pts) -> np.ndarray:
        """Where points land in the space the hidden-line engine works in (x, y on the paper in metres, z in depth)."""
        a = self.axes(pts)
        if not self.perspective:
            return a - [0.0, 0.0, self.dist]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = self.dist / a[:, 2]
            out = np.stack([a[:, 0] * f, a[:, 1] * f, self.dist - self.dist * f], axis=1)
        out[a[:, 2] < self.near * 0.5] = np.nan
        return out

    @property
    def flat(self) -> linework.Projection:
        return linework.Projection((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), self.k)

    def to_view(self, pts) -> np.ndarray:
        return self.mapped(pts)[:, :2] * self.k


def _v3(v):
    try:
        a = np.asarray(v, float).reshape(3)
    except (TypeError, ValueError):
        return None
    return a if np.isfinite(a).all() else None


def _pos(v, default: float) -> float:
    return float(v) if settings.finite(v) and v > 0 else default


def default_camera(sc) -> dict:
    """The whole design from the south-east and above."""
    b = _scene_box(sc)
    lo, hi = (np.zeros(3), np.ones(3)) if b is None else b
    mid, r = (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) / 2, 1.0)
    look = np.array([-1.0, 1.0, -0.8165])
    look /= np.linalg.norm(look)
    return {"position": list(mid - look * r / math.sin(math.radians(15.0))), "focal_point": list(mid),
            "up": [0.0, 0.0, 1.0], "parallel": True, "parallel_scale": r, "view_angle": 30.0}


def saved_view(prj, spec) -> dict | None:
    """The saved view (scene) the view follows, None without one or when it was deleted."""
    sid = spec.options.get("scene")
    if not sid:
        return None
    return next((s for s in getattr(prj, "scenes", None) or [] if s.get("id") == sid), None)


def _usable(cam) -> bool:
    if not isinstance(cam, dict):
        return False
    p, f, u = (_v3(cam.get(n)) for n in ("position", "focal_point", "up"))
    return p is not None and f is not None and u is not None and float(np.linalg.norm(f - p)) > 1e-9


def camera_dict(prj, spec, sc) -> dict:
    saved = saved_view(prj, spec)
    for cam in ((saved or {}).get("camera"), spec.options.get("camera")):
        if _usable(cam):
            return cam
    return default_camera(sc)


def is_perspective(spec, cam: dict) -> bool:
    want = spec.options.get("projection")
    if want in ("parallel", "perspective"):
        return want == "perspective"
    return not cam.get("parallel", False)


def camera_for(prj, spec, sc) -> Camera:
    cam = camera_dict(prj, spec, sc)
    eye, aim, up = (_v3(cam[n]) for n in ("position", "focal_point", "up"))
    dist = float(np.linalg.norm(aim - eye))
    look = (aim - eye) / dist
    right = np.cross(look, up)
    if np.linalg.norm(right) < 1e-6 * max(1.0, float(np.linalg.norm(up))):  # up along the view: any other will do
        right = np.cross(look, (0.0, 1.0, 0.0) if abs(look[1]) < 0.9 else (1.0, 0.0, 0.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    up /= np.linalg.norm(up)
    persp = is_perspective(spec, cam)
    aspect = min(max(_pos(spec.options.get("aspect"), ASPECT), 0.1), 10.0)
    angle = min(_pos(cam.get("view_angle"), 30.0), 170.0)
    h = dist * math.tan(math.radians(angle) / 2)
    if persp:
        k = _pos(spec.options.get("width_mm"), WIDTH_MM) / (2 * h * aspect)
    else:
        k = 1000.0 / float(spec.scale)
    near = min(max(0.005 * dist, 0.02), dist / 4)
    return Camera(eye, right, up, look, dist, k, persp, (h * aspect, h), eye + look * dist, near)


# ---- what it sees ---------------------------------------------------------------------------------------------------

def _scene_box(sc):
    parts = [np.asarray(i.tris, float).reshape(-1, 3) for i in [*sc.items, *sc.ground] if len(i.tris)]
    if not parts:
        return None
    p = np.concatenate(parts)
    p = p[np.isfinite(p).all(1)]
    return (p.min(0), p.max(0)) if len(p) else None


def hidden_for(prj, saved: dict | None):
    """(buildings, models, roofs) ids a saved view hides; None: what the project hides now."""
    if saved is None:
        return None
    hid = saved.get("hidden") if saved.get("include_hidden", True) else None
    tags = saved.get("tags") if saved.get("include_tags", True) else None
    hb, hm = (set(s) for s in prj.hidden_items())
    if isinstance(tags, dict):
        for things, out in ((prj.buildings, hb), (prj.models, hm)):
            for x in things:
                if x.layer in tags:
                    (out.discard if tags[x.layer] else out.add)(x.id)
        for g in prj.groups:  # a group's own tag hides what is in it, or leaves it to the things' own tags
            if g.tag and g.tag in tags and not tags[g.tag]:
                b, m = prj.group_items(g.id)
                hb |= b
                hm |= m
    roofs = set()
    if isinstance(hid, dict):
        hb |= set(hid.get("buildings") or ())
        hm |= set(hid.get("models") or ())
        roofs = set(hid.get("roofs") or ())
    return hb, hm, roofs


def scene_for(prj, spec, sc):
    """The geometry of the view: what its saved view shows, else the sheet's own scene."""
    hid = hidden_for(prj, saved_view(prj, spec))
    if hid is None:
        return sc, None
    now = prj.hidden_items()
    return (sc if (hid[0], hid[1]) == (set(now[0]), set(now[1])) else
            _scene.gather(prj, spec.items, hidden=(hid[0], hid[1]))), hid


def section_of(saved: dict | None):
    """(origin, normal) of the section a saved view has on, keeping the side the normal points to, else None."""
    sec = (saved or {}).get("section") if (saved or {}).get("include_section", True) else None
    if not isinstance(sec, dict) or not sec.get("active") or not sec.get("section_on", True):
        return None
    o, n = _v3(sec.get("origin")), _v3(sec.get("normal"))
    if o is None or n is None or np.linalg.norm(n) < 1e-9:
        return None
    return o, n / np.linalg.norm(n)


# ---- lines ----------------------------------------------------------------------------------------------------------

def smooth_edges(item) -> EdgeSet:
    """The edges between nearly level faces of a round thing (a dome, a column): its outline runs along some of them.
    Kept on the item, so turning the camera is quick."""
    got = item.__dict__.get("_smooth_edges")
    if got is None:
        T = np.asarray(item.tris, float).reshape(-1, 3)
        n = len(T) // 3
        if n == 0 or n > MAX_SMOOTH_TRIS:
            got = EdgeSet.empty()
        else:
            es = feature_edges(T, np.arange(n * 3).reshape(-1, 3), crease_deg=SMOOTH_DEG)
            n1, n2 = _normals(es)
            soft = ~es.hard & ((n1 * n2).sum(1) >= _COS_CREASE - 1e-12)
            got = EdgeSet(*(getattr(es, k)[soft] for k in ("a", "b", "c1", "c2", "hard")))
        item.__dict__["_smooth_edges"] = got
    return got


def _normals(es):
    """Unit normals of the two faces of each edge, as if the surface ran on across it."""
    ab = es.b - es.a
    n1, n2 = np.cross(ab, es.c1 - es.a), np.cross(es.c2 - es.a, ab)
    with np.errstate(divide="ignore", invalid="ignore"):
        n1, n2 = (np.nan_to_num(n / np.linalg.norm(n, axis=1)[:, None]) for n in (n1, n2))
    return n1, n2


def turns_away(es: EdgeSet, cam: Camera) -> np.ndarray:
    """True for the edges where the surface turns away from the camera (and for its open edges)."""
    if len(es) == 0:
        return np.zeros(0, bool)
    to = cam.eye - es.a if cam.perspective else np.broadcast_to(-cam.look, es.a.shape)
    to = to / np.maximum(np.linalg.norm(to, axis=1), 1e-12)[:, None]
    n1, n2 = _normals(es)
    s1, s2 = (n1 * to).sum(1), (n2 * to).sum(1)
    s1[np.abs(s1) < 1e-9] = 0.0
    s2[np.abs(s2) < 1e-9] = 0.0
    return es.hard | (s1 * s2 <= 0)


def _clip_edges(E, origin, normal):
    """The parts of (N, 2, 3) edges on the side the normal points to, and which edges they are."""
    n = np.asarray(normal, float)
    da, db = (E[:, 0] - origin) @ n, (E[:, 1] - origin) @ n
    keep = (da >= 0) | (db >= 0)
    E, da, db = E[keep].copy(), da[keep], db[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = E[:, 0] + (E[:, 1] - E[:, 0]) * (da / (da - db))[:, None]
    E[da < 0, 0] = x[da < 0]
    E[db < 0, 1] = x[db < 0]
    return E, np.flatnonzero(keep)


def view_rect(cam: Camera, T):
    """(x0, y0, x1, y1) in view mm of what is drawn: the design; a perspective no more than the camera sees. T:
    mapped triangles. None when there is nothing."""
    p = T.reshape(-1, 3)[:, :2]
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        return None
    lo, hi = p.min(0), p.max(0)
    if cam.perspective:
        h = np.asarray(cam.half)
        lo, hi = np.maximum(lo, -h), np.minimum(hi, h)
        if (hi - lo <= 1e-9).any():
            return None
    return tuple(float(v) for v in (*(lo * cam.k), *(hi * cam.k)))


def _cut_planes(cam, plane):
    out = [] if plane is None else [plane]
    if cam.perspective:
        out.append((cam.eye + cam.look * cam.near, cam.look))
    return out


def _mapped_tris(cam, sc, plane):
    parts = [np.asarray(i.tris, float) for i in [*sc.items, *sc.ground] if len(i.tris)]
    T = np.concatenate(parts) if parts else np.zeros((0, 3, 3))
    T = T[np.isfinite(T).all(axis=(1, 2))]
    for o, n in _cut_planes(cam, plane):
        T = linework.clip_triangles(T, o, n)
    return cam.mapped(T.reshape(-1, 3)).reshape(-1, 3, 3)


def _draw_lines(ctx, cam, sc, plane, T, rect) -> None:
    sets, outline, tags = [], [], []
    for it in [*sc.items, *sc.ground]:
        soft = smooth_edges(it)
        away = turns_away(soft, cam)
        es = it.edges
        sets += [np.stack([es.a, es.b], 1), np.stack([soft.a[away], soft.b[away]], 1)]
        outline += [turns_away(es, cam), np.ones(int(away.sum()), bool)]
        tags += [getattr(it, "tag", None)] * len(sets[-2]) + [getattr(it, "tag", None)] * len(sets[-1])
    E = np.concatenate(sets) if sets else np.zeros((0, 2, 3))
    cls = np.where(np.concatenate(outline), 1, 0) if outline else np.zeros(0, int)
    if plane is not None:  # where the section cuts the faces
        for it in [*sc.items, *sc.ground]:
            segs = np.asarray(section.plane_segments(it.tris, plane[0] + plane[1] * 1e-6, plane[1]),
                              float).reshape(-1, 2, 3)
            if len(segs):
                E = np.concatenate([E, segs + plane[1] * 2e-6])
                cls = np.concatenate([cls, np.full(len(segs), 2)])
                tags += [getattr(it, "tag", None)] * len(segs)
    ok = np.isfinite(E).all(axis=(1, 2))
    owner = np.flatnonzero(ok)
    E = E[ok]
    for o, n in _cut_planes(cam, plane):
        E, at = _clip_edges(E, o, n)
        owner = owner[at]
    if not len(E):
        return
    M = cam.mapped(E.reshape(-1, 3)).reshape(-1, 2, 3)
    sp = linework.hidden_spans(T, M, cam.flat, rect)
    idx = sp[:, 0].astype(np.int64)
    a, b = M[idx, 0, :2] * cam.k, M[idx, 1, :2] * cam.k
    pa, pb = a + (b - a) * sp[:, 1:2], a + (b - a) * sp[:, 2:3]
    seen, c = sp[:, 3] > 0.5, cls[owner[idx]]
    groups = [("detail", seen & (c == 0)), ("outline", seen & (c == 1)), ("cut", seen & (c == 2))]
    if ctx.spec.options.get("hidden"):
        groups.insert(2, ("hidden", ~seen))
    for name, sel in groups:
        for i in np.flatnonzero(sel):
            ctx.drawing.prims.append(Line(name, np.array([pa[i], pb[i]]), tag=tags[owner[idx[i]]]))


# ---- pictures -------------------------------------------------------------------------------------------------------

def render(prj, spec, cam: Camera, rect, hid, plane, dpi: float):
    """The model as a picture (H, W, 3) of just rect (view mm), drawn off the screen in its own colours."""
    import pyvista as pv

    w_mm, h_mm = rect[2] - rect[0], rect[3] - rect[1]
    px = min(dpi / 25.4, MAX_PIXELS / max(w_mm, h_mm, 1e-9))
    W, H = max(16, round(w_mm * px)), max(16, round(h_mm * px))
    hb, hm, roofs = hid if hid is not None else (set(), set(), set())
    if spec.items is not None:
        want = {k: {int(i) for i in spec.items.get(k, [])} for k in ("buildings", "models")}
        hb = hb | {b.id for b in prj.buildings if b.id not in want["buildings"]}
        hm = hm | {m.id for m in prj.models if m.id not in want["models"] and not _scene._is_terrain(m)}
    if not spec.options.get("map"):  # as in every other view of a sheet
        hm = hm | {m.id for m in prj.models if _scene.is_photo(m)}
    objs = prj.model_objects(hidden=hb, hidden_models=hm, hidden_roofs=roofs, scan=False)
    objs += prj.sticker_objects(hidden=hb, hidden_models=hm)
    objs += room_objects(prj, spec)
    from ..sky_lighting import apply_neutral_lightkit

    pl = pv.Plotter(off_screen=True, window_size=(W, H))
    apply_neutral_lightkit(pl)
    try:
        pl.set_background("white")
        try:
            pl.enable_anti_aliasing("msaa")
        except Exception:  # no multi-sampling on this PC: plain edges
            pass
        textures = {}
        for o in objs:
            F = np.asarray(o.faces, np.int64).reshape(-1, 3)
            if not len(F):
                continue
            mesh = pv.PolyData.from_regular_faces(np.asarray(o.vertices, float), F)
            how = dict(ambient=0.35, diffuse=0.75, reset_camera=False, smooth_shading=False, opacity=float(o.opacity))
            tex = None
            if o.image is not None and o.uv is not None:
                mesh.active_texture_coordinates = np.asarray(o.uv, np.float32)
                tex = textures.get(id(o.image))
                if tex is None:
                    img = np.ascontiguousarray(np.asarray(o.image)[::_thin(o.image), ::_thin(o.image)])
                    tex = textures[id(o.image)] = pv.Texture(img)
                    tex.repeat = tex.interpolate = True
            if plane is not None:
                mesh = mesh.clip(normal=-plane[1], origin=plane[0])
                if mesh.n_cells == 0:
                    continue
            if tex is not None:
                actor = pl.add_mesh(mesh, texture=tex, color="white", **how)
            else:
                actor = pl.add_mesh(mesh, color=tuple(c / 255.0 for c in (o.color or (200, 200, 200))[:3]), **how)
            depth_order.place(actor, o.back, by_pixel=True)
        _aim(pl.camera, cam, rect)
        pl.renderer.ResetCameraClippingRange()
        img = np.array(pl.screenshot(return_img=True), np.uint8)[..., :3]
    finally:
        pl.close()
    return img


def _thin(image) -> int:
    """Every how many pixels of a huge texture are used: none wider than 4096."""
    return max(1, math.ceil(max(np.asarray(image).shape[:2]) / 4096))


def _aim(c, cam: Camera, rect) -> None:
    """Point a VTK camera so its window shows exactly rect."""
    cx, cy = (rect[0] + rect[2]) / 2 / cam.k, (rect[1] + rect[3]) / 2 / cam.k
    hw, hh = (rect[2] - rect[0]) / 2 / cam.k, (rect[3] - rect[1]) / 2 / cam.k
    if cam.perspective:
        c.SetPosition(*cam.eye)
        c.SetFocalPoint(*(cam.eye + cam.look * cam.dist))
        c.SetViewUp(*cam.up)
        c.SetParallelProjection(False)
        c.SetViewAngle(2 * math.degrees(math.atan2(hh, cam.dist)))
        c.SetWindowCenter(cx / hw, cy / hh)
        return
    mid = cam.anchor + cam.right * cx + cam.up * cy
    c.SetFocalPoint(*mid)
    c.SetPosition(*(mid - cam.look * max(cam.dist, 10.0 * max(hw, hh))))
    c.SetViewUp(*cam.up)
    c.SetParallelProjection(True)
    c.SetParallelScale(hh)


def room_objects(prj, spec) -> list:
    """The rooms' walls (they are no building and no model), in a light grey."""
    from ..export import SceneObject

    try:
        from ..room_sheets import geometry

        return [SceneObject(i.name, np.asarray(i.tris, float).reshape(-1, 3),
                            np.arange(len(i.tris) * 3).reshape(-1, 3), color=(225, 222, 214))
                for i in geometry(prj, spec.items)]
    except Exception as e:
        _scene.note("rooms left out of a 3D picture", e)
        return []


_PICTURES: dict = {}  # the last few pictures, so typing a title does not draw the model again


def _picture(prj, spec, cam, rect, hid, plane, dpi):
    key = (id(prj), bool(spec.options.get("map")), _scene._fingerprint(prj), repr(sorted(prj.colors.items())), repr(spec.items), repr(hid),
           repr(plane), cam.eye.tobytes(), cam.look.tobytes(), cam.up.tobytes(), cam.perspective,
           tuple(round(v, 4) for v in rect), round(cam.k, 6), dpi,
           tuple((id(m), m.color) for m in prj.models), id(getattr(prj, "textures", None)),
           repr({k: id(v) for k, v in (getattr(prj, "textures", None) or {}).items()}),
           repr({b: {k: id(v) for k, v in d.items()} for b, d in prj.building_textures.items()}),
           repr({b: {k: id(v) for k, v in d.items()} for b, d in prj.building_face_textures.items()}),
           tuple(id(s) for s in prj.stickers), tuple(id(r) for r in getattr(prj, "rooms", None) or ()))
    if key not in _PICTURES:
        while len(_PICTURES) >= 4:
            _PICTURES.pop(next(iter(_PICTURES)))
        _PICTURES[key] = render(prj, spec, cam, rect, hid, plane, dpi)
    return _PICTURES[key]


# ---- the view kind --------------------------------------------------------------------------------------------------

def _setup(prj, spec, sc):
    return camera_for(prj, spec, sc), None


def draw_of(spec) -> str:
    d = spec.options.get("draw")
    return d if d in DRAWS else "lines"


def _build(ctx) -> None:
    prj, spec, cam = ctx.project, ctx.spec, ctx.proj
    if cam.perspective:
        ctx.scale_text = "Not to scale"
    saved = saved_view(prj, spec)
    sc, hid = scene_for(prj, spec, ctx.scene)
    plane = section_of(saved)
    T = _mapped_tris(cam, sc, plane)
    rect = view_rect(cam, T)
    if rect is None:
        return
    if cam.perspective:  # what is left of it once the empty edges are trimmed is as wide as asked for
        f = _pos(spec.options.get("width_mm"), WIDTH_MM) / (rect[2] - rect[0])
        ctx.proj = cam = replace(cam, k=cam.k * f)
        rect = tuple(v * f for v in rect)
    draw = draw_of(spec)
    now = settings.current()
    if draw != "lines" and not now.lines_only:
        try:
            img = _picture(prj, spec, cam, rect, hid, plane, now.picture_dpi)
            ctx.drawing.add(Picture(rect, img, "3D view"))
        except Exception as e:  # no graphics off the screen: lines are better than nothing
            _scene.note("the picture of a 3D view could not be made, drawn with lines", e)
            draw = "lines"
    if draw != "picture" or now.lines_only:
        _draw_lines(ctx, cam, sc, plane, T, rect)
    if cam.perspective:
        ctx.drawing.line("detail", [(rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3])],
                         closed=True)


def _title(ctx) -> str:
    saved = saved_view(ctx.project, ctx.spec)
    return str(saved["name"]).upper() if saved else "3D VIEW"


def extent(prj, spec):
    """(width, height) in metres of a parallel view of the whole design; a perspective has no scale: None."""
    sc = scene_for(prj, spec, _scene.gather(prj, spec.items))[0]
    cam = camera_for(prj, spec, sc)
    b = _scene_box(sc)
    if cam.perspective or b is None:
        return None
    c = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    p = cam.mapped(c)[:, :2]
    w, h = np.ptp(p, axis=0)
    return float(w), float(h)


VIEW3D = kinds.ViewKind("view3d", "3D view", _setup, _build, _title, extent=extent, listed=False)
_UNREGISTER = kinds.register_view_kind(VIEW3D)
