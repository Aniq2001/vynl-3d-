"""Survey on drawing sheets (no Qt): the Long profile view kind and survey points / contours on site plans.

* View kind ``profile`` ("Long profile"): ``spec.options`` = ``{"profile": id, "exaggeration": 1 | 2 | 5 | 10,
  "step": 1.0}``. The ground line along the profile's path over its terrain (``survey/profile.sample_profile``),
  a grid with chainage ("0+020") and height labels, the path's points marked P1, P2... with their heights.
  Horizontal scale = ``spec.scale``, vertical = ``spec.scale / exaggeration``. A deleted profile (or a path off
  every terrain) draws nothing, so the sheet shows "Nothing to draw in this view.".
* Site plan contributor: survey points as small crosses (``detail``) with "ID height" (``text``); contours on
  ``detail``, index contours on ``outline`` with their height along them. Items on a hidden layer are left out.
* ``add_profile_sheet(prj, profile_id)``: a new sheet with that profile's view, paper and scale picked to fit
  (one undo step).

Nothing is registered on import: ``register()`` does it (idempotent), called by the main window at start-up only
while ``features.enabled("survey")`` (ui/survey_tools.py ``_init_survey_tools``) and by ``add_profile_sheet``. The
sheets package has no plug-in loader. A whole-design site plan draws all the survey; a site plan of chosen items
clips the survey to those items' box plus a margin (the sheets API has no note hook for contributors, so nothing
says points were left out).
"""
from __future__ import annotations

import math

import numpy as np

from ..sheets import kinds, linework
from ..sheets.drawing import INK
from . import model as sm

EXAGGERATIONS = (1, 2, 5, 10)
TEXT_H = 1.8  # mm, labels
CROSS = 0.6  # mm, half the arm of a survey point's cross
GRID_RGB = (150, 150, 150)
CONTOUR_RGB = (138, 90, 43)


# ---- helpers --------------------------------------------------------------------------------------------------------

def _layer_shown(prj, name) -> bool:
    layers = list(getattr(prj, "layers", []))
    lay = next((x for x in layers if x.name == name), None)
    if lay is None:
        lay = next((x for x in layers if str(x.name).lower() == str(name).lower()), None)
    return lay is None or bool(lay.visible)


def _nice(x: float) -> float:
    """The smallest 1, 2 or 5 times a power of ten that is at least *x*."""
    if not (x > 0 and math.isfinite(x)):
        return 1.0
    e = 10.0 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x * (1 - 1e-9):
            return m * e
    return 10 * e


def _profile(prj, pid):
    for p in sm.profiles_from_dicts(getattr(prj, "profiles", [])):
        if p.id == pid:
            return p
    return None


def _exaggeration(v, default=1) -> int:
    try:
        v = int(v)
    except (TypeError, ValueError):
        return default
    return v if v in EXAGGERATIONS else default


def _step(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 1.0
    return v if v > 0 and math.isfinite(v) else 1.0


def _terrain_mesh(prj, profile):
    """(V, F) world mesh of the profile's terrain (its own, else the first one the path meets), or None."""
    from ..ui.sandbox_tools import is_terrain

    terrains = [m for m in getattr(prj, "models", []) if is_terrain(m)]
    own = next((m for m in terrains if m.id == profile.terrain_id), None)
    if own is not None:
        return own.world_mesh()
    meshes = [(m.id, *m.world_mesh()) for m in terrains]
    from .profile import first_terrain_under

    key = first_terrain_under(meshes, profile.path)
    return next(((V, F) for k, V, F in meshes if k == key), None)


def profile_data(prj, profile, step=1.0):
    """The sampled profile (survey/profile.ProfileData), or None without a terrain under the path."""
    from .profile import sample_profile

    mesh = _terrain_mesh(prj, profile)
    if mesh is None:
        return None
    V, F = mesh
    if not len(F):
        return None
    data = sample_profile(V, F, profile.path, step)
    return data if np.isfinite(data.z).any() else None


def _chainage(c: float, step: float) -> str:
    dec = 0 if step >= 1 else (1 if step >= 0.1 else 2)
    c = round(c, dec)
    km = int(c // 1000)
    m = c - km * 1000
    return f"{km}+{m:0{4 + dec if dec else 3}.{dec}f}"


# ---- Long profile view ----------------------------------------------------------------------------------------------

def _profile_setup(prj, spec, sc):
    return linework.Projection.side((0.0, 0.0, 0.0), (0.0, 1.0), spec.scale), None  # right = +X, up = Z


def _profile_build(ctx) -> None:
    opts = ctx.spec.options or {}
    p = _profile(ctx.project, opts.get("profile"))
    if p is None:
        return
    ex = _exaggeration(opts.get("exaggeration"), _exaggeration(p.exaggeration))
    data = profile_data(ctx.project, p, _step(opts.get("step")))
    if data is None:
        return
    d = ctx.drawing
    kx = 1000.0 / ctx.scale
    ky = kx * ex
    ch, z = np.asarray(data.chainage, float), np.asarray(data.z, float)
    L = float(ch[-1])
    ok = np.isfinite(z)
    zmin, zmax = float(z[ok].min()), float(z[ok].max())
    hstep = _nice(16.0 / kx)  # a chainage label every 16 mm or more
    vstep = _nice(6.0 / ky)  # a height line every 6 mm or more
    datum = math.floor(zmin / vstep + 1e-9) * vstep
    top = math.ceil(zmax / vstep - 1e-9) * vstep
    if top <= datum:
        top = datum + vstep
    W, H = L * kx, (top - datum) * ky

    # grid
    n_h = int(math.floor(L / hstep + 1e-9))
    for i in range(n_h + 1):
        c = i * hstep
        x = c * kx
        if 0 < c < L - 1e-9:
            d.line("detail", [[x, 0.0], [x, H]], rgb=GRID_RGB)
        d.text("text", (x, -1.5), _chainage(c, hstep), TEXT_H, valign="top")
    if L - n_h * hstep > 1e-6:
        d.text("text", (W, -1.5 - TEXT_H * 1.8), _chainage(L, hstep / 10), TEXT_H, valign="top")
    n_v = int(round((top - datum) / vstep))
    for j in range(n_v + 1):
        y = j * vstep * ky
        if 0 < j < n_v:
            d.line("detail", [[0.0, y], [W, y]], rgb=GRID_RGB)
        d.text("text", (-1.5, y), f"{datum + j * vstep:.2f}", TEXT_H, align="right")
    d.line("detail", [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]], closed=True)

    # ground line, split where the path leaves the terrain
    pts = np.column_stack([ch * kx, (z - datum) * ky])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        d.line("outline", pts[a:b])

    # the path's points
    for n, (vc, vz) in enumerate(zip(data.vertex_chainage, data.vertex_z), 1):
        x = float(vc) * kx
        d.text("text", (x, H + 1.5), f"P{n}", TEXT_H, valign="bottom")  # a row of names above the grid
        if np.isfinite(vz):
            gy = (float(vz) - datum) * ky
            d.line("detail", [[x, 0.0], [x, H]], rgb=GRID_RGB)
            d.line("detail", [[x, 0.0], [x, gy]])
            # the height up the line, on its inner side (rotated 90: "top" is right of the anchor)
            right = x < W - 1e-6
            d.text("text", (x + (0.6 if right else -0.6), 1.0), f"{vz:.2f}", TEXT_H, angle=90.0, align="left",
                   valign="top" if right else "bottom")

    vscale = ctx.scale / ex
    d.text("text", (0.0, -1.5 - TEXT_H * 3.6),
           f"Horizontal 1:{ctx.scale}   Vertical 1:{vscale:g}   Datum {datum:.2f}", TEXT_H, align="left",
           valign="top", rgb=INK)


def _profile_title(ctx) -> str:
    p = _profile(ctx.project, (ctx.spec.options or {}).get("profile"))
    return "LONG PROFILE" if p is None else f"LONG PROFILE {p.name}"


def _has_profiles(prj) -> bool:
    return bool(sm.profiles_from_dicts(getattr(prj, "profiles", [])))


def _profile_new_options(prj, items) -> dict:
    """A new Long profile view shows the design's first profile (the sheets selection holds no profiles)."""
    profiles = sm.profiles_from_dicts(getattr(prj, "profiles", []))
    if not profiles:
        return {}
    p = profiles[0]
    return {"profile": p.id, "exaggeration": _exaggeration(p.exaggeration), "step": 1.0}


def _profile_extent(prj, spec):
    """(length, height x exaggeration) in metres, for the suggested scale and Fit; None with nothing to draw."""
    opts = spec.options or {}
    p = _profile(prj, opts.get("profile"))
    data = None if p is None else profile_data(prj, p, _step(opts.get("step")))
    if data is None:
        return None
    z = data.z[np.isfinite(data.z)]
    ex = _exaggeration(opts.get("exaggeration"), _exaggeration(p.exaggeration))
    return float(data.chainage[-1]), max(float(z.max() - z.min()), 1.0) * ex


PROFILE = kinds.ViewKind("profile", "Long profile", _profile_setup, _profile_build, _profile_title,
                         available=_has_profiles, new_options=_profile_new_options, extent=_profile_extent)


# ---- site plan contributor ------------------------------------------------------------------------------------------

def _readable(angle: float) -> float:
    """An angle in degrees turned by 180 when needed so text never reads upside down: (-90, 90]."""
    a = (angle + 180.0) % 360.0 - 180.0
    if a > 90.0:
        a -= 180.0
    elif a <= -90.0:
        a += 180.0
    return a


def _extent(ctx):
    """(x0, y0, x1, y1) world XY the survey is clipped to, or None (draw it all).

    A view of the whole design (no item selection) draws every survey point and contour: they are part of the
    design and the view grows to hold them. A view that names items keeps to those items' box, with a margin of
    10 % (5 m at least)."""
    if not ctx.spec.items:
        return None
    parts = [i.tris for i in ctx.scene.items if len(i.tris)]
    if not parts:
        return None
    p = np.concatenate([np.asarray(t, float).reshape(-1, 3) for t in parts])
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        return None
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    m = max(0.1 * float((hi - lo).max()), 5.0)
    return lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m


def _clip_line(pts, box):
    """The pieces of polyline *pts* (N, 3) inside *box* (x0, y0, x1, y1), as (M, 2) world XY arrays."""
    if box is None:
        return [np.asarray(pts, float)[:, :2]]
    p = np.asarray(pts, float)
    x0, y0, x1, y1 = box
    xy = p[:, :2]
    if ((xy >= (x0, y0)) & (xy <= (x1, y1))).all():
        return [xy]
    if xy[:, 0].max() < x0 or xy[:, 0].min() > x1 or xy[:, 1].max() < y0 or xy[:, 1].min() > y1:
        return []
    from shapely import clip_by_rect
    from shapely.geometry import LineString

    g = clip_by_rect(LineString(xy), x0, y0, x1, y1)
    geoms = getattr(g, "geoms", [g])
    return [np.asarray(q.coords, float)[:, :2] for q in geoms if not q.is_empty and len(q.coords) >= 2]


def site_extent(prj, spec):
    """(x0, y0, x1, y1) world XY of the survey a whole-design site plan draws, so its scale and Fit cover it; None
    for a view of chosen items (it keeps to those) or with no visible survey."""
    if spec.items:
        return None
    parts = [np.asarray(pts, float)[:, :2] for c in sm.contours_from_dicts(getattr(prj, "contours", []))
             if _layer_shown(prj, c.layer) for _lv, pts in c.lines if len(pts)]
    parts += [np.asarray(s.xyz, float)[:, :2] for s in sm.survey_points_from_dicts(getattr(prj, "survey_points", []))
              if _layer_shown(prj, s.layer) and len(s.xyz)]
    if not parts:
        return None
    p = np.concatenate(parts)
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        return None
    lo, hi = p.min(0), p.max(0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def draw_on_site(ctx) -> None:
    from .contours import is_index_level

    prj, d = ctx.project, ctx.drawing
    box = _extent(ctx)
    for c in sm.contours_from_dicts(getattr(prj, "contours", [])):
        if not _layer_shown(prj, c.layer):
            continue
        for lv, pts in c.lines:
            index = is_index_level(lv, c.interval, c.index_every)
            for piece in _clip_line(pts, box):
                v = ctx.to_view(piece)
                if not index:
                    d.line("detail", v, rgb=CONTOUR_RGB)
                    continue
                d.line("outline", v, rgb=CONTOUR_RGB)
                seg = np.diff(v, axis=0)
                ln = np.hypot(seg[:, 0], seg[:, 1])
                if not len(ln) or not ln.max() > 0:
                    continue
                i = int(np.argmax(ln))
                mid = (v[i] + v[i + 1]) / 2
                ang = _readable(math.degrees(math.atan2(seg[i, 1], seg[i, 0])))
                d.text("text", mid, f"{lv:.2f}", TEXT_H, angle=ang, valign="bottom", rgb=CONTOUR_RGB)
    for s in sm.survey_points_from_dicts(getattr(prj, "survey_points", [])):
        if not _layer_shown(prj, s.layer) or not len(s.xyz):
            continue
        xyz_all = np.asarray(s.xyz, float)
        keep = np.arange(len(xyz_all))
        if box is not None:
            x0, y0, x1, y1 = box
            keep = np.flatnonzero((xyz_all[:, 0] >= x0) & (xyz_all[:, 0] <= x1)
                                  & (xyz_all[:, 1] >= y0) & (xyz_all[:, 1] <= y1))
        if not len(keep):
            continue
        v = ctx.to_view(xyz_all[keep])
        for k, p in zip(keep, v):
            x, y = float(p[0]), float(p[1])
            d.line("detail", [[x - CROSS, y], [x + CROSS, y]])
            d.line("detail", [[x, y - CROSS], [x, y + CROSS]])
            label = f"{s.ids[k]} {xyz_all[k, 2]:.2f}"
            if s.show_codes and s.codes[k]:
                label += f" {s.codes[k]}"
            d.text("text", (x + 1.0, y + 0.4), label, TEXT_H, align="left", valign="bottom")


# ---- registration ---------------------------------------------------------------------------------------------------

_UNREG: list = []


def unregister() -> None:
    """Take the profile view kind and the site plan contributor away (twice is harmless)."""
    while _UNREG:
        _UNREG.pop()()


def register():
    """Register the profile view kind and the site plan contributor once; returns unregister."""
    if not _UNREG:
        _UNREG.extend([kinds.register_view_kind(PROFILE), kinds.register_contributor(("site",), draw_on_site, extent=site_extent)])
    return unregister


# ---- a profile sheet ------------------------------------------------------------------------------------------------

def _fit(prj, profile, ex):
    """(paper, scale) for the profile on a landscape sheet: the smallest paper where it fits at 1:500 or nearer,
    else the smallest where it fits at all, else A0 at the coarsest scale."""
    from ..sheets.layout import view_area
    from ..sheets.model import SCALES, Sheet

    data = profile_data(prj, profile)
    if data is None:
        L = float(np.hypot(*np.diff(profile.path, axis=0).T).sum())
        hm = 10.0
    else:
        z = data.z[np.isfinite(data.z)]
        L, hm = float(data.chainage[-1]), max(float(z.max() - z.min()), 1.0)
    margin = 40.0  # labels round the grid and the title band
    fits = []
    for paper in ("A3", "A2", "A1", "A0"):
        x0, y0, x1, y1 = view_area(Sheet(paper=paper, landscape=True))
        for s in SCALES:
            if L * 1000.0 / s + margin <= x1 - x0 and hm * ex * 1000.0 / s + margin <= y1 - y0:
                fits.append((paper, s))
                break
    for paper, s in fits:
        if s <= 500:
            return paper, s
    return fits[0] if fits else ("A0", SCALES[-1])


def add_profile_sheet(project, profile_id) -> dict:
    """A new sheet with the profile's Long profile view, added to the project (one undo step); its dict."""
    register()
    from ..sheets import store
    from ..sheets.model import Sheet, ViewSpec, sheet_to_dict

    p = _profile(project, profile_id)
    if p is None:
        raise ValueError("That profile is not in this design any more.")
    ex = _exaggeration(p.exaggeration)
    paper, scale = _fit(project, p, ex)
    sheets = store.sheets_of(project)
    used = {s.name for s in sheets}
    name = base = f"Long profile {p.name}"
    n = 2
    while name in used:
        name, n = f"{base} ({n})", n + 1
    sheet = Sheet(name=name, paper=paper, landscape=True, title=f"LONG PROFILE {p.name}",
                  number=str(len(sheets) + 1),
                  views=[ViewSpec("profile", scale, options={"profile": p.id, "exaggeration": ex, "step": 1.0})])
    store.set_sheets(project, sheets + [sheet])
    return sheet_to_dict(sheet)
