"""Khubaib: the scale figure that stands by the origin of a new design and says hi.

He is a flat cut-out (as SketchUp's people are) made from the PostTerra drawing of him in ``figures/khubaib.png``:
glasses, a navy PostTerra polo, khaki chinos, trainers, one hand in his pocket and a ruler in the other. The
drawing's white paper (and a ground shadow drawn under his feet: in the view he casts his own) is taken away and the
mesh follows his outline exactly (the paper is never drawn), so no see-through texture is needed and the view stays
fast. To change his look, put a new drawing on white paper in that file: he is measured from it (1.77 m from the top
of his hair to his soles, standing between his feet).

He goes into the design as a component that always faces the camera, so he can be selected, moved, copied, deleted,
saved and undone like any other component.

A festive theme dresses him in its festival's outfit (``figures/khubaib_<outfit>.png``, cut from the user's character
sheet by tools/festive_assets.py), in the view only: :func:`dressed` swaps the drawing of an untouched Khubaib, while
the design, its files and exports keep his polo. An outfit's picture has no hair line to measure him by under a hat,
so each outfit's full height (soles to the top of what he wears) is kept in ``figures/khubaib_outfits.json``: a
sharper copy of the same drawing drops in with no change; a different drawing needs its number measured again.

Sizes are in centimetres while cutting him out (y down from the top of his head, x = 0 between his feet)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sourcehash import code_bytes

NAME = "Khubaib"
SOURCE = "figure:khubaib"  # ModelObject.source of his model, so the window can find him
KIND = "Scale figure"  # ComponentDef.attributes["type"]
DESCRIPTION = "Scale figure, 1.77 m tall. He always turns to face you; delete him when you don't need him."
ART = Path(__file__).resolve().parent / "figures" / "khubaib.png"
FIGURES = ART.parent
OUTFITS = ("cny", "raya", "gawai", "halloween", "christmas")
FESTIVAL_GREETINGS = {
    "cny": "Gong Xi Fa Cai!",
    "raya": "Selamat Hari Raya! Maaf zahir dan batin.",
    "gawai": "Selamat Hari Gawai! Gayu guru, gerai nyamai!",
    "halloween": "Happy Halloween!",
    "christmas": "Merry Christmas!",
}
SPOT = (-2.0, -1.0)  # metres: where he stands in a new design (front-left of the origin)
HEAD_TOP = 1.77  # metres above his feet
MARGIN = 6  # px kept round him in his picture

# the drawing's colours
SKIN = (247, 199, 163)
HAIR = (30, 37, 65)
SHIRT, SHIRT_SHADE = (41, 61, 114), (33, 50, 96)
TROUSERS, TROUSERS_SHADE = (217, 189, 139), (196, 166, 116)
SHOE, SOLE = (139, 155, 180), (242, 243, 245)
RULER = (230, 233, 240)


# =========================================================================== the picture
def _biggest(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    parts, count = ndimage.label(mask)
    if count <= 1:
        return mask
    return parts == 1 + int(np.argmax(ndimage.sum(mask, parts, range(1, count + 1))))


def _span(mask: np.ndarray) -> int:
    cols = np.nonzero(mask.any(axis=0))[0]
    return int(cols[-1] - cols[0] + 1) if len(cols) else 0


def _without_ground_shadow(a: np.ndarray, him: np.ndarray) -> np.ndarray:
    """*him* without a flat light-grey shadow drawn on the ground under his feet: the main colour of his lowest rows,
    when it is a light grey that spreads wider than his feet, with its soft rim."""
    from scipy import ndimage

    rows = np.nonzero(him.any(axis=1))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    low = bottom - max(6, round(0.02 * (bottom - top)))
    colours, counts = np.unique(a[low:bottom][him[low:bottom]], axis=0, return_counts=True)
    shade = colours[int(np.argmax(counts))].astype(int)
    if shade.min() < 200 or np.ptp(shade) > 16:
        return him
    band = np.zeros_like(him)
    band[bottom - max(3, round(0.06 * (bottom - top))):] = True
    core = band & him & (np.abs(a.astype(int) - shade).max(axis=2) <= 6)
    feet = band & him & ~core.any(axis=1)[:, None]  # his rows above the shadow
    if _span(core) <= 1.15 * _span(feet):
        return him  # as wide as his feet: light soles, not a shadow
    lo = a.min(axis=2).astype(int)
    pale = (lo >= shade.min() - 8) & ((a.max(axis=2).astype(int) - lo) <= np.ptp(shade) + 6)  # the shadow and paper
    shadow = core | (ndimage.binary_dilation(core, iterations=3) & him & pale)
    return _biggest(him & ~shadow)


def outfit_or_everyday(outfit) -> str:
    """*outfit* when it is one of OUTFITS and its picture is there and opens; "" (his everyday look) for anything
    else (a picture cut short or replaced by something that is not a picture too)."""
    if not (isinstance(outfit, str) and outfit in OUTFITS):
        return ""
    path = FIGURES / f"khubaib_{outfit}.png"
    try:
        st = path.stat()
    except OSError:
        return ""
    return outfit if _opens(str(path), st.st_mtime_ns, st.st_size) else ""


@lru_cache(maxsize=16)
def _opens(path: str, _mtime: int, _size: int) -> bool:
    """The picture at *path* reads to the end (asked again when the file changes)."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.load()
    except (OSError, ValueError, SyntaxError):
        return False
    return True


def art_path(outfit: str = "") -> Path:
    """The drawing of him in *outfit* ("" his everyday PostTerra polo)."""
    outfit = outfit_or_everyday(outfit)
    return FIGURES / f"khubaib_{outfit}.png" if outfit else ART


@lru_cache(maxsize=1)
def _heights() -> dict:
    try:
        heights = json.loads((FIGURES / "khubaib_outfits.json").read_text(encoding="utf-8"))["heights"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return heights if isinstance(heights, dict) else {}


def full_height(outfit: str = "") -> float:
    """Metres from his soles to the top of what he wears in *outfit* (his own 1.77 m in his everyday look)."""
    outfit = outfit_or_everyday(outfit)
    h = _heights().get(outfit) if outfit else None
    return float(h) if isinstance(h, (int, float)) and not isinstance(h, bool) and 1.0 < h < 3.0 else HEAD_TOP


def cutout(outfit: str = "") -> tuple:
    """(rgb, him): his drawing (in *outfit*) cropped round him, (H, W, 3) uint8, and the (H, W) bool mask of his
    pixels (see :func:`cut_picture`)."""
    return _cutout(outfit_or_everyday(outfit))


@lru_cache(maxsize=8)
def _cutout(outfit: str) -> tuple:
    """Cut once and kept on disk: cutting him out took 0.6 s of every start (scipy's image tools included)."""
    files = cut_files(outfit)
    for f in files:
        try:
            with np.load(f) as kept:
                return np.array(kept["rgb"]), np.array(kept["him"])
        except Exception:  # not there, or a damaged file: cut him again
            continue
    rgb, him = cut_now(outfit)
    for f in files[1:]:  # the user's own app data (a packaged app's folder may not be writable)
        if save_cutout(f, rgb, him):
            for old in f.parent.glob(f.name.split("-")[0] + "-*.npz"):  # cut-outs of an older drawing or code
                if old.name != f.name:
                    try:
                        old.unlink()
                    except OSError:
                        pass
    return rgb, him


def cut_now(outfit: str = "") -> tuple:
    """:func:`cut_picture` of his drawing in *outfit*, never kept."""
    from PIL import Image

    return cut_picture(np.asarray(Image.open(art_path(outfit)).convert("RGB")))


def cut_files(outfit: str = "") -> list:
    """Where his cut-out in *outfit* may be kept: cut ahead in a packaged app (read only), then the user's own app
    data. The name carries a fingerprint of his drawing and of this file (the code that cuts him), so a kept
    cut-out never outlives either."""
    import hashlib

    outfit = outfit_or_everyday(outfit)
    h = hashlib.sha1(b"khubaib cut-out 1")
    h.update(code_bytes(Path(__file__)))  # the .pyc in a packaged app: its stored source hash
    try:
        h.update(art_path(outfit).read_bytes())
    except OSError:
        h.update(str(art_path(outfit)).encode())
    name = f"{outfit or 'everyday'}-{h.hexdigest()[:16]}.npz"
    files = [FIGURES / "cut" / name]
    try:
        from .ui.store import app_data_dir

        files.append(app_data_dir() / "figure_cutouts" / name)
    except Exception:  # no app data folder: cut each time
        pass
    return files


def save_cutout(path: Path, rgb: np.ndarray, him: np.ndarray) -> bool:
    """Keep a cut-out at *path* (written whole, then put in place, so a half-written file is never read)."""
    import os

    path = Path(path)
    tmp = path.with_name(path.stem + ".part.npz")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, rgb=rgb, him=him)
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def cut_picture(a: np.ndarray) -> tuple:
    """(rgb, him): the drawing *a* ((H, W, 3) uint8, on white paper) cropped round him, and the (H, W) bool mask of
    his pixels.

    The paper is the white that reaches the edge of the drawing, plus big white gaps inside (between an arm and his
    side, between his legs). His edge pixels, part paper where the drawing was smoothed, are cleaned: mostly-paper ones
    go, half ones take the colour just inside them. Outside him the picture repeats his edge colours, so the view's
    texture smoothing never mixes white in at his outline."""
    from scipy import ndimage

    a = np.asarray(a, np.uint8)
    lo = a.min(axis=2).astype(int)
    paper = (lo >= 244) & ((a.max(axis=2).astype(int) - lo) <= 12)  # off-white too; light-grey soles (242) stay
    lab, n = ndimage.label(paper)
    ids = np.arange(1, n + 1)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    size = np.asarray(ndimage.sum(paper, lab, ids))
    him = _biggest(~np.isin(lab, ids[np.isin(ids, edge) | (size >= 300)]))
    him = _without_ground_shadow(a, him)
    # his edge: how much of each edge pixel is him, against the colour of the nearest pixel well inside him
    core = ndimage.binary_erosion(him, iterations=4)  # the drawing's smoothing is up to 4 px wide
    _, (iy, ix) = ndimage.distance_transform_edt(~core, return_indices=True)
    inner = a[iy, ix].astype(float)
    room = 255.0 - inner
    use = room > 24.0  # channels where his colour is far enough from white to tell
    share = np.where(use, np.clip((255.0 - a) / np.maximum(room, 1.0), 0.0, 1.5), 0.0).sum(axis=2)
    alpha = np.where(use.any(axis=2), share / np.maximum(use.sum(axis=2), 1), 1.0)
    rim = him & ~core
    rgb = a.copy()
    soft = rim & (alpha >= 0.5) & (alpha < 0.85)
    rgb[soft] = inner[soft].astype(np.uint8)
    him = core | (rim & (alpha >= 0.5))
    white = him & (lo >= 250)  # paper white is never his edge: white specks the cleaning opened go too
    lab, n = ndimage.label(white)
    opened = np.unique(lab[white & ndimage.binary_dilation(~him)])
    him = _biggest(him & ~np.isin(lab, opened[opened > 0]))
    ys, xs = np.nonzero(him)
    y0, y1 = max(int(ys.min()) - MARGIN, 0), min(int(ys.max()) + 1 + MARGIN, a.shape[0])
    x0, x1 = max(int(xs.min()) - MARGIN, 0), min(int(xs.max()) + 1 + MARGIN, a.shape[1])
    rgb, him = rgb[y0:y1, x0:x1], him[y0:y1, x0:x1].copy()
    _, (iy, ix) = ndimage.distance_transform_edt(~him, return_indices=True)
    return np.ascontiguousarray(rgb[iy, ix]), him


def picture(outfit: str = "") -> np.ndarray:
    """(H, W, 3) uint8: Khubaib (in *outfit*), his edge colours spread over the paper (the outside never shows: the
    mesh follows his outline)."""
    return cutout(outfit)[0]


@lru_cache(maxsize=8)
def _frame(outfit: str = "") -> tuple:
    """(px per cm, x of the middle between his feet, y of the top of what he wears), in px of his picture."""
    him = cutout(outfit)[1]
    rows = np.nonzero(him.any(axis=1))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    soles = him[bottom - max(2, round(0.02 * (bottom - top))):bottom]
    cols = np.nonzero(soles.any(axis=0))[0]
    return (bottom - top) / (full_height(outfit) * 100.0), (int(cols[0]) + int(cols[-1]) + 1) / 2.0, float(top)


def canvas(outfit: str = "") -> tuple:
    """x0, y0, x1, y1 of his picture in cm."""
    outfit = outfit_or_everyday(outfit)
    ppc, mid, top = _frame(outfit)
    h, w = cutout(outfit)[1].shape
    return (-mid / ppc, -top / ppc, (w - mid) / ppc, (h - top) / ppc)


def outline(outfit: str = ""):
    """His outline (a shapely polygon, in cm, y down): the edge of his pixels, a hair outside them."""
    return _outline(outfit_or_everyday(outfit))


@lru_cache(maxsize=8)
def _outline(outfit: str):
    import contourpy
    import shapely
    from shapely.geometry import Polygon

    ppc, mid, top = _frame(outfit)
    gen = contourpy.contour_generator(z=np.pad(cutout(outfit)[1], 1).astype(float),
                                      fill_type=contourpy.FillType.OuterOffset)
    polys = []
    for pts, offs in zip(*gen.filled(0.5, 2.0)):
        # padded index p is pixel p - 1, whose centre is at p - 0.5 along the picture
        rings = [np.column_stack([(r[:, 0] - 0.5 - mid) / ppc, (r[:, 1] - 0.5 - top) / ppc])
                 for r in (pts[offs[i]:offs[i + 1]] for i in range(len(offs) - 1))]
        polys.append(Polygon(rings[0], rings[1:]))
    shape = max(shapely.get_parts(shapely.union_all(polys)), key=lambda g: g.area)
    px = 1.0 / ppc
    return shapely.simplify(shape, 0.5 * px).buffer(0.5 * px, join_style="mitre", mitre_limit=2.0)


@lru_cache(maxsize=8)
def _mesh(outfit: str = ""):
    import shapely

    from .outlines import triangulate_polygon

    x0, y0, x1, y1 = canvas(outfit)
    shape = outline(outfit)
    feet = shape.bounds[3]  # the bottom of his soles' outline stands on z = 0
    flipped = shapely.transform(shape, lambda c: np.column_stack([c[:, 0], feet - c[:, 1]]))  # (x, up) in cm
    parts = list(getattr(flipped, "geoms", [flipped]))
    tris = np.vstack([triangulate_polygon(p) for p in parts if p.area > 1.0])  # counter-clockwise: faces -y (front)
    flat = tris.reshape(-1, 2)
    xy, inverse = np.unique(np.round(flat, 6), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int64)
    vertices = np.column_stack([xy[:, 0] / 100.0, np.zeros(len(xy)), xy[:, 1] / 100.0])
    uv = np.column_stack([(xy[:, 0] - x0) / (x1 - x0), 1.0 - ((feet - xy[:, 1]) - y0) / (y1 - y0)])
    return vertices, faces, uv


def mesh_part(outfit: str = ""):
    """loaders.MeshPart: his outline as triangles in his own axes (feet on z = 0, facing -y), with his picture (in
    *outfit*; "" his everyday look)."""
    from .loaders import MeshPart

    outfit = outfit_or_everyday(outfit)
    v, f, uv = _mesh(outfit)
    return MeshPart(vertices=v.copy(), faces=f.copy(), uv=uv.copy(), image=picture(outfit), name=NAME)


def dressed(objs: list, prj, outfit: str) -> list:
    """*objs* (SceneObjects from ``prj.model_objects()``) with every untouched Khubaib drawn in *outfit*: his outfit's
    outline and picture at his own place, size and turn. Only the view's drawing changes: *prj* is never touched, so
    the design, its files and exports keep his everyday polo. A Khubaib that was painted or changed into other parts
    keeps his look; "" (or an unknown outfit) gives *objs* back as they are."""
    from dataclasses import replace

    outfit = outfit_or_everyday(outfit)
    if not outfit:
        return objs
    models = {m.id: m for m in prj.models if worn(m, outfit)}
    if not models:
        return objs
    uv = _mesh(outfit)[2]
    out = []
    for o in objs:
        m = models.get(getattr(o, "model_id", None))
        if m is None:
            out.append(o)
            continue
        vertices, faces = view_mesh(m, outfit)
        out.append(replace(o, vertices=vertices, faces=faces, uv=uv.copy(), image=picture(outfit), instance=None,
                           source=None))
    return out


def view_mesh(model, outfit: str) -> tuple:
    """(V, F) in world coordinates as the view draws *model* under a theme whose Khubaib wears *outfit*: the outfit's
    outline at his place, size and turn when he wears it (see :func:`worn`), else the model's own mesh. For what the
    view adds round him: his shadow, the Hidden line edges."""
    outfit = worn(model, outfit)
    if not outfit:
        return model.world_mesh()
    v, f, _uv = _mesh(outfit)
    faces = np.ascontiguousarray(f[:, ::-1]) if model.mirrored else f.copy()  # mirrored: faces turned round
    return model._to_world(v), faces.astype(np.int64)


def view_bounds(model, outfit: str) -> tuple:
    """(min xyz, max xyz) of *model* as the view draws it (the costume's, when he wears one): the selection box."""
    if not worn(model, outfit):
        return model.bounds()
    v = view_mesh(model, outfit)[0]
    return v.min(axis=0), v.max(axis=0)


def outfit_changes(prj, drawn: str, outfit: str) -> bool:
    """Whether the view of *prj* changes when Khubaib's outfit goes from *drawn* to *outfit*: only when a Khubaib in
    the design wears one of them (nobody there, or only painted ones, means nothing to redraw)."""
    return any(worn(m, drawn) != worn(m, outfit) for m in figures(prj))


# =========================================================================== in a design
def figures(prj) -> list:
    """His models in the design (there may be copies)."""
    return [m for m in prj.models if m.source == SOURCE]


def worn(model, outfit: str) -> str:
    """The outfit *model* is drawn in under a theme whose Khubaib wears *outfit*: *outfit* for an untouched Khubaib
    (his one drawing, never painted), "" (his own look) for one the user painted or changed, or anything else."""
    outfit = outfit_or_everyday(outfit)
    if not outfit or getattr(model, "source", None) != SOURCE or model.color is not None or len(model.parts) != 1:
        return ""
    part = model.parts[0]  # the Paint Bucket swaps in a part with a colour (and its own picture or none)
    if part.color is not None or part.image is None or len(part.faces) != len(_mesh("")[1]):
        return ""
    return outfit


def head_point(model, outfit: str = "") -> np.ndarray:
    """A point just above his head (above what he wears in *outfit*), in world coordinates (where the speech
    bubble's tail points)."""
    return np.asarray(model.matrix, float) @ np.array([0.0, 0.0, full_height(outfit) + 0.12, 1.0])


def spot_beside(prj) -> tuple:
    """Where he stands when added to a design: front-left of everything in it (by the origin when empty)."""
    lo = None
    for b in prj.buildings:
        x, y, *_ = b.polygon.bounds
        z = float(getattr(b, "base_z", 0.0) or 0.0)
        lo = np.array([x, y, z]) if lo is None else np.minimum(lo, [x, y, z])
    for m in prj.models:
        if m.source == SOURCE:
            continue
        mlo, _ = m.bounds()
        lo = np.asarray(mlo, float) if lo is None else np.minimum(lo, mlo)
    if lo is None:
        return (SPOT[0], SPOT[1], 0.0)
    return (float(lo[0]) - 2.0, float(lo[1]) - 1.0, float(lo[2]))


def add_figure(prj, position=None, undo: bool = True):
    """Put Khubaib in the design at *position* (x, y, z of his feet; default beside everything), as a copy of his
    component, which always faces the camera. One undo step, or none with undo=False (a new design starts with him).
    Returns (group, model)."""
    from .groups import ComponentDef, content_signature
    from .project import ModelObject

    x, y, z = spot_beside(prj) if position is None else (float(c) for c in position)
    axes = np.eye(4)
    axes[:3, 3] = (x, y, z)
    d = next((d for d in prj.definitions if d.attributes.get("type") == KIND and d.content.get("models")), None)
    kept = len(prj._undo)
    if d is not None:
        g = prj.place_component(d.name, axes)
        model = prj.model(g.models[0]) if g.models else None
    else:
        if undo:
            prj.checkpoint()
        model = ModelObject(id=prj._next_model_id(), name=NAME, parts=[mesh_part()], matrix=axes.copy(),
                            layer=prj.current_layer, source=SOURCE)
        prj.models.append(model)
        d = ComponentDef(name=prj.unique_definition_name(NAME), description=DESCRIPTION, face_camera=True,
                         shadows_face_sun=True, attributes={"type": KIND})
        prj.definitions.append(d)
        g = prj._new_group([], [model.id], None, definition=d.name, axes=axes.copy())
        d.content = prj._pack(g.id)
        d.signature = content_signature(d.content)
        prj._after_group_change()
    if not undo:
        del prj._undo[kept:]
    return g, model


# =========================================================================== what he says
def greeting(hour: int | None = None, outfit: str = "") -> tuple:
    """(title, words) of his hello for a new design; *hour* (0-23) picks good morning / afternoon / evening.
    Dressed for a festival (*outfit*), he wishes the festival's greeting instead."""
    rest = ("Draw on the ground to start your first building, or pick a ready house, shophouse or office in "
            "☰ Tools › Designs. I'm 1.77 m tall, so you can see how big things are.")
    if outfit in FESTIVAL_GREETINGS:
        return ("Hi! I'm Khubaib 👋", f"{FESTIVAL_GREETINGS[outfit]} Welcome to your new design! {rest}")
    if hour is None:
        import datetime

        hour = datetime.datetime.now().hour
    part = "Good morning" if 4 <= hour < 12 else "Good afternoon" if 12 <= hour < 18 else "Good evening"
    return ("Hi! I'm Khubaib 👋", f"{part}, and welcome to your new design! {rest}")

