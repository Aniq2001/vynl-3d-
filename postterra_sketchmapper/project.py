"""The working state of one job: buildings, imported 3D models, layers, textures and stickers
(plus, for now, the point cloud / mesh file the outlines came from)."""
from __future__ import annotations

import copy
import io
import itertools
import json
import math
import os
import shutil
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity, wkt
from shapely.geometry.polygon import orient

from . import compact as compacting
from . import animation as anim_engine
from . import dimensions as dims
from . import round_dims  # noqa: F401 - teaches dimensions.py the radius, diameter and angle kinds
from . import depth_order
from . import dims_follow
from . import door_holes
from . import export as exp
from . import features
from . import lighting as scene_lighting
from . import lines3d
from . import mapphoto
from . import copy_rows, panel_data
from . import pbr_materials as pbr_mat
from . import scans
from . import realism as realism_mod
from . import storeys as st_mod
from . import units as units_mod
from .geo import GeoFrame, Location
from .groups import ComponentDef, Group, GroupOps, content_signature
from .loaders import MODEL_EXTS, OWN_EXTS, MeshModel, MeshPart, OutlineFile, PointCloud, load_file, load_mesh
from .modeling import bend_edge, edge_geometry, push_pull_polygon, rotate_xy
from . import opening_fit
from .solid import ROOF_EDGE_THICKNESS, FaceError, Solid, _polygons
from . import group_tags
from .storeys import Storey
from .outlines import (FLOOR, ROOF, WALL, Building, BuildingMesh, GroundModel, OutlineParams, extrude_buildings,
                       outlines_from_mesh, outlines_from_points)
from .wrap import wrap_decal
from .texturing import Decal, box_uv, make_decal, surface_kinds

KIND_NAMES = {WALL: "walls", ROOF: "roof", FLOOR: "floor"}
NAME_KINDS = {v: k for k, v in KIND_NAMES.items()}

DEFAULT_COLORS = {WALL: (255, 255, 255), ROOF: (255, 255, 255), FLOOR: (110, 110, 110)}  # a new block is white
OLD_COLORS = {WALL: (222, 214, 200), ROOF: (150, 82, 66), FLOOR: (110, 110, 110)}  # a file that names no colours
UNDO_LIMIT = 50

PROJECT_EXT = ".ptsm"  # new project files
MAX_MAP_SIZE = 10000.0  # metres: the largest Map size (the satellite map under the design, Location window)
LEGACY_PROJECT_EXTS = (".vynl",)  # still open
PROJECT_VERSION = 3
# Every top-level key of project.json that save() writes or open() reads. Any other key in a file (written by a copy
# with more features) is kept in Project.extra_doc and written back unchanged. A later feature that reads a new
# top-level key must add it here, or it would be kept AND written by that feature.
KNOWN_KEYS = frozenset({
    "version", "source", "title", "description", "up_axis", "bin_layout", "offset", "location", "earth_dz",
    "map_size", "map_terrain", "map_round_photo", "axes", "outline_params", "buildings", "built_3d", "colors", "textures",
    "building_textures", "building_face_textures", "geotiff_follow_surfaces", "auto_geotiff_follow",
    "stickers", "layers", "current_layer", "tag_folders", "fog", "annotations", "text_labels", "scenes",
    "animation_settings", "models",
    "groups", "definitions", "dimensions", "guides", "guide_points", "scan_turn", "attached", "compact", "sheets",
    "survey_points", "contours", "profiles", "rooms",
    "display_unit", "storeys", "active_storey_id",
    "pbr_overrides", "scene_lights", "lighting_preset",
    "section_planes", "section_plane", "section_fill_enabled", "section_fill_color",
    "ifc_types", "ifc_seed", "report_prices", "more_scans", "soft_models", "materials", "realism",
    "panel_data",
})
DEFAULT_SECTION_FILL_COLOR = "#262b33"
DEFAULT_LAYER = "0"
LAYER_DASHES = ("Default", "Dashed", "Dotted", "Dash-Dot", "Long Dash")
LAYER_PALETTE = [(231, 111, 81), (42, 157, 143), (233, 196, 106), (69, 123, 157), (244, 162, 97),
                 (138, 106, 176), (106, 153, 78), (214, 110, 140), (96, 165, 205), (190, 140, 90)]
MODEL_GAP = 2.0  # metres between the scene and a newly imported model
STICKER_MODEL_GROW = 0.1  # a sticker belongs to a model when its centre is this close to the model's box
MAX_EXPLODE_PARTS = 500  # Explode splits a model into at most this many models (more would slow the app)
AUTO_SOURCE = "auto:"  # source of the ground and trees models that Auto 3D model makes (replaced on the next run)


@dataclass
class Layer:
    name: str
    color: tuple = (120, 120, 120)
    visible: bool = True
    locked: bool = False
    folder: str = ""
    dash: str = "Default"

    def to_dict(self) -> dict:
        row = {"name": self.name, "color": list(self.color), "visible": self.visible, "locked": self.locked}
        if self.folder:
            row["folder"] = self.folder
        if self.dash and self.dash != "Default":
            row["dash"] = self.dash
        return row

    @classmethod
    def from_dict(cls, d: dict) -> "Layer":
        folder = str(d.get("folder", "") or "").strip()
        raw_dash = str(d.get("dash", "Default") or "Default").strip()
        dash = next((p for p in LAYER_DASHES if p.lower() == raw_dash.lower()), "Default")
        return cls(
            name=str(d["name"]),
            color=tuple(d.get("color", (120, 120, 120))),
            visible=bool(d.get("visible", True)),
            locked=bool(d.get("locked", False)),
            folder=folder,
            dash=dash,
        )


@dataclass(eq=False)
class ModelObject:
    """An imported 3D model placed in the scene."""

    id: int
    name: str
    parts: list  # loaders.MeshPart in LOCAL coordinates (Z-up, metres, base centre at the origin); never modified
    matrix: np.ndarray  # 4x4 float, local -> world
    layer: str = DEFAULT_LAYER
    source: str = ""  # file it came from
    color: tuple | None = None  # paint override (rgb) for all its parts, None = the file's own colours
    locked: bool = False  # Lock in its right-click menu: not moved, turned, scaled, painted or erased (saved)
    _bounds_cache: tuple | None = field(default=None, init=False, repr=False)
    # what the reader said about the file as it came in ("65 items of the file could not be read"), for the import's
    # status line; not saved
    import_note: str = field(default="", init=False, repr=False)

    def __post_init__(self):
        self.matrix = np.array(self.matrix, float).reshape(4, 4)

    @property
    def mirrored(self) -> bool:
        return float(np.linalg.det(self.matrix[:3, :3])) < 0

    def _to_world(self, v, matrix=None) -> np.ndarray:
        m = self.matrix if matrix is None else np.asarray(matrix, float)
        return np.asarray(v, float) @ m[:3, :3].T + m[:3, 3]

    def world_parts(self) -> list:
        """[(name, V_world, F, uv, image, color)] per part; faces turned round when the matrix mirrors.
        *color* is the part's own colour (Project.model_objects applies the model's paint)."""
        flip = self.mirrored
        out = []
        for p in self.parts:
            f = np.asarray(p.faces, np.int64)
            out.append((p.name, self._to_world(p.vertices), np.ascontiguousarray(f[:, ::-1]) if flip else f,
                        p.uv, p.image, p.color))
        return out

    def world_mesh(self) -> tuple:
        """(V, F): all parts in one mesh, world coordinates."""
        V, F, base = [], [], 0
        for _name, v, f, *_ in self.world_parts():
            V.append(v)
            F.append(f + base)
            base += len(v)
        if not V:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        return np.vstack(V), np.vstack(F).astype(np.int64)

    def _bounds_for(self, matrix) -> tuple:
        matrix = np.asarray(matrix, float)
        key = matrix.tobytes()
        if self._bounds_cache is not None and self._bounds_cache[0] == key:
            return self._bounds_cache[1].copy(), self._bounds_cache[2].copy()
        pts = [self._to_world(p.vertices, matrix) for p in self.parts if len(p.vertices)]
        if pts:
            allv = np.vstack(pts)
            lo, hi = allv.min(axis=0), allv.max(axis=0)
        else:
            lo = hi = matrix[:3, 3].copy()
        self._bounds_cache = (key, lo, hi)
        return lo.copy(), hi.copy()

    def bounds(self) -> tuple:
        """(min xyz, max xyz) in world coordinates."""
        return self._bounds_for(self.matrix)

    @property
    def triangles(self) -> int:
        return int(sum(len(p.faces) for p in self.parts))


@dataclass
class GeoImport:
    """What Project.import_geo brought in, and where it put it."""

    buildings: list
    models: list
    placed: str  # how it was placed, in words
    distance_m: float | None = None  # how far its middle is from the middle of what the design had before
    notes: list = field(default_factory=list)  # things the user should know (pictures left out, a coarser level)


GEO_EXTS = (".slpk", ".3dml")  # map files Project.import_geo reads (Google Earth, geodatabases: import_kmz, import_gdb)


@dataclass(eq=False)  # one sticker is itself, never "equal" to a copy: two copies of a logo are two stickers
class Sticker:  # (comparing the numpy fields raised, so the second copy could not be selected or deleted)
    name: str
    image: np.ndarray  # RGBA
    center: np.ndarray
    normal: np.ndarray
    width: float
    height: float
    rotation: float = 0.0
    opacity: float = 1.0
    two_sided: bool = False
    building_id: int | None = None  # the building it is stuck on: moves, turns and goes away with it
    model_id: int | None = None  # the imported model it is stuck on: moves, turns, scales and goes away with it
    wrap: bool = True  # on a building wall: wraps round its corners and over the roof edge, like vinyl
    backdrop: bool = False  # a wall-sized picture (a facade from a photo): drawn behind the other stickers
    decal: Decal | None = field(default=None, repr=False)


@dataclass
class SurfaceTexture:
    image: np.ndarray
    tile_w: float
    tile_h: float
    name: str = ""
    # A picture glued to its building (map_piece.py): (a, b, c, d, e, f) gives uv = (a*s + b*t + c, d*s + e*t + f)
    # from the face's metres (s, t) in the building's own frame (Building.tex_frame), so moving, turning or copying
    # the building keeps the same picture. None: tiled in world metres, as before.
    pinned: tuple | None = None
    cut: tuple | None = None  # where on the map a roof's photo of its place was cut (map_piece.place_of)
    photo: str | None = None  # the ground photo that a roof's picture was cut from (map_texture_copy.photo_of)


def _subset(V, F, mask):
    faces = F[mask]
    used, inv = np.unique(faces.ravel(), return_inverse=True)
    return V[used], inv.reshape(-1, 3), used


def _png_bytes(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="PNG")
    return buf.getvalue()


def _png_array(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGBA")).copy()


def _kinds_of(kind: str) -> list:
    kinds = ["walls", "roof"] if kind == "all" else [kind]
    for k in kinds:
        if k not in NAME_KINDS:
            raise ValueError(f"Unknown surface {kind!r}")
    return kinds


def _scene_from_doc(s: dict) -> dict:
    """Normalize a scene entry loaded from project.json (backward-compatible include_in_animation default)."""
    inc = s.get("include_in_animation", True)
    return {
        "name": str(s["name"]),
        "camera": _plain(s.get("camera", {})),
        "include_in_animation": True if inc is None else bool(inc),
    }


def _plain(value):
    """Camera settings as plain JSON-friendly values (lists and floats)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    return value


SCENE_FLAG_KEYS = (
    "include_camera",
    "include_hidden",
    "include_tags",
    "include_section",
    "include_style",
    "include_shadows",
    "include_axes",
)
_SCENE_UNSET = object()


def _normalize_scene_hidden(raw) -> dict:
    if not isinstance(raw, dict):
        return {"buildings": [], "models": [], "roofs": []}

    def _ids(vals):
        out = set()
        for v in vals or ():
            try:
                out.add(int(v))
            except (TypeError, ValueError):
                pass
        return sorted(out)

    return {
        "buildings": _ids(raw.get("buildings")),
        "models": _ids(raw.get("models")),
        "roofs": _ids(raw.get("roofs")),
    }


def _normalize_scene_tags(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    return {str(k): bool(v) for k, v in raw.items()}


def _normalize_scene_section(raw) -> dict:
    if not isinstance(raw, dict):
        return {"active": False, "origin": None, "normal": None, "section_on": True, "plane_shown": True}
    origin = raw.get("origin")
    normal = raw.get("normal")
    orig_l = [float(c) for c in origin][:3] if isinstance(origin, (list, tuple, np.ndarray)) and len(origin) >= 3 else None
    norm_l = [float(c) for c in normal][:3] if isinstance(normal, (list, tuple, np.ndarray)) and len(normal) >= 3 else None
    active = bool(raw.get("active", orig_l is not None and norm_l is not None))
    if not active or orig_l is None or norm_l is None:
        active, orig_l, norm_l = False, None, None
    return {
        "active": active,
        "origin": orig_l,
        "normal": norm_l,
        "section_on": bool(raw.get("section_on", True)),
        "plane_shown": bool(raw.get("plane_shown", True)),
    }


def _normalize_scene_style(raw) -> dict:
    if not isinstance(raw, dict):
        return {"face_style": "textured", "xray": False, "back_edges": False}
    face_style = str(raw.get("face_style", "textured") or "textured")
    xray = bool(raw.get("xray", face_style == "xray"))
    if xray and face_style not in ("textured", "shaded", "mono", "hidden", "wire", "xray"):
        face_style = "xray"
    out = {
        "face_style": face_style,
        "xray": xray,
        "back_edges": bool(raw.get("back_edges", False)),
    }
    fog = raw.get("fog")
    if isinstance(fog, dict):
        col = fog.get("color", [210, 222, 234])
        try:
            rgb = [max(0, min(255, int(round(float(c))))) for c in list(col)[:3]]
            if len(rgb) < 3:
                rgb = [210, 222, 234]
        except (TypeError, ValueError):
            rgb = [210, 222, 234]
        out["fog"] = {
            "enabled": bool(fog.get("enabled", False)),
            "start": float(fog.get("start", 25.0)),
            "end": float(fog.get("end", 180.0)),
            "use_bg": bool(fog.get("use_bg", True)),
            "color": rgb,
        }
    return out


def _normalize_scene_shadows(raw) -> dict:
    if not isinstance(raw, dict):
        return {"enabled": False, "latitude": 40.0, "date": "", "day_of_year": 172, "time_step": 56, "hour": 14.0}
    out = {"enabled": bool(raw.get("enabled", False))}
    if "latitude" in raw and raw["latitude"] is not None:
        out["latitude"] = float(raw["latitude"])
    if "date" in raw and raw["date"] is not None:
        out["date"] = str(raw["date"])
    if "day_of_year" in raw and raw["day_of_year"] is not None:
        out["day_of_year"] = int(raw["day_of_year"])
    if "time_step" in raw and raw["time_step"] is not None:
        out["time_step"] = int(raw["time_step"])
    if "hour" in raw and raw["hour"] is not None:
        out["hour"] = float(raw["hour"])
    elif "time_step" in out:
        out["hour"] = float(out["time_step"]) / 4.0
    if "angle" in raw and raw["angle"] is not None:
        out["angle"] = float(raw["angle"])
    return out


def _normalize_scene_axes(raw) -> dict:
    if not isinstance(raw, dict):
        return {"angle": 0.0, "origin": [0.0, 0.0]}
    try:
        angle = float(raw.get("angle", 0.0))
        origin = [float(c) for c in raw.get("origin", (0.0, 0.0))][:2]
        if len(origin) < 2:
            origin = [0.0, 0.0]
    except (TypeError, ValueError):
        return {"angle": 0.0, "origin": [0.0, 0.0]}
    if not all(math.isfinite(c) for c in (angle, *origin)):
        return {"angle": 0.0, "origin": [0.0, 0.0]}
    return {"angle": (angle + 180.0) % 360.0 - 180.0 if abs(angle) >= 1e-9 else 0.0, "origin": origin}


def normalize_scene(raw: dict, default_id: str = "") -> dict:
    """Normalize a scene dict loaded from disk or created in memory, 100% backward-compatible with legacy
    camera-only scenes (missing state snapshot keys stay absent so legacy scenes do not clobber live state)."""
    if not isinstance(raw, dict):
        raw = {}
    scene = {
        "name": str(raw.get("name", "Scene") or "Scene"),
        "camera": _plain(raw.get("camera", {})),
        "include_in_animation": bool(raw.get("include_in_animation", True)),
    }
    sid = str(raw.get("id") or default_id or "").strip()
    if sid:
        scene["id"] = sid
    for flag in SCENE_FLAG_KEYS:
        scene[flag] = bool(raw.get(flag, True))
    if "hidden" in raw and raw["hidden"] is not None:
        scene["hidden"] = _normalize_scene_hidden(raw["hidden"])
    if "tags" in raw and raw["tags"] is not None:
        scene["tags"] = _normalize_scene_tags(raw["tags"])
    if "section" in raw:
        scene["section"] = _normalize_scene_section(raw["section"])
    if "style" in raw and raw["style"] is not None:
        scene["style"] = _normalize_scene_style(raw["style"])
    if "shadows" in raw and raw["shadows"] is not None:
        scene["shadows"] = _normalize_scene_shadows(raw["shadows"])
    if "axes" in raw:
        scene["axes"] = _normalize_scene_axes(raw["axes"])
    return scene


def _building_row(b: Building) -> dict:
    row = {"id": b.id, "wkt": b.polygon.wkt, "base_z": b.base_z, "roof_z": b.roof_z, "top_z": b.top_z,
           "name": b.name, "layer": b.layer, "solid": None if b.solid is None else b.solid.to_dict()}
    if b.roof is not None:  # only then: files with no roof pieces stay as they were
        row["roof"] = b.roof.to_dict()
    if getattr(b, "storey_id", None) is not None:
        row["storey_id"] = int(b.storey_id)
    if b.exploded:
        row["exploded"] = True
    if getattr(b, "tex_frame", None) is not None:  # only then: where its glued pictures go (map_piece.py)
        row["tex_frame"] = [float(v) for v in b.tex_frame]
    return row


def _building_from_row(b: dict) -> Building:
    from .roofs import RoofPiece

    sid = b.get("storey_id")
    frame = b.get("tex_frame")
    try:
        frame = tuple(float(v) for v in frame) if frame is not None and len(frame) == 16 else None
    except (TypeError, ValueError):
        frame = None
    return Building(polygon=wkt.loads(b["wkt"]), base_z=b["base_z"], roof_z=b["roof_z"], id=b["id"],
                    top_z=b.get("top_z"), name=b.get("name", ""), layer=str(b.get("layer", DEFAULT_LAYER)),
                    solid=Solid.from_dict(b["solid"]) if b.get("solid") else None,
                    roof=RoofPiece.from_dict(b["roof"]) if b.get("roof") else None,  # as saved, never rebuilt
                    storey_id=int(sid) if sid is not None else None, tex_frame=frame,
                    exploded=bool(b.get("exploded")))


def _similarity(m) -> bool:
    """Whether 4x4 *m* only turns, moves and scales evenly (no mirror, stretch or shear)."""
    r = m[:3, :3]
    g = r.T @ r
    s2 = float(np.trace(g)) / 3.0
    return bool(s2 > 0 and np.abs(g - s2 * np.eye(3)).max() <= 1e-9 * s2 and np.linalg.det(r) > 0
                and np.array_equal(m[3], (0.0, 0.0, 0.0, 1.0)))


def _copy_guides(guides) -> list[dict]:
    """Copies of Tape Measure / Protractor guide lines {"p", "u", "z"} (plus optional 3D "p3", "u3") for undo."""
    out = []
    for g in guides:
        row = {}
        if "p" in g and "u" in g:
            row["p"] = np.array(g["p"], float)[:2]
            row["u"] = np.array(g["u"], float)[:2]
            row["z"] = float(g.get("z", 0.0))
        if g.get("p3") is not None:
            row["p3"] = np.array(g["p3"], float)[:3]
        if g.get("u3") is not None:
            row["u3"] = np.array(g["u3"], float)[:3]
        if "p" not in row and "p3" in row:
            p3 = row["p3"]
            u3 = row.get("u3", np.array([1.0, 0.0, 0.0], float))
            u2 = u3[:2].copy()
            u2n = float(np.linalg.norm(u2))
            row["p"] = p3[:2].copy()
            row["u"] = (u2 / u2n) if u2n > 1e-9 else np.array([1.0, 0.0], float)
            row["z"] = float(p3[2])
        out.append(row)
    return out


def _keep_backup(dest: Path, backup: Path) -> None:
    """Copy the file at *dest* to *backup* whole or not at all. No room or no right to write there: no backup, and
    the save goes on."""
    part = backup.with_name(backup.name + ".part")
    try:
        shutil.copy2(dest, part)
        os.replace(part, backup)
    except OSError:
        try:
            part.unlink()
        except OSError:
            pass


def _guide_to_doc(g: dict) -> dict:
    """Serialize a 2D or 3D guide line to a plain JSON-friendly dict."""
    row = {
        "p": [float(c) for c in np.asarray(g["p"], float)[:2]],
        "u": [float(c) for c in np.asarray(g["u"], float)[:2]],
        "z": float(g["z"]),
    }
    if g.get("p3") is not None and g.get("u3") is not None:
        row["p3"] = [float(c) for c in np.asarray(g["p3"], float)[:3]]
        row["u3"] = [float(c) for c in np.asarray(g["u3"], float)[:3]]
    return row


def _guide_points_from(rows) -> list:
    """The guide points of project.json; anything that isn't three numbers is left out."""
    out = []
    for q in rows if isinstance(rows, list) else ():
        try:
            q = np.asarray(q, float)
        except (TypeError, ValueError):
            continue
        if q.shape == (3,) and np.all(np.isfinite(q)):
            out.append(q)
    return out


def _guide_from_doc(d) -> dict | None:
    """Deserialize a 2D or 3D guide line from project.json."""
    if not isinstance(d, dict):
        return None
    try:
        if d.get("p3") is not None and d.get("u3") is not None:
            p3 = np.asarray(d["p3"], float)[:3]
            u3 = np.asarray(d["u3"], float)[:3]
            un = float(np.linalg.norm(u3))
            if (len(p3) != 3 or len(u3) != 3 or un < 1e-12
                    or not np.all(np.isfinite(p3)) or not np.all(np.isfinite(u3))):
                return None
            u3 = u3 / un
            u2 = u3[:2].copy()
            u2n = float(np.linalg.norm(u2))
            u2 = (u2 / u2n) if u2n > 1e-9 else np.array([1.0, 0.0])
            return {"p": p3[:2].copy(), "u": u2, "z": float(p3[2]), "p3": p3, "u3": u3}
        p = np.asarray(d["p"], float)[:2]
        u = np.asarray(d["u"], float)[:2]
        z = float(d.get("z", 0.0))
        un = float(np.linalg.norm(u))
        if len(p) != 2 or len(u) != 2 or un < 1e-12 or not all(math.isfinite(c) for c in (*p, *u, z)):
            return None
        return {"p": p, "u": u / un, "z": z}
    except (KeyError, TypeError, ValueError):
        return None


def guide_endpoints_3d(guide: dict, reach: float = 100.0, z_lift: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """3D endpoints (a, b) for either a 3D on-face guide (p3/u3) or a legacy 2D guide (p/u/z)."""
    r = float(reach)
    if guide.get("p3") is not None and guide.get("u3") is not None:
        p = np.asarray(guide["p3"], float)[:3]
        u = np.asarray(guide["u3"], float)[:3]
        un = float(np.linalg.norm(u))
        u = (u / un) if un > 1e-12 else np.array([1.0, 0.0, 0.0])
        return p - u * r, p + u * r
    p2 = np.asarray(guide["p"], float)[:2]
    u2 = np.asarray(guide["u"], float)[:2]
    z = float(guide.get("z", 0.0)) + float(z_lift)
    return np.array([*(p2 - u2 * r), z]), np.array([*(p2 + u2 * r), z])


def _copy_sticker(st: Sticker) -> Sticker:
    return replace(st, center=np.array(st.center, float), normal=np.array(st.normal, float))


def _copy_model(m: ModelObject) -> ModelObject:
    return replace(m, matrix=np.array(m.matrix, float), parts=list(m.parts))  # parts arrays are shared


def _free_name(taken: set, stem: str, ext: str) -> str:
    """stem + ext, or stem_2 + ext ... when a file of that name was written already (a component's own model
    can have the id of a model in the scene drawn from other parts, e.g. a copy painted on its own)."""
    name, k = stem + ext, 2
    while name in taken:
        name, k = f"{stem}_{k}{ext}", k + 1
    taken.add(name)
    return name


# ---------------------------------------------------------------------- transforms (4x4, world)
def _num(value, what: str = "number") -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"The {what} must be a number.") from None
    if not math.isfinite(x):
        raise ValueError(f"The {what} must be a finite number.")
    return x


def _xy(point, what: str = "point") -> np.ndarray:
    try:
        p = [float(point[0]), float(point[1])]
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"The {what} must be an (x, y) pair.") from None
    if not all(math.isfinite(c) for c in p):
        raise ValueError(f"The {what} must be finite numbers.")
    return np.array(p)


def _translation(dx, dy, dz=0.0) -> np.ndarray:
    a = np.eye(4)
    a[:3, 3] = (dx, dy, dz)
    return a


def _nearest_box(point, models) -> int:
    """The id of the model whose world box is nearest *point* (0 inside it); the smallest box wins a tie."""
    c = np.asarray(point, float)[:3]
    best = None
    for m in models:
        lo, hi = m.bounds()
        gap = float(np.linalg.norm(np.maximum(lo - c, 0) + np.maximum(c - hi, 0)))
        key = (round(gap, 6), float(np.prod(np.asarray(hi) - np.asarray(lo))))
        if best is None or key < best[0]:
            best = (key, m.id)
    return best[1]


def _rotation_z(angle_deg, origin) -> np.ndarray:
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    a = np.eye(4)
    a[:2, :2] = [[c, -s], [s, c]]
    o = np.array([origin[0], origin[1]], float)
    a[:2, 3] = o - a[:2, :2] @ o
    return a


def _scaling(factor, origin) -> np.ndarray:
    o = np.asarray(origin, float)[:3]
    a = np.eye(4)
    a[:3, :3] *= factor
    a[:3, 3] = o - factor * o
    return a


def _reflection(p1, p2) -> np.ndarray:
    """Mirror in the vertical plane through the plan line p1-p2."""
    p1, p2 = np.asarray(p1, float)[:2], np.asarray(p2, float)[:2]
    d = (p2 - p1) / np.linalg.norm(p2 - p1)
    r = 2.0 * np.outer(d, d) - np.eye(2)
    a = np.eye(4)
    a[:2, :2] = r
    a[:2, 3] = p1 - r @ p1
    return a


WALL_ZONE = 0.6  # m: a typed wall length moves what is this near the far wall with it (Project.set_wall_length)


def _transform_building(b: Building, a: np.ndarray) -> Building:
    """*b* under a transform that keeps walls vertical (move, turn about Z, uniform/negative scale, mirror)."""
    poly = affinity.affine_transform(b.polygon, [a[0, 0], a[0, 1], a[1, 0], a[1, 1], a[0, 3], a[1, 3]])
    zs, zo = float(a[2, 2]), float(a[2, 3])
    z0, z1 = zs * b.base_z + zo, zs * b.roof_z + zo
    base_z, roof_z = min(z0, z1), max(z0, z1)
    new_solid = None if b.solid is None else b.solid.transformed(a)
    if b.roof is None:
        new_roof = None
    else:
        new_roof = b.roof.transformed(a)
        if zs < 0 and new_roof.parametric:
            new_roof = new_roof.with_solid(new_roof.solid)
    if new_solid is not None:
        top_z = float(new_solid.vertices[:, 2].max())
    elif b.top_z is None:
        top_z = None
    else:
        top_z = max(roof_z, zs * b.top_z + zo)
    from .map_piece import composed  # pictures glued to the building go with it

    return replace(b, polygon=orient(poly, 1.0), base_z=base_z, roof_z=roof_z, top_z=top_z,
                   solid=new_solid, roof=new_roof, tex_frame=composed(a, getattr(b, "tex_frame", None)))


def _with_solid(b: Building, solid: Solid) -> Building:
    """*b* made of *solid*'s faces: footprint, base, eaves and top worked out from them. A solid whose cut zones
    were never set (any face edit after a Cut) takes *b*'s, so the cut's faces keep their look (wallcut.py)."""
    if solid.zones is None and b.solid is not None and b.solid.zones:
        solid = solid.with_zones(b.solid.zones)
    poly = solid.footprint()
    if poly.is_empty or poly.area < 1e-6:
        raise FaceError("That would leave the building without a floor.")
    base, roof, top = solid.heights()
    return replace(b, polygon=poly, base_z=base, roof_z=roof, top_z=top, solid=solid)


def _solid_of(b: Building) -> Solid:
    return b.solid if b.solid is not None else Solid.from_prism(b.polygon, b.base_z, b.roof_z)


def _xy_matrix(m2x3) -> np.ndarray:
    """A 4×4 transform from a 2D one [[a, b, xoff], [d, e, yoff]] (Z unchanged)."""
    a = np.eye(4)
    a[:2, :2] = np.asarray(m2x3, float)[:, :2]
    a[:2, 3] = np.asarray(m2x3, float)[:, 2]
    return a


def _norm_hex_color(color, default: str = DEFAULT_SECTION_FILL_COLOR) -> str:
    """Normalize a hex string or RGB tuple/list to ``#rrggbb``."""
    if isinstance(color, str):
        s = color.strip()
        if s.startswith("#"):
            h = s[1:]
            if len(h) == 3 and all(c in "0123456789abcdefABCDEF" for c in h):
                return "#" + "".join(c * 2 for c in h.lower())
            if len(h) == 6 and all(c in "0123456789abcdefABCDEF" for c in h):
                return "#" + h.lower()
        return default
    try:
        vals = list(color)
        if len(vals) >= 3:
            rgb = [max(0, min(255, int(round(float(v) * 255.0 if isinstance(v, float) and 0.0 <= v <= 1.0
                                             and any(0.0 < x < 1.0 for x in vals[:3]) else float(v)))))
                   for v in vals[:3]]
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    except (TypeError, ValueError):
        pass
    return default


def _section_symbol_for_index(idx: int) -> str:
    """0 -> 'A', ..., 25 -> 'Z', 26 -> 'AA', ..."""
    n = max(0, int(idx))
    chars = []
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _norm_vec3(v, name: str) -> list[float]:
    arr = np.asarray(v, dtype=float).reshape(-1)
    if len(arr) < 3 or not np.all(np.isfinite(arr[:3])):
        raise ValueError(f"Invalid 3D vector for {name}.")
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _norm_unit3(v) -> list[float]:
    arr = np.asarray(v, dtype=float).reshape(-1)
    if len(arr) < 3 or not np.all(np.isfinite(arr[:3])):
        raise ValueError("Invalid section plane normal.")
    vec = arr[:3]
    L = float(np.linalg.norm(vec))
    if not math.isfinite(L) or L < 1e-12:
        raise ValueError("Section plane normal cannot be zero.")
    vec = vec / L
    return [float(vec[0]), float(vec[1]), float(vec[2])]


def _copy_section_plane(sp: dict) -> dict:
    return {
        "id": int(sp["id"]),
        "name": str(sp["name"]),
        "symbol": str(sp["symbol"]),
        "origin": [float(c) for c in sp["origin"][:3]],
        "normal": [float(c) for c in sp["normal"][:3]],
        "active": bool(sp.get("active", True)),
        "visible": bool(sp.get("visible", True)),
    }


def _section_plane_from_doc(raw, fallback_id: int = 1, fallback_symbol: str = "A") -> dict | None:
    if not isinstance(raw, dict):
        return None
    try:
        origin = _norm_vec3(raw["origin"], "origin")
        normal = _norm_unit3(raw["normal"])
    except (KeyError, TypeError, ValueError):
        return None
    try:
        sid = int(raw.get("id", fallback_id))
    except (TypeError, ValueError):
        sid = fallback_id
    if sid <= 0:
        sid = fallback_id
    sym = str(raw.get("symbol", "") or fallback_symbol).strip()[:8] or fallback_symbol
    name = str(raw.get("name", "") or f"Section {sym}").strip() or f"Section {sym}"
    return {
        "id": sid,
        "name": name,
        "symbol": sym,
        "origin": origin,
        "normal": normal,
        "active": bool(raw.get("active", True)),
        "visible": bool(raw.get("visible", True)),
    }


def _load_section_planes_doc(doc: dict) -> list[dict]:
    raw_list = doc.get("section_planes")
    out: list[dict] = []
    if isinstance(raw_list, list):
        used_ids: set[int] = set()
        for idx, item in enumerate(raw_list):
            fb_id = max(used_ids, default=0) + 1
            sp = _section_plane_from_doc(item, fallback_id=fb_id, fallback_symbol=_section_symbol_for_index(idx))
            if sp is None:
                continue
            if sp["id"] in used_ids:
                sp["id"] = fb_id
            used_ids.add(sp["id"])
            out.append(sp)
        return out
    # Backward compatibility with legacy single top-level "section_plane" dict
    legacy = _section_plane_from_doc(doc.get("section_plane"), fallback_id=1, fallback_symbol="A")
    if legacy is not None:
        return [legacy]
    return []


def _copy_annotation(a: dict) -> dict:
    out = {"text": str(a["text"]), "point": [float(c) for c in a["point"][:3]]}
    if a.get("owner"):
        out["owner"] = [str(a["owner"][0]), int(a["owner"][1])]
    if a.get("anchor") is not None:
        out["anchor"] = [float(c) for c in a["anchor"][:3]]
    if a.get("leader_end") is not None:
        out["leader_end"] = [float(c) for c in a["leader_end"][:3]]
    if a.get("auto_kind"):
        out["auto_kind"] = str(a["auto_kind"])
    return out


def _annotation_from_doc(a) -> dict | None:
    if not isinstance(a, dict) or "text" not in a:
        return None
    pt_raw = a.get("point", a.get("leader_end", a.get("anchor")))
    if pt_raw is None:
        return None
    try:
        pt = _norm_vec3(pt_raw, "point")
    except (TypeError, ValueError):
        return None
    out: dict = {"text": str(a["text"]), "point": pt}
    if a.get("owner") and isinstance(a["owner"], (list, tuple)) and len(a["owner"]) >= 2:
        try:
            out["owner"] = [str(a["owner"][0]), int(a["owner"][1])]
        except (TypeError, ValueError):
            pass
    if a.get("anchor") is not None:
        try:
            out["anchor"] = _norm_vec3(a["anchor"], "anchor")
        except (TypeError, ValueError):
            pass
    if a.get("leader_end") is not None:
        try:
            out["leader_end"] = _norm_vec3(a["leader_end"], "leader_end")
        except (TypeError, ValueError):
            pass
    if a.get("auto_kind"):
        out["auto_kind"] = str(a["auto_kind"])
    return out


def _load_annotations_doc(doc: dict) -> list[dict]:
    raw = doc.get("annotations")
    if not isinstance(raw, list):
        raw = doc.get("text_labels")
    if not isinstance(raw, list):
        return []
    return [item for row in raw if (item := _annotation_from_doc(row)) is not None]


def _labels_of(prj, bids, mids) -> dict:
    """The text labels on these buildings or models, for a pose (turning.py)."""
    from . import turning

    return turning.owned_labels(prj, bids, mids)


def _transform_sticker_frame(a: np.ndarray, center, normal) -> tuple:
    m = np.asarray(a, float)[:3, :3]
    c = m @ np.asarray(center, float) + a[:3, 3]
    try:
        n = np.linalg.inv(m).T @ np.asarray(normal, float)
    except np.linalg.LinAlgError:
        n = m @ np.asarray(normal, float)
    length = np.linalg.norm(n)
    return c, (n / length if length > 0 else np.asarray(normal, float))


def _scale_of(a: np.ndarray) -> float:
    return abs(float(np.linalg.det(a[:3, :3]))) ** (1.0 / 3.0)


def _sticker_scales(a: np.ndarray, normal, scale: float) -> tuple:
    """How much a sticker facing *normal* grows across and up under *a*: *scale* both ways for a move, turn, mirror
    or uniform scale (as before); along its own axes for a stretch (stretch.py)."""
    m = np.asarray(a, float)[:3, :3]
    g = m.T @ m
    if np.allclose(g, g[0, 0] * np.eye(3), atol=1e-9 * max(abs(g[0, 0]), 1.0)):
        return scale, scale
    from .solid import face_axes

    u, v = face_axes(np.asarray(normal, float))
    return float(np.linalg.norm(m @ u)), float(np.linalg.norm(m @ v))


def _count(value, what: str) -> int:
    x = _num(value, what)
    if x != int(x):
        raise ValueError(f"The {what} must be a whole number.")
    return int(x)


def _rgb(rgb) -> tuple:
    try:
        c = tuple(int(round(float(v))) for v in list(rgb)[:3])
    except (TypeError, ValueError):
        raise ValueError("A colour is three numbers 0..255 (red, green, blue).") from None
    if len(c) != 3 or not all(0 <= v <= 255 for v in c):
        raise ValueError("A colour is three numbers 0..255 (red, green, blue).")
    return c


_REVS = itertools.count(1)  # numbers for project states (Project._rev): never the same twice


class Project(GroupOps):
    def __init__(self):
        self.source: str | None = None
        self.title = ""  # the design's name, shown in Present mode
        self.description = ""  # a few words about it (Model Info)
        self.compact: dict | None = None  # compact.CompactOptions.saving(): saves stay compact, textures locked
        self.up_axis = "auto"
        self.bin_layout = "auto"
        self.data: PointCloud | MeshModel | OutlineFile | None = None
        self.offset = np.zeros(3)
        self.location = Location()  # where it is on Earth (map formats)
        self.map_size = 0.0  # metres across the satellite map under the design (Location window); 0: round the design
        self.map_terrain = False  # Toggle Terrain: that map with the place's real hills (else flat)
        # right-click a photo locked in its place > Show the satellite map around it (ui/maplayer.py); else that
        # photo is the map and the satellite map steps aside
        self.map_round_photo = False
        self.location_note = ""  # what was found about the place in a file, for the window to say
        self.location_guess = None  # a file with real-world coordinates but no system named: the window asks
        self.location_offer = None  # a new place from a file (a KML pin) for a placed design: the window asks
        # Earth-centred models (heights above the ellipsoid): z = height - (the drawing's z = 0 height) + earth_dz.
        # 0 when the place came from such a file; set by the first one put on the ground of a placed design
        self.earth_dz: float | None = None
        # drawing axes turned on the plan (ui/rectaxes.py): {"angle": degrees from X, "origin": [x, y]} or None
        self.axes: dict | None = None
        self.buildings: list[Building] = []
        self.building_mesh: BuildingMesh | None = None
        self.models: list[ModelObject] = []  # imported 3D models
        self.groups: list[Group] = []  # groups and component copies (groups.py)
        self._things_kept = None  # the doors, lamps ... found on the buildings (opening_fit.on_buildings)
        self.view_hidden_models = frozenset()  # the models hidden in the window, as it was drawn last
        self.definitions: list[ComponentDef] = []  # components: what their copies share
        self.layers: list[Layer] = [Layer(DEFAULT_LAYER)]  # always includes "0"
        self.current_layer: str = DEFAULT_LAYER  # where new buildings and models go
        self.tag_folders: list[str] = []  # SketchUp Tag Folders (ordered list of folder names)
        self.fog: dict = {}  # SketchUp Fog settings {"enabled", "start", "end", "use_bg", "color"}
        self.textures: dict[str, SurfaceTexture] = {}  # surface name -> texture, all buildings
        self.building_textures: dict[int, dict[str, SurfaceTexture]] = {}  # building id -> overrides
        self.building_face_textures: dict[int, dict[str, SurfaceTexture]] = {}  # building id -> {face_key: tex}
        self.materials: list[SurfaceTexture] = []  # kept in the design, used or not (materials.py)
        self.ifc_types: dict[tuple, str] = {}  # ("building" | "model", id) -> IFC element type (ifc_export.py)
        self.soft_models: dict[int, float] = {}  # model id -> folds up to this many degrees look round (smooth_mesh.py)
        self.report_prices: dict = {}  # prices typed in Generate Report (ui/measure_make_dialogs.py)
        self.more_scans: list[dict] = []  # scans beside the main one (scans.py); their points are in scan_clouds
        self.scan_main: dict = dict(scans.MAIN)  # how the main scan shows
        self.scan_clouds: dict[int, PointCloud] = {}
        self.ifc_seed = ""  # the design's own number: the same thing keeps its GUID in every IFC file
        self.realism: dict = {}  # sky picture, edge look, shadows, matched photos (realism.py); never changed in place
        self.panel_data: dict = {}  # own softening, dimension style, editable copies (panel_data.py); never changed in place
        self.pbr_overrides: dict[str, dict] = {}  # surface/building/face/model key -> PBRProperties dict
        self.scene_lights: list[scene_lighting.SceneLight] = []  # architectural 3D light fixtures
        self.lighting_preset: str = scene_lighting.DEFAULT_LIGHTING_PRESET  # Daylight / Golden Hour / Evening Dusk / Night Interior
        self.geotiff_follow_surfaces: dict[int, set[str]] = {}  # building id -> surfaces auto-following GeoTIFF/map
        self.auto_geotiff_follow: bool = True  # live-update tracked roofs when buildings or GeoTIFFs change
        self._geotiff_tex_cache: dict[tuple[int, str], tuple] = {}
        self._geotiff_sample_cache: dict[tuple[int, tuple], object] = {}
        self.stickers: list[Sticker] = []
        self.annotations: list[dict] = []  # text labels / leader callouts
        self.section_planes: list[dict] = []  # SketchUp named section planes
        self.section_fill_enabled: bool = True
        self.section_fill_color: str = DEFAULT_SECTION_FILL_COLOR
        self.dimensions: list[dict] = []  # dimensions that stay in the model (dimensions.py)
        self.measurements: list[dict] = []  # the Measure tool's distances {"a", "b"}: undone, never saved
        self.guides: list[dict] = []  # Tape Measure guide lines {"p": xy, "u": xy, "z"}: undone, never saved
        self.guide_points: list = []  # ... and guide points (xyz arrays)
        self.attached: dict[int, int] = {}  # model id -> the building it was made on (curtain walls, pipes ...)
        self.scenes: list[dict] = []  # saved views: {"name", "camera": {position, focal_point, up, ...}, "include_in_animation"}
        self.animation_settings: dict = anim_engine.default_animation_settings()  # walkthrough animation settings
        self.sheets: list[dict] = []  # drawing sheets (plain JSON-ready dicts), saved under "sheets"
        self.survey_points: list[dict] = []  # survey point lists (survey/model.py dicts), saved under "survey_points"
        self.contours: list[dict] = []  # contour items (survey/model.py dicts), saved under "contours"
        self.profiles: list[dict] = []  # long profiles (survey/model.py dicts), saved under "profiles"
        self.rooms: list = []  # rooms.Room (frozen), saved under "rooms" (room_ops.py)
        self.display_unit: str = units_mod.DEFAULT_UNIT  # display unit mode (units.py): m, cm, mm, ft_in, ft
        self.storeys: list[Storey] = []  # multi-storey levels (storeys.py), empty by default
        self.active_storey_id: int | None = None  # active working storey id, or None
        self.extra_doc: dict = {}  # top-level keys of an opened file this copy does not know, written back as they were
        self.colors = dict(DEFAULT_COLORS)
        self.outline_params = OutlineParams()
        self.sticker_offset = 0.01  # metres in front of the surface
        self.last_roof_note = ""  # set by a change after which a roof piece no longer fits its walls (roofs.py)
        self.last_recut = (0, 0)  # (cuts made again, cuts lost) by the last new roof
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._ground: GroundModel | None = None  # terrain of a loaded scan, for drawing new buildings
        # which state the project is in: each change (checkpoint) takes a new number, undo and redo bring back the
        # number of the state they bring back; what was saved or opened is _saved_rev (has_unsaved_changes)
        self._rev = self._saved_rev = 0
        self._dims_seen = None  # buildings with dimensions on them, as they last were (dims_follow.py)
        self.file_path = None  # the project file this design was opened from or saved to (the window's Save)
        self._saved_side = self._side_state()

    # ------------------------------------------------------------------ undo / redo
    def _side_state(self) -> str:
        """What the file keeps but undo steps don't count as a change: scenes, animation settings, fog, guides, display unit."""
        fog = self.fog if self.fog and self.fog.get("enabled") else {}
        anim = anim_engine.normalize_animation_settings(getattr(self, "animation_settings", None))
        return json.dumps([self.scenes, anim, fog, [_guide_to_doc(g) for g in self.guides],
                           [np.asarray(q, float).tolist() for q in self.guide_points],
                           self.display_unit, self.active_storey_id, _prices_to_doc(self.report_prices),
                           scans.to_doc(self)], sort_keys=True, default=str)

    def mark_changed(self):
        """Count the project as changed, without an undo step."""
        self._rev = next(_REVS)

    def snapshot(self) -> "Project":
        """A copy as the project is now, to save on a helper thread while the work goes on (it has no undo steps)."""
        out = copy.copy(self)
        for key, value in self._state().items():
            if key not in ("rev", "scan_turn"):
                setattr(out, key, value)
        out.scenes, out._undo, out._redo, out._building_blocks = copy.deepcopy(self.scenes), [], [], {}
        out.animation_settings = anim_engine.normalize_animation_settings(self.animation_settings)
        out._geotiff_tex_cache, out._geotiff_sample_cache = {}, {}
        return out

    def mark_saved(self):
        """What the project is now is what is on the disk (has_unsaved_changes: False)."""
        self._saved_rev, self._saved_side = self._rev, self._side_state()

    def _state(self) -> dict:
        return {
            "buildings": [replace(b) for b in self.buildings],
            "building_mesh": self.building_mesh,
            "textures": dict(self.textures),
            "building_textures": {bid: dict(d) for bid, d in self.building_textures.items()},
            "building_face_textures": {bid: dict(d) for bid, d in self.building_face_textures.items()},
            "pbr_overrides": copy.deepcopy(self.pbr_overrides) if self.pbr_overrides else {},
            "scene_lights": [lt.copy() for lt in self.scene_lights],
            "lighting_preset": self.lighting_preset,
            "geotiff_follow_surfaces": {bid: set(s) for bid, s in self.geotiff_follow_surfaces.items()},
            "auto_geotiff_follow": bool(self.auto_geotiff_follow),
            "stickers": [_copy_sticker(st) for st in self.stickers],
            "colors": dict(self.colors),
            "ifc_types": dict(self.ifc_types),
            "soft_models": dict(self.soft_models),
            "materials": list(self.materials),
            "realism": self.realism,
            "panel_data": self.panel_data,
            "models": [_copy_model(m) for m in self.models],
            "layers": [replace(lay) for lay in self.layers],
            "current_layer": self.current_layer,
            "tag_folders": list(self.tag_folders),
            "fog": copy.deepcopy(self.fog) if self.fog else {},
            "annotations": [_copy_annotation(a) for a in self.annotations],
            "section_planes": [_copy_section_plane(sp) for sp in self.section_planes],
            "section_fill_enabled": bool(self.section_fill_enabled),
            "section_fill_color": str(self.section_fill_color),
            "dimensions": [dims.copy_dimension(d) for d in self.dimensions],
            "measurements": [{"a": list(m["a"]), "b": list(m["b"])} for m in self.measurements],
            "guides": _copy_guides(self.guides), "guide_points": [np.array(q, float) for q in self.guide_points],
            "attached": dict(self.attached),
            "view_hidden_models": self.view_hidden_models,
            "groups": [g.copy() for g in self.groups],
            "definitions": [replace(d) for d in self.definitions],
            "compact": self.compact,
            "scenes": copy.deepcopy(self.scenes),
            "sheets": copy.deepcopy(self.sheets) if self.sheets else [],
            "survey_points": copy.deepcopy(self.survey_points) if self.survey_points else [],
            "contours": copy.deepcopy(self.contours) if self.contours else [],
            "profiles": copy.deepcopy(self.profiles) if self.profiles else [],
            "rooms": list(self.rooms),
            "display_unit": self.display_unit,
            "storeys": [replace(st) for st in self.storeys],
            "active_storey_id": self.active_storey_id,
            "scan_turn": getattr(self.data, "turned", None),  # Turn the scan (turning.py): the matrix, not the points
            "rev": self._rev,
        }

    def _restore(self, s: dict):
        self.ifc_types = dict(s.get("ifc_types", {}))
        self.soft_models = dict(s.get("soft_models", {}))
        self.materials = list(s.get("materials", []))
        self.realism = s.get("realism") or {}
        self.panel_data = s.get("panel_data") or {}
        self.buildings = [replace(b) for b in s["buildings"]]
        self.building_mesh = s["building_mesh"]
        self.textures = dict(s["textures"])
        self.building_textures = {bid: dict(d) for bid, d in s["building_textures"].items()}
        self.building_face_textures = {bid: dict(d) for bid, d in s.get("building_face_textures", {}).items()}
        self.pbr_overrides = copy.deepcopy(s["pbr_overrides"]) if s.get("pbr_overrides") else {}
        self.scene_lights = [lt.copy() for lt in s.get("scene_lights", [])]
        self.lighting_preset = scene_lighting.normalize_lighting_preset(
            s.get("lighting_preset", scene_lighting.DEFAULT_LIGHTING_PRESET)
        )
        self.geotiff_follow_surfaces = {int(bid): set(v) for bid, v in s.get("geotiff_follow_surfaces", {}).items() if v}
        self.auto_geotiff_follow = bool(s.get("auto_geotiff_follow", True))
        self._geotiff_tex_cache = {}
        self._geotiff_sample_cache = {}
        self.stickers = [_copy_sticker(st) for st in s["stickers"]]
        self.colors = dict(s["colors"])
        self.models = [_copy_model(m) for m in s.get("models", [])]
        self.layers = [replace(lay) for lay in s.get("layers", [Layer(DEFAULT_LAYER)])]
        self.current_layer = s.get("current_layer", DEFAULT_LAYER)
        self.tag_folders = list(s.get("tag_folders", []))
        self.fog = copy.deepcopy(s["fog"]) if s.get("fog") else {}
        self.annotations = [_copy_annotation(a) for a in s.get("annotations", [])]
        self.section_planes = [_copy_section_plane(sp) for sp in s.get("section_planes", [])]
        self.section_fill_enabled = bool(s.get("section_fill_enabled", True))
        self.section_fill_color = str(s.get("section_fill_color", DEFAULT_SECTION_FILL_COLOR))
        self.dimensions = [dims.copy_dimension(d) for d in s.get("dimensions", [])]
        self.measurements = [{"a": list(m["a"]), "b": list(m["b"])} for m in s.get("measurements", [])]
        self.guides = _copy_guides(s.get("guides", []))
        self.guide_points = [np.array(q, float) for q in s.get("guide_points", [])]
        self.attached = dict(s.get("attached", {}))
        self.view_hidden_models = s.get("view_hidden_models", frozenset())
        self.groups = [g.copy() for g in s.get("groups", [])]
        self.definitions = [replace(d) for d in s.get("definitions", [])]
        self.compact = s.get("compact")
        if "scenes" in s:
            self.scenes = copy.deepcopy(s["scenes"])
        self.sheets = copy.deepcopy(s["sheets"]) if s.get("sheets") else []
        self.survey_points = copy.deepcopy(s["survey_points"]) if s.get("survey_points") else []
        self.contours = copy.deepcopy(s["contours"]) if s.get("contours") else []
        self.profiles = copy.deepcopy(s["profiles"]) if s.get("profiles") else []
        self.rooms = list(s.get("rooms", []))
        self.display_unit = units_mod.normalize_unit(s.get("display_unit", self.display_unit))
        self.storeys = [replace(st) for st in s.get("storeys", [])]
        self.active_storey_id = s.get("active_storey_id")
        self._put_scan_turn(s.get("scan_turn"))
        self._rev = s.get("rev", self._rev)
        self._dims_seen = None  # these dimensions fit these buildings

    def _put_scan_turn(self, matrix):
        """Undo / redo of Turn the scan: the points turned to where *matrix* has them (turning.py)."""
        from . import turning

        turning.put_scan_turn(self, matrix)

    def checkpoint(self):
        """Remember the current state so the next change can be undone."""
        dims_follow.look(self)
        self._undo.append(self._state())
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._rev = next(_REVS)  # the change that follows makes a state of its own

    @property
    def has_unsaved_changes(self) -> bool:
        """True when the project changed since it was opened or last saved (undo back to that state: False)."""
        return self._rev != self._saved_rev or self._side_state() != self._saved_side

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._state())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._state())
        self._restore(self._redo.pop())
        return True

    # ------------------------------------------------------------------ data
    @property
    def is_point_cloud(self) -> bool:
        return isinstance(self.data, PointCloud)

    @property
    def is_mesh(self) -> bool:
        return isinstance(self.data, MeshModel)

    @property
    def is_outline_file(self) -> bool:
        """A CloudCompare / Cloud Mapper BIN with saved outlines."""
        return isinstance(self.data, OutlineFile)

    @property
    def points_data(self) -> PointCloud | None:
        """The point cloud to show: the file itself, or the scan saved with the outlines."""
        if isinstance(self.data, OutlineFile):
            return self.data.cloud
        return self.data if isinstance(self.data, PointCloud) else None

    @property
    def mesh_data(self) -> MeshModel | None:
        """The mesh to show: the file itself, or the mesh saved with the outlines."""
        if isinstance(self.data, OutlineFile):
            return self.data.mesh
        return self.data if isinstance(self.data, MeshModel) else None

    def load(self, path, up_axis: str = "auto", bin_layout: str = "auto"):
        data = load_file(path, up_axis=up_axis, bin_layout=bin_layout)
        return self.set_data(data, path, up_axis, bin_layout)

    @property
    def display_title(self) -> str:
        """The title, else the data file's name, else "Untitled design"."""
        if self.title.strip():
            return self.title.strip()
        return Path(self.source).stem if self.source else "Untitled design"

    def set_data(self, data, path, up_axis: str = "auto", bin_layout: str = "auto"):
        """Use already-loaded data (lets the GUI load in a background thread)."""
        self.data = data
        self.source = str(Path(path).resolve())
        self.title = ""  # a new file is a new design
        self.description = ""
        self.up_axis, self.bin_layout = up_axis, bin_layout
        self.offset = np.asarray(self.data.offset, float)
        epsg = getattr(data, "epsg", None) or getattr(getattr(data, "cloud", None), "epsg", None)
        self.location = Location(epsg=epsg) if epsg else Location()  # a LAS file that names its system
        self.map_size = 0.0  # a new design: the map is just round it again
        self.map_terrain = False
        self.map_round_photo = False
        self.earth_dz = None
        self.axes = None
        self.buildings = []
        self.building_mesh = None
        self._reset_models_and_layers()
        self.stickers = []
        self.textures = {}
        self.building_textures = {}
        self.building_face_textures = {}
        self.pbr_overrides = {}
        self.scene_lights = []
        self.lighting_preset = scene_lighting.DEFAULT_LIGHTING_PRESET
        self.geotiff_follow_surfaces = {}
        self._geotiff_tex_cache = {}
        self._geotiff_sample_cache = {}
        self._ground = None
        self._undo.clear()
        self._redo.clear()
        if isinstance(data, OutlineFile):
            self.buildings = [replace(b) for b in data.buildings]
            if self.buildings and data.mesh is None:  # walls ready for stickers straight away
                self.building_mesh = extrude_buildings(self.buildings)
        from . import geodetect  # where it is on Earth, when the file (or one beside it) says

        self.location_note, self.location_guess = "", None
        geodetect.place_opened(self, path, data)
        return self.data

    def new_scene(self):
        """Start from nothing: an empty modelling scene to draw buildings in."""
        self.data = None
        self.source = None
        self.title = ""
        self.description = ""
        self.offset = np.zeros(3)
        self.location = Location()
        self.location_note, self.location_guess, self.location_offer = "", None, None
        self.map_size = 0.0  # a new design: the map is just round it again
        self.map_terrain = False
        self.map_round_photo = False
        self.earth_dz = None
        self.axes = None
        self.buildings = []
        self.building_mesh = extrude_buildings([])
        self._reset_models_and_layers()
        self.stickers = []
        self.textures = {}
        self.building_textures = {}
        self.building_face_textures = {}
        self.pbr_overrides = {}
        self.scene_lights = []
        self.lighting_preset = scene_lighting.DEFAULT_LIGHTING_PRESET
        self.geotiff_follow_surfaces = {}
        self._geotiff_tex_cache = {}
        self._geotiff_sample_cache = {}
        self._ground = None
        self._undo.clear()
        self._redo.clear()

    def _reset_models_and_layers(self):
        self.ifc_types, self.ifc_seed, self.report_prices = {}, "", {}
        self.more_scans, self.scan_main, self.scan_clouds = [], dict(scans.MAIN), {}
        self.soft_models = {}
        self.materials = []
        self.realism = {}
        self.panel_data = {}
        self.compact = None
        self.models = []
        self.groups = []
        self._things_kept = None
        self.definitions = []
        self.layers = [Layer(DEFAULT_LAYER)]
        self.current_layer = DEFAULT_LAYER
        self.tag_folders = []
        self.fog = {}
        self.annotations = []
        self.section_planes = []
        self.section_fill_enabled = True
        self.section_fill_color = DEFAULT_SECTION_FILL_COLOR
        self.dimensions = []  # dimensions that stay in the model (dimensions.py)
        self.measurements = []  # the Measure tool's distances
        self.guides, self.guide_points = [], []  # and its guides (a new or opened design has none)
        self.attached = {}
        self.scenes = []
        self.animation_settings = anim_engine.default_animation_settings()
        self.sheets = []
        self.survey_points = []
        self.contours = []
        self.profiles = []
        self.rooms = []
        self.display_unit = units_mod.DEFAULT_UNIT
        self.storeys = []
        self.active_storey_id = None
        self.pbr_overrides = {}
        self.scene_lights = []
        self.lighting_preset = scene_lighting.DEFAULT_LIGHTING_PRESET
        self.extra_doc = {}
        self._dims_seen = None
        self.file_path = None  # a new design: Save asks for its name
        self._saved_side = self._side_state()

    # ------------------------------------------------------------------ section planes
    @property
    def section_plane(self) -> dict | None:
        """Backward-compatible single active section plane (or None if none active)."""
        for sp in self.section_planes:
            if sp.get("active", True):
                return sp
        return None

    @section_plane.setter
    def section_plane(self, value):
        if value is None:
            self.section_planes = []
            return
        sp = _section_plane_from_doc(value, fallback_id=1, fallback_symbol="A")
        if sp is None:
            raise ValueError("Invalid section plane.")
        self.section_planes = [sp]

    def _next_section_id(self) -> int:
        return max((int(sp["id"]) for sp in self.section_planes), default=0) + 1

    def _next_section_symbol(self) -> str:
        used = {str(sp.get("symbol", "")).upper() for sp in self.section_planes}
        idx = 0
        while True:
            sym = _section_symbol_for_index(idx)
            if sym not in used:
                return sym
            idx += 1

    def section_plane_by_id(self, sid: int) -> dict | None:
        sid = int(sid)
        for sp in self.section_planes:
            if int(sp["id"]) == sid:
                return sp
        return None

    def active_section_planes(self) -> list[dict]:
        return [sp for sp in self.section_planes if sp.get("active", True)]

    def add_section_plane(
        self,
        origin,
        normal,
        name: str | None = None,
        symbol: str | None = None,
        *,
        active: bool = True,
        visible: bool = True,
        checkpoint: bool = True,
    ) -> dict:
        """Add a named section plane (one undo step unless *checkpoint* is False). Returns its dict."""
        o = _norm_vec3(origin, "origin")
        n = _norm_unit3(normal)
        sym = (str(symbol).strip()[:8] if symbol is not None else "") or self._next_section_symbol()
        nm = (str(name).strip() if name is not None else "") or f"Section {sym}"
        if checkpoint:
            self.checkpoint()
        sp = {
            "id": self._next_section_id(),
            "name": nm,
            "symbol": sym,
            "origin": o,
            "normal": n,
            "active": bool(active),
            "visible": bool(visible),
        }
        self.section_planes.append(sp)
        return sp

    def update_section_plane(
        self,
        sid: int,
        *,
        name: str | None = None,
        symbol: str | None = None,
        origin=None,
        normal=None,
        active: bool | None = None,
        visible: bool | None = None,
        checkpoint: bool = True,
    ) -> dict:
        """Modify an existing section plane by id (one undo step unless *checkpoint* is False)."""
        sp = self.section_plane_by_id(sid)
        if sp is None:
            raise ValueError(f"There is no section plane #{sid}.")
        new_o = _norm_vec3(origin, "origin") if origin is not None else None
        new_n = _norm_unit3(normal) if normal is not None else None
        if checkpoint:
            self.checkpoint()
            sp = self.section_plane_by_id(sid)
        if name is not None and str(name).strip():
            sp["name"] = str(name).strip()
        if symbol is not None and str(symbol).strip():
            sp["symbol"] = str(symbol).strip()[:8]
        if new_o is not None:
            sp["origin"] = new_o
        if new_n is not None:
            sp["normal"] = new_n
        if active is not None:
            sp["active"] = bool(active)
        if visible is not None:
            sp["visible"] = bool(visible)
        return sp

    def set_section_plane_active(self, sid: int, active: bool, *, checkpoint: bool = True) -> dict:
        return self.update_section_plane(sid, active=bool(active), checkpoint=checkpoint)

    def set_section_plane_visible(self, sid: int, visible: bool, *, checkpoint: bool = True) -> dict:
        return self.update_section_plane(sid, visible=bool(visible), checkpoint=checkpoint)

    def reverse_section_plane(self, sid: int, *, checkpoint: bool = True) -> dict:
        sp = self.section_plane_by_id(sid)
        if sp is None:
            raise ValueError(f"There is no section plane #{sid}.")
        rev = [-float(c) for c in sp["normal"][:3]]
        return self.update_section_plane(sid, normal=rev, checkpoint=checkpoint)

    def remove_section_plane(self, sid: int, *, checkpoint: bool = True) -> dict:
        sid = int(sid)
        idx = next((i for i, sp in enumerate(self.section_planes) if int(sp["id"]) == sid), None)
        if idx is None:
            raise ValueError(f"There is no section plane #{sid}.")
        if checkpoint:
            self.checkpoint()
        return self.section_planes.pop(idx)

    def clear_section_planes(self, *, checkpoint: bool = True) -> int:
        n = len(self.section_planes)
        if not n:
            return 0
        if checkpoint:
            self.checkpoint()
        self.section_planes = []
        return n

    def set_section_fill(self, enabled: bool | None = None, color=None, *, checkpoint: bool = True):
        """Toggle live 3D section cut fill and/or set its poche colour (one undo step)."""
        new_enabled = self.section_fill_enabled if enabled is None else bool(enabled)
        new_color = self.section_fill_color if color is None else _norm_hex_color(color, self.section_fill_color)
        if new_enabled == self.section_fill_enabled and new_color == self.section_fill_color:
            return
        if checkpoint:
            self.checkpoint()
        self.section_fill_enabled = new_enabled
        self.section_fill_color = new_color

    def set_section(self, origin, normal, *, checkpoint: bool = True) -> dict:
        """Backward-compatible single-section helper: updates the active/first plane or creates Section A."""
        target = self.section_plane or (self.section_planes[0] if self.section_planes else None)
        if target is None:
            return self.add_section_plane(origin, normal, active=True, visible=True, checkpoint=checkpoint)
        return self.update_section_plane(target["id"], origin=origin, normal=normal, active=True, checkpoint=checkpoint)

    # ------------------------------------------------------------------ text labels and scenes
    @property
    def text_labels(self) -> list[dict]:
        """Backward-compatible alias for :attr:`annotations`."""
        return self.annotations

    def add_annotation(
        self,
        text: str,
        point,
        *,
        anchor=None,
        leader_end=None,
        auto_kind: str | None = None,
        owner=None,
    ) -> int:
        """A text label or leader-arrow callout (one undo step). Returns its index. A label put on a building or
        a model goes with it when it is moved, turned, scaled or mirrored (turning.py)."""
        from . import turning

        text = str(text).strip()
        if not text:
            raise ValueError("A text label needs some text.")
        pt = _norm_vec3(leader_end if leader_end is not None else point, "point")
        anc = _norm_vec3(anchor, "anchor") if anchor is not None else None
        lend = _norm_vec3(leader_end, "leader_end") if leader_end is not None else (
            list(pt) if anc is not None else None
        )
        self.checkpoint()
        label: dict = {"text": text, "point": pt}
        if anc is not None:
            label["anchor"] = anc
        if lend is not None:
            label["leader_end"] = lend
        if auto_kind:
            label["auto_kind"] = str(auto_kind)
        if owner is not None:
            label["owner"] = [str(owner[0]), int(owner[1])]
        else:
            found_owner = turning.label_owner(self, anc if anc is not None else pt)
            if found_owner is not None:
                label["owner"] = found_owner
        self.annotations.append(label)
        return len(self.annotations) - 1

    def add_text_callout(
        self,
        text: str,
        anchor,
        leader_end=None,
        *,
        auto_kind: str | None = None,
        normal=None,
        owner=None,
    ) -> int:
        """Add a SketchUp-style leader-arrow text callout anchored on geometry (one undo step)."""
        from . import section_fill as sf

        anc = _norm_vec3(anchor, "anchor")
        lend = _norm_vec3(leader_end, "leader_end") if leader_end is not None else sf.default_leader_end(
            anc, normal=normal
        ).tolist()
        return self.add_annotation(
            text,
            lend,
            anchor=anc,
            leader_end=lend,
            auto_kind=auto_kind or "note",
            owner=owner,
        )

    def update_annotation(
        self,
        index: int,
        text: str | None = None,
        *,
        anchor=None,
        leader_end=None,
        point=None,
    ) -> dict:
        """Edit the text or leader endpoints of an existing text label/callout (one undo step)."""
        if not 0 <= index < len(self.annotations):
            raise ValueError("There is no such text label.")
        new_text = None
        if text is not None:
            new_text = str(text).strip()
            if not new_text:
                raise ValueError("A text label needs some text.")
        new_anc = _norm_vec3(anchor, "anchor") if anchor is not None else None
        new_lend = _norm_vec3(leader_end, "leader_end") if leader_end is not None else None
        new_pt = _norm_vec3(point, "point") if point is not None else None
        self.checkpoint()
        a = self.annotations[index]
        if new_text is not None:
            a["text"] = new_text
        if new_anc is not None:
            a["anchor"] = new_anc
        if new_lend is not None:
            a["leader_end"] = new_lend
            a["point"] = list(new_lend)
        elif new_pt is not None:
            a["point"] = new_pt
            if "leader_end" in a:
                a["leader_end"] = list(new_pt)
        return a

    def remove_annotation(self, index: int):
        if not 0 <= index < len(self.annotations):
            raise ValueError("There is no such text label.")
        self.checkpoint()
        del self.annotations[index]

    # ------------------------------------------------------------------ dimensions (dimensions.py)
    def add_dimension(self, a, b, offset, owner=None, text: str = "") -> int:
        """A dimension from a to b with its line at *offset* (one undo step); *owner* ["b", id] / ["m", id] makes
        it move and go with that building or model. Returns its index."""
        d = dims.make_dimension(a, b, offset, owner, text)
        if dims.length(d) < 1e-9:
            raise ValueError("Pick two different points to dimension.")
        self.checkpoint()
        self.dimensions.append(d)
        return len(self.dimensions) - 1

    def remove_dimension(self, index: int):
        if not 0 <= index < len(self.dimensions):
            raise ValueError("There is no such dimension.")
        self.checkpoint()
        del self.dimensions[index]

    # ------------------------------------------------------------------ the Measure tool's distances
    def _view_checkpoint(self):
        """An undo step for something the design file does not keep (a measurement): the design keeps its state
        number, so it does not count as changed (no "save changes?" for a measurement)."""
        rev = self._rev
        self.checkpoint()
        self._rev = rev

    def add_measurement(self, a, b) -> int:
        """A distance measured from a to b (one undo step; Select picks its label, Delete or the Eraser removes it,
        ui/labelpick.py). Returns its index."""
        self._view_checkpoint()
        self.measurements.append({"a": [float(c) for c in np.asarray(a, float)[:3]],
                                  "b": [float(c) for c in np.asarray(b, float)[:3]]})
        return len(self.measurements) - 1

    def remove_measurement(self, index: int):
        if not 0 <= index < len(self.measurements):
            raise ValueError("There is no such measurement.")
        self._view_checkpoint()
        del self.measurements[index]

    def remove_measurements(self, indices) -> int:
        """Several measurements go together (one undo step). Returns how many went."""
        idxs = sorted({int(i) for i in indices if 0 <= int(i) < len(self.measurements)}, reverse=True)
        if not idxs:
            return 0
        self._view_checkpoint()
        for i in idxs:
            del self.measurements[i]
        return len(idxs)

    def remove_measurements_and_guides(self, measure_indices=(), line_indices=(), point_indices=()) -> int:
        """Several measurements and/or guides go together in one undo step. Returns how many went."""
        ms = sorted({int(i) for i in measure_indices if 0 <= int(i) < len(self.measurements)}, reverse=True)
        lines = sorted({int(i) for i in line_indices if 0 <= int(i) < len(self.guides)}, reverse=True)
        points = sorted({int(i) for i in point_indices if 0 <= int(i) < len(self.guide_points)}, reverse=True)
        if not ms and not lines and not points:
            return 0
        self._view_checkpoint()
        for i in ms:
            del self.measurements[i]
        for i in lines:
            del self.guides[i]
        for i in points:
            del self.guide_points[i]
        return len(ms) + len(lines) + len(points)

    def clear_measurements(self, undo: bool = True) -> bool:
        """Every measurement goes (one undo step, or none: *undo* False when a change of its own was just made)."""
        if not self.measurements:
            return False
        if undo:
            self._view_checkpoint()
        self.measurements = []
        return True

    def add_guide(self, p, u, z: float = 0.0) -> int:
        """A Tape Measure / Protractor guide line (one undo step).

        Accepts either legacy 2D ``(p2, u2, z)`` or 3D ``(p3, u3)`` (storing ``p3``/``u3``
        alongside safe 2D ``p``/``u``/``z`` fields for backwards compatibility).
        """
        self._view_checkpoint()
        p_arr = np.asarray(p, float).ravel()
        u_arr = np.asarray(u, float).ravel()
        if len(p_arr) >= 3 or len(u_arr) >= 3:
            p3 = p_arr[:3].copy() if len(p_arr) >= 3 else np.array([p_arr[0], p_arr[1], float(z)], float)
            u3 = u_arr[:3].copy() if len(u_arr) >= 3 else np.array([u_arr[0], u_arr[1], 0.0], float)
            un = float(np.linalg.norm(u3))
            u3 = (u3 / un) if un > 1e-12 else np.array([1.0, 0.0, 0.0])
            u2 = u3[:2].copy()
            u2n = float(np.linalg.norm(u2))
            u2 = (u2 / u2n) if u2n > 1e-9 else np.array([1.0, 0.0])
            self.guides.append({
                "p": p3[:2].copy(),
                "u": u2,
                "z": float(p3[2]),
                "p3": p3,
                "u3": u3,
            })
        else:
            self.guides.append({"p": p_arr[:2].copy(), "u": u_arr[:2].copy(), "z": float(z)})
        return len(self.guides) - 1

    def add_guide_3d(self, p3, u3) -> int:
        """A full 3D Tape Measure / wall ruler / protractor guide line through *p3* along direction *u3* (one undo step)."""
        p_arr = np.asarray(p3, float).ravel()
        u_arr = np.asarray(u3, float).ravel()
        if len(p_arr) < 3 or len(u_arr) < 3:
            raise ValueError("3D guide requires 3D point and direction.")
        return self.add_guide(p_arr[:3], u_arr[:3])

    def add_guide_point(self, q) -> int:
        self._view_checkpoint()
        self.guide_points.append(np.array(q, float)[:3])
        return len(self.guide_points) - 1

    def remove_guide(self, index: int, point: bool = False):
        """Guide line *index* (or guide point, *point*) goes: one undo step."""
        items = self.guide_points if point else self.guides
        if not 0 <= index < len(items):
            raise ValueError("There is no such guide.")
        self._view_checkpoint()
        del items[index]

    def remove_guides(self, line_indices=(), point_indices=()) -> int:
        """Several guide lines and/or guide points go together (one undo step). Returns how many went."""
        lines = sorted({int(i) for i in line_indices if 0 <= int(i) < len(self.guides)}, reverse=True)
        points = sorted({int(i) for i in point_indices if 0 <= int(i) < len(self.guide_points)}, reverse=True)
        if not lines and not points:
            return 0
        self._view_checkpoint()
        for i in lines:
            del self.guides[i]
        for i in points:
            del self.guide_points[i]
        return len(lines) + len(points)

    def clear_guides(self) -> int:
        """Edit > Delete Guides: every guide goes (one undo step). Returns how many went."""
        n = len(self.guides) + len(self.guide_points)
        if n:
            self._view_checkpoint()
            self.guides, self.guide_points = [], []
        return n

    def set_dimension_text(self, index: int, text: str):
        """The dimension's own text (empty: its length; <> in it stands for the length), one undo step."""
        if not 0 <= index < len(self.dimensions):
            raise ValueError("There is no such dimension.")
        self.checkpoint()
        self.dimensions[index]["text"] = str(text or "").strip()

    # ------------------------------------------------------------------ models made on a building
    def attach_model(self, mid: int, bid: int):
        """Model *mid* belongs to building *bid* from now on: it moves, turns, is copied and deleted with it. No
        undo step of its own: call it inside the step that made the model."""
        if self.model(int(mid)) is None or self.building(int(bid)) is None:
            raise ValueError("There is no such model or building.")
        self.attached[int(mid)] = int(bid)

    def attached_models(self, bid: int) -> list:
        return sorted(m for m, b in self.attached.items() if b == int(bid) and self.model(m) is not None)

    def _with_attached(self, bids, mids, doors: bool = True) -> set:
        """*mids* and the models that go with the buildings *bids*: those made on them and, with *doors*, the doors,
        windows and lamps on their walls (opening_fit.on_buildings). A locked one stays, unless its building is locked
        too: a copy of that has it."""
        def on(bids) -> set:
            made = {m for m, b in self.attached.items() if b in bids and self.model(m) is not None}
            return made | opening_fit.on_buildings(self, bids) if doors else made

        bids, mids = set(bids), set(mids)
        along = on(bids) - mids
        if along:
            locked_b, locked_m = self.locked_items()
            if stays := along & locked_m:
                along -= stays - on(bids & locked_b)
        return mids | along

    def its_own(self, bid, mids) -> list:
        """Those of the chosen models *mids* that go with building *bid* anyway: when they are named too, a component
        chosen as a whole goes as one, with its own place."""
        return sorted(self._with_attached([bid], ()).intersection(mids or ()))

    def _prune_links(self, buildings_replaced: bool = False):
        """Links (attached models, owned dimensions) to things no longer in the design go: ids come back for new
        things, which must not take them over. *buildings_replaced*: every building is new (outlines found again),
        so no link to a building holds; the models and dimensions stay, on their own."""
        bset = set() if buildings_replaced else {b.id for b in self.buildings}
        mset = {m.id for m in self.models}
        self.attached = {m: b for m, b in self.attached.items() if m in mset and b in bset}

        def holds(o):
            return not o or (o[0] == "b" and o[1] in bset) or (o[0] == "m" and o[1] in mset)

        if not all(holds(d.get("owner")) for d in self.dimensions):
            self.dimensions = [d if holds(d.get("owner")) else dict(d, owner=None) for d in self.dimensions]

    def _owned_dimensions(self, bids, mids) -> list:
        """Indexes of the dimensions owned by these buildings or models."""
        bids, mids = set(bids), set(mids)
        out = []
        for i, d in enumerate(self.dimensions):
            o = d.get("owner")
            if o and ((o[0] == "b" and o[1] in bids) or (o[0] == "m" and o[1] in mids)):
                out.append(i)
        return out

    def _next_scene_id(self) -> str:
        taken = {str(s.get("id", "")) for s in self.scenes}
        n = len(self.scenes) + 1
        while f"scene-{n}" in taken:
            n += 1
        return f"scene-{n}"

    def _find_scene_index(self, index_or_id) -> int:
        if isinstance(index_or_id, int) and not isinstance(index_or_id, bool):
            if 0 <= index_or_id < len(self.scenes):
                return index_or_id
            raise IndexError(f"Scene index {index_or_id} is out of range.")
        key = str(index_or_id)
        for i, s in enumerate(self.scenes):
            if str(s.get("id", "")) == key or s.get("name") == key:
                return i
        raise KeyError(f"No scene matching {index_or_id!r}.")

    def add_scene(
        self,
        camera: dict,
        name: str = "",
        include_in_animation: bool = True,
        *,
        hidden: dict | None = _SCENE_UNSET,
        tags: dict | None = _SCENE_UNSET,
        section: dict | None = _SCENE_UNSET,
        style: dict | None = _SCENE_UNSET,
        shadows: dict | None = _SCENE_UNSET,
        axes: dict | None = _SCENE_UNSET,
        include_camera: bool = True,
        include_hidden: bool = True,
        include_tags: bool = True,
        include_section: bool = True,
        include_style: bool = True,
        include_shadows: bool = True,
        include_axes: bool = True,
        checkpoint: bool = False,
    ) -> dict:
        """Remember a view (camera plus architectural scene states: hidden, tags, section, style/fog, shadows, axes)."""
        if checkpoint:
            self.checkpoint()
        taken = {s["name"] for s in self.scenes}
        n = len(self.scenes) + 1
        while not name and f"Scene {n}" in taken:
            n += 1
        raw = {
            "id": self._next_scene_id(),
            "name": str(name).strip() or f"Scene {n}",
            "camera": _plain(camera),
            "include_in_animation": bool(include_in_animation),
            "include_camera": bool(include_camera),
            "include_hidden": bool(include_hidden),
            "include_tags": bool(include_tags),
            "include_section": bool(include_section),
            "include_style": bool(include_style),
            "include_shadows": bool(include_shadows),
            "include_axes": bool(include_axes),
        }
        if hidden is not _SCENE_UNSET:
            raw["hidden"] = _normalize_scene_hidden(hidden)
        if tags is not _SCENE_UNSET:
            raw["tags"] = _normalize_scene_tags(tags)
        else:
            raw["tags"] = {lay.name: bool(lay.visible) for lay in self.layers}
        if section is not _SCENE_UNSET:
            raw["section"] = _normalize_scene_section(section)
        if style is not _SCENE_UNSET:
            raw["style"] = _normalize_scene_style(style)
        if shadows is not _SCENE_UNSET:
            raw["shadows"] = _normalize_scene_shadows(shadows)
        if axes is not _SCENE_UNSET:
            raw["axes"] = _normalize_scene_axes(axes)
        else:
            raw["axes"] = _normalize_scene_axes(self.axes)
        scene = normalize_scene(raw, default_id=raw["id"])
        self.scenes.append(scene)
        return scene

    def update_scene(
        self,
        index_or_id,
        *,
        name: str | None = None,
        camera: dict | None = _SCENE_UNSET,
        hidden: dict | None = _SCENE_UNSET,
        tags: dict | None = _SCENE_UNSET,
        section: dict | None = _SCENE_UNSET,
        style: dict | None = _SCENE_UNSET,
        shadows: dict | None = _SCENE_UNSET,
        axes: dict | None = _SCENE_UNSET,
        include_camera: bool | None = None,
        include_hidden: bool | None = None,
        include_tags: bool | None = None,
        include_section: bool | None = None,
        include_style: bool | None = None,
        include_shadows: bool | None = None,
        include_axes: bool | None = None,
        respect_flags: bool = True,
        checkpoint: bool = True,
    ) -> dict:
        """Recapture viewport/project state or update property flags on an existing Scene (one undo step)."""
        idx = self._find_scene_index(index_or_id)
        if checkpoint:
            self.checkpoint()
        scene = self.scenes[idx]
        for flag, val in (
            ("include_camera", include_camera),
            ("include_hidden", include_hidden),
            ("include_tags", include_tags),
            ("include_section", include_section),
            ("include_style", include_style),
            ("include_shadows", include_shadows),
            ("include_axes", include_axes),
        ):
            if val is not None:
                scene[flag] = bool(val)
            else:
                scene.setdefault(flag, True)
        if name is not None and str(name).strip():
            scene["name"] = str(name).strip()
        if camera is not _SCENE_UNSET and (not respect_flags or scene.get("include_camera", True)):
            scene["camera"] = _plain(camera)
        if hidden is not _SCENE_UNSET and (not respect_flags or scene.get("include_hidden", True)):
            scene["hidden"] = _normalize_scene_hidden(hidden)
        if tags is not _SCENE_UNSET and (not respect_flags or scene.get("include_tags", True)):
            scene["tags"] = _normalize_scene_tags(tags)
        if section is not _SCENE_UNSET and (not respect_flags or scene.get("include_section", True)):
            scene["section"] = _normalize_scene_section(section)
        if style is not _SCENE_UNSET and (not respect_flags or scene.get("include_style", True)):
            scene["style"] = _normalize_scene_style(style)
        if shadows is not _SCENE_UNSET and (not respect_flags or scene.get("include_shadows", True)):
            scene["shadows"] = _normalize_scene_shadows(shadows)
        if axes is not _SCENE_UNSET and (not respect_flags or scene.get("include_axes", True)):
            scene["axes"] = _normalize_scene_axes(axes)
        return scene

    def base_ground_z(self, xy=None) -> float:
        """True base ground height (terrain / lowest building / mesh), ignoring any active working storey."""
        if self.is_point_cloud:
            if self._ground is None:
                p, pts, cls = self.outline_params, self.data.points, self.data.classification
                ground_pts = pts[cls == 2] if cls is not None and np.count_nonzero(cls == 2) >= 10 else pts
                self._ground = GroundModel(ground_pts, pts[:, :2], p.ground_cell, p.max_building_size)
            xy = self.data.xy_middle() if xy is None else np.asarray(xy, float)[:2]  # kept by the cloud
            return float(self._ground.sample(xy[None, :])[0])
        if self.buildings:
            return float(min(b.base_z for b in self.buildings))
        if self.is_mesh:
            return float(self.data.combined()[0][:, 2].min())
        return 0.0

    def ground_z(self, xy=None) -> float:
        """Working drawing height for new buildings: active storey elevation when set, else base ground."""
        active = self.active_storey()
        if active is not None:
            return float(active.elevation)
        return self.base_ground_z(xy)

    # ------------------------------------------------------------------ display units & multi-storey levels
    def set_display_unit(self, unit: str) -> str:
        """Set the model display unit mode ('m', 'cm', 'mm', 'ft_in', 'ft')."""
        norm = units_mod.normalize_unit(unit)
        self.display_unit = norm
        self.mark_changed()
        return norm

    def storey(self, sid: int | None) -> Storey | None:
        if sid is None:
            return None
        target = int(sid)
        return next((st for st in self.storeys if st.id == target), None)

    def _need_storey(self, sid: int) -> Storey:
        st = self.storey(sid)
        if st is None:
            raise ValueError(f"Unknown storey id {sid!r}")
        return st

    def active_storey(self) -> Storey | None:
        return self.storey(self.active_storey_id)

    def init_default_storeys(self, height: float = st_mod.DEFAULT_STOREY_HEIGHT, *,
                             checkpoint: bool = True) -> list[Storey]:
        """Ensure at least Ground Floor (0.0 m, h=3.0 m) exists and is active."""
        if self.storeys:
            if self.active_storey() is None:
                self.active_storey_id = self.storeys[0].id
            return list(self.storeys)
        h = float(height)
        if not math.isfinite(h) or h <= 0:
            raise ValueError("Storey height must be greater than 0.")
        if checkpoint:
            self.checkpoint()
        gf = Storey(id=1, name="Ground Floor", elevation=0.0, height=h, visible=True, locked=False)
        self.storeys = [gf]
        self.active_storey_id = gf.id
        return list(self.storeys)

    def add_storey(self, name: str | None = None, height: float = st_mod.DEFAULT_STOREY_HEIGHT,
                   elevation: float | None = None, *, checkpoint: bool = True) -> Storey:
        """Add a storey level (elevation defaults to top of highest existing storey, or 0.0 m)."""
        h = float(height)
        if not math.isfinite(h) or h <= 0:
            raise ValueError("Storey height must be greater than 0.")
        elev = st_mod.next_storey_elevation(self.storeys) if elevation is None else float(elevation)
        if not math.isfinite(elev):
            raise ValueError("Storey elevation must be a finite number.")
        label = str(name or "").strip() or st_mod.next_storey_name(self.storeys)
        if checkpoint:
            self.checkpoint()
        st = Storey(id=st_mod.next_storey_id(self.storeys), name=label, elevation=elev, height=h,
                    visible=True, locked=False)
        self.storeys = st_mod.sorted_storeys([*self.storeys, st])
        if self.active_storey_id is None:
            self.active_storey_id = st.id
        return st

    def remove_storey(self, sid: int, *, checkpoint: bool = True) -> Storey:
        """Remove a storey level (buildings stay, detached from the removed storey_id)."""
        target = self._need_storey(sid)
        if checkpoint:
            self.checkpoint()
        self.storeys = [st for st in self.storeys if st.id != target.id]
        self.buildings = [replace(b, storey_id=None) if getattr(b, "storey_id", None) == target.id else b
                          for b in self.buildings]
        if self.active_storey_id == target.id:
            self.active_storey_id = self.storeys[0].id if self.storeys else None
        return target

    def set_active_storey(self, sid: int | None) -> Storey | None:
        """Set the active working storey (or None to return to base ground elevation)."""
        if sid is None:
            self.active_storey_id = None
            self.mark_changed()
            return None
        st = self._need_storey(sid)
        self.active_storey_id = st.id
        self.mark_changed()
        return st

    def set_storey_visible(self, sid: int, visible: bool, *, checkpoint: bool = True) -> Storey:
        """Show or hide a storey level."""
        st = self._need_storey(sid)
        want = bool(visible)
        if st.visible != want:
            if checkpoint:
                self.checkpoint()
            updated = replace(st, visible=want)
            self.storeys = [updated if s.id == st.id else s for s in self.storeys]
            return updated
        return st

    def set_storey_locked(self, sid: int, locked: bool, *, checkpoint: bool = True) -> Storey:
        """Lock or unlock a storey level."""
        st = self._need_storey(sid)
        want = bool(locked)
        if st.locked != want:
            if checkpoint:
                self.checkpoint()
            updated = replace(st, locked=want)
            self.storeys = [updated if s.id == st.id else s for s in self.storeys]
            return updated
        return st

    def solo_storey(self, sid: int, *, checkpoint: bool = True) -> Storey:
        """Show only storey *sid* and hide all other storeys (one undo step)."""
        target = self._need_storey(sid)
        if checkpoint:
            self.checkpoint()
        self.storeys = [replace(s, visible=(s.id == target.id)) for s in self.storeys]
        return self._need_storey(target.id)

    def show_all_storeys(self, *, checkpoint: bool = True) -> None:
        """Make every storey visible (one undo step)."""
        if any(not s.visible for s in self.storeys):
            if checkpoint:
                self.checkpoint()
            self.storeys = [replace(s, visible=True) for s in self.storeys]

    def storey_buildings(self, sid: int) -> list[Building]:
        """Buildings assigned to storey *sid* or whose base_z sits on that level."""
        st = self._need_storey(sid)
        return [b for b in self.buildings if st_mod.building_on_storey(b, st)]

    def storey_rooms(self, sid: int) -> list:
        """Rooms whose base_z sits on storey *sid*."""
        st = self._need_storey(sid)
        return [r for r in self.rooms if st_mod.room_on_storey(r, st)]

    def _level_footprint(self, sid: int):
        """Union of building and room outer footprints on storey *sid*."""
        from . import rectpoly as rp

        polys = [b.polygon for b in self.storey_buildings(sid)]
        for r in self.storey_rooms(sid):
            try:
                pts = r.to_world(rp.offset(list(r.outline), r.thickness / 2.0))
                polys.append(shapely.Polygon(pts))
            except Exception:
                continue
        return st_mod.footprint_polygon(polys) if polys else None

    def add_floor_slab(self, sid: int, footprint_or_from_level=None,
                       thickness: float = st_mod.DEFAULT_SLAB_THICKNESS, *,
                       name: str | None = None, top_at_elevation: bool = True,
                       checkpoint: bool = True) -> Building:
        """Create a structural floor/roof slab at storey *sid*'s Z elevation.

        *footprint_or_from_level* may be a Shapely Polygon/MultiPolygon, a sequence of (x, y) points,
        another storey id (int) to derive the slab footprint from, or None to derive from *sid*
        (falling back to the storey immediately below *sid*).
        """
        st = self._need_storey(sid)
        t = float(thickness)
        if not math.isfinite(t) or t <= 0:
            raise ValueError("Slab thickness must be greater than 0.")
        poly = None
        if footprint_or_from_level is None:
            poly = self._level_footprint(st.id)
            if poly is None:
                below = [s for s in st_mod.sorted_storeys(self.storeys)
                         if s.id != st.id and s.elevation < st.elevation + 1e-6]
                for prev in reversed(below):
                    poly = self._level_footprint(prev.id)
                    if poly is not None:
                        break
        elif isinstance(footprint_or_from_level, (int, np.integer)) and not isinstance(footprint_or_from_level, bool):
            poly = self._level_footprint(int(footprint_or_from_level))
        else:
            poly = st_mod.footprint_polygon(footprint_or_from_level)
        if poly is None or poly.is_empty or poly.area <= 0:
            raise ValueError("No valid footprint available for this level's floor slab.")
        base_z = float(st.elevation - t) if top_at_elevation else float(st.elevation)
        roof_z = base_z + t
        if checkpoint:
            self.checkpoint()
        slab = Building(
            polygon=orient(poly, 1.0),
            base_z=base_z,
            roof_z=roof_z,
            id=max((x.id for x in self.buildings), default=0) + 1,
            name=str(name or "").strip() or f"{st.name} Slab",
            layer=self.current_layer,
            storey_id=st.id,
        )
        self.buildings.append(slab)
        self._rebuild()
        return slab

    def duplicate_storey_up(self, sid: int, name: str | None = None, *,
                            checkpoint: bool = True) -> Storey:
        """Copy all buildings and rooms on storey *sid* up by storey.height onto a new upper storey
        in one undo step. Returns the newly created upper Storey."""
        from . import rooms as rm

        src = self._need_storey(sid)
        dz = float(src.height)
        new_elev = float(src.elevation + dz)
        src_b = self.storey_buildings(src.id)
        src_r = self.storey_rooms(src.id)
        src_bids = {b.id for b in src_b}
        src_st = [s for s in self.stickers if s.building_id is not None and s.building_id in src_bids]
        if checkpoint:
            self.checkpoint()
        label = str(name or "").strip() or st_mod.next_storey_name(self.storeys)
        dst = Storey(
            id=st_mod.next_storey_id(self.storeys),
            name=label,
            elevation=new_elev,
            height=src.height,
            visible=True,
            locked=False,
        )
        self.storeys = st_mod.sorted_storeys([*self.storeys, dst])
        self.active_storey_id = dst.id
        a = _translation(0.0, 0.0, dz)
        next_b = max((b.id for b in self.buildings), default=0) + 1
        bmap: dict[int, int] = {}
        for b in src_b:
            nb = replace(_transform_building(b, a), id=next_b, storey_id=dst.id)
            next_b += 1
            self.buildings.append(nb)
            bmap[b.id] = nb.id
            if b.id in self.building_textures:
                self.building_textures[nb.id] = dict(self.building_textures[b.id])
            if b.id in self.building_face_textures:
                self.building_face_textures[nb.id] = dict(self.building_face_textures[b.id])
        for st_item in src_st:
            c, n = _transform_sticker_frame(a, st_item.center, st_item.normal)
            self.stickers.append(replace(st_item, center=c, normal=n,
                                         building_id=bmap.get(st_item.building_id), decal=None))
        if src_r:
            next_r = rm.next_id(self.rooms)
            for r in src_r:
                self.rooms.append(replace(r, id=next_r, base_z=float(r.base_z) + dz))
                next_r += 1
        if src_b:
            self._rebuild()
        return dst

    # ------------------------------------------------------------------ outlines
    def extract_outlines(self, params: OutlineParams | None = None, mesh_method: str = "footprint",
                         section_height: float = 1.0, mesh_regularize: bool = False):
        if self.data is None:
            raise ValueError("Open a LAS, BIN or OBJ file first.")
        self.checkpoint()
        if params is not None:
            self.outline_params = params
        p = self.outline_params
        if self.is_outline_file:  # the outlines saved in the file
            self.buildings = [replace(b) for b in self.data.buildings]
        elif self.is_point_cloud:
            self.buildings = outlines_from_points(self.data, p)
        else:
            v, f = self.data.combined()
            self.buildings = outlines_from_mesh(v, f, method=mesh_method, section_height=section_height,
                                                regularize=mesh_regularize, angle_tol=p.angle_tol)
        self._forget_grouped_buildings()
        self.building_textures = {}
        self.building_face_textures = {}
        self.geotiff_follow_surfaces = {}
        self._geotiff_tex_cache = {}
        for st in self.stickers:
            if st.model_id is None:
                st.building_id = self._building_near(st.center)
        if self.building_mesh is not None:
            self._rebuild()
        return self.buildings

    def auto_model(self, terrain: bool = True, trees: bool = True, progress=None) -> dict:
        """One click from the scan to a 3D model, by fixed rules (automodel.py): settings from the point spacing,
        outlines, roof levels, sloping roofs fitted to the points, colours from the scan, ground and trees.
        Replaces the buildings (one undo step) and returns what was made."""
        from . import automodel

        if not self.is_point_cloud:
            raise ValueError("Auto 3D model works on point clouds (LAS, LAZ, XYZ, PTS or a BIN scan). For a mesh, "
                             "use Find outlines.")
        res = automodel.auto_model(self.data, terrain=terrain, trees=trees, progress=progress)  # may raise: nothing changed
        self.checkpoint()
        self.outline_params = res.params
        for b in res.buildings:
            b.layer = self.current_layer
        self.buildings = res.buildings
        self._forget_grouped_buildings()
        self.building_textures = {}
        self.building_face_textures = {}
        self.geotiff_follow_surfaces = {}
        self._geotiff_tex_cache = {}
        for bid, (img, w, h) in res.roof_images.items():
            self.building_textures.setdefault(bid, {})["roof"] = SurfaceTexture(img, w, h, "Scan colours")
        for bid, rgb in res.wall_colours.items():
            self.building_textures.setdefault(bid, {})["walls"] = SurfaceTexture(
                np.full((4, 4, 3), rgb, np.uint8), 1.0, 1.0, "Scan colour")
        self.models = [m for m in self.models if not str(m.source).startswith(AUTO_SOURCE)]
        self._tidy_groups()
        for what, parts, layer_name, colour in (("terrain", [res.terrain] if res.terrain is not None else [],
                                                 "Ground", (150, 160, 120)),
                                                ("trees", res.trees, "Trees", (70, 130, 60))):
            if not parts:
                continue
            if all(lay.name != layer_name for lay in self.layers):
                self.layers.append(Layer(layer_name, colour))
            allv = np.vstack([p.vertices for p in parts])
            lo, hi = allv.min(0), allv.max(0)
            base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            local = [MeshPart(vertices=p.vertices - base, faces=p.faces, uv=p.uv, image=p.image, color=p.color,
                              name=p.name) for p in parts]
            self.models.append(ModelObject(id=self._next_model_id(), name=self._unique_model_name(layer_name),
                                           parts=local, matrix=_translation(*base), layer=layer_name,
                                           source=f"{AUTO_SOURCE}{what}"))
        for st in self.stickers:
            if st.model_id is None:
                st.building_id = self._building_near(st.center)
        self._rebuild()
        return res.report

    def remove_buildings(self, ids):
        """Delete buildings with their stickers, their dimensions and the models made on them (remove_items: a new
        building that takes a deleted one's id must not get its links); buildings on locked layers are left alone."""
        self.remove_items(ids, [])

    def building(self, bid: int) -> Building | None:
        return next((b for b in self.buildings if b.id == bid), None)

    def _building_near(self, point, tol: float = 0.2) -> int | None:
        if not self.buildings:
            return None
        pt = shapely.Point(float(point[0]), float(point[1]))
        best = min(self.buildings, key=lambda b: b.polygon.distance(pt))
        return best.id if best.polygon.distance(pt) <= tol else None

    def _model_at(self, point, grow: float = STICKER_MODEL_GROW) -> int | None:
        """The model whose world box (grown by *grow*) holds *point*; the smallest box wins."""
        c = np.asarray(point, float)[:3]
        best = None
        for m in self.models:
            lo, hi = m.bounds()
            lo, hi = lo - grow, hi + grow
            if np.all(c >= lo) and np.all(c <= hi):
                size = float(np.prod(hi - lo))
                if best is None or size < best[0]:
                    best = (size, m.id)
        return None if best is None else best[1]

    def _owner_at(self, point) -> tuple:
        """(building id, model id) a sticker centred at *point* sticks to: a building first, else a model."""
        c = np.asarray(point, float)
        bid = self._building_near(c)
        if bid is not None:
            b = self.building(bid)
            top = max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z)
            if len(c) < 3 or not self.models or b.base_z - 0.2 <= c[2] <= top + 0.2:
                return bid, None
        mid = self._model_at(c) if len(c) >= 3 else None
        if mid is not None:
            return None, mid
        return bid, None

    def _attach(self, st: Sticker):
        st.building_id, st.model_id = self._owner_at(st.center)

    # ------------------------------------------------------------------ modelling tools
    def add_building(self, polygon, height: float, base_z: float | None = None, checkpoint: bool = True,
                     storey_id: int | None = None):
        """Draw a new building (footprint + height); it stands on the active storey or ground unless *base_z* is given."""
        if polygon.is_empty or polygon.area <= 0:
            raise ValueError("A building needs a footprint with some area.")
        if checkpoint:
            self.checkpoint()
        c = polygon.representative_point()
        active = self.active_storey()
        base = self.ground_z((c.x, c.y)) if base_z is None else float(base_z)
        if base_z is None and active is None:
            base = self._foot_z(polygon, base)
        sid = storey_id if storey_id is not None else (active.id if base_z is None and active is not None else None)
        b = Building(polygon=shapely.geometry.polygon.orient(polygon, 1.0), base_z=base, roof_z=base + float(height),
                     id=max((x.id for x in self.buildings), default=0) + 1, layer=self.current_layer,
                     storey_id=sid)
        self.buildings.append(b)
        panel_data.type_new(self, b.id)  # the element type (IFC) chosen for new buildings
        self._rebuild()
        return b

    def _foot_z(self, polygon, base: float) -> float:
        """The level a new building goes down to so that nothing shows under it: the lowest ground under its corners (on
        a scan) and the foot of a building it touches, when that is at most a storey lower."""
        low = [base]
        if self.is_point_cloud:
            low += [self.base_ground_z(p) for p in np.asarray(polygon.exterior.coords, float)[:-1, :2]]
        near = polygon.buffer(0.02)
        low += [b.base_z for b in self.buildings if b.base_z < base and near.intersects(b.polygon)]
        return float(min(z for z in low if base - z <= 3.0))

    def building_pose(self, ids) -> dict:
        """Copy of buildings and their stickers; pass it as *base* to drag tools so steps don't add up."""
        ids = {int(i) for i in ids}
        return {"buildings": {b.id: replace(b) for b in self.buildings if b.id in ids},
                "stickers": {i: (np.array(st.center, float), np.array(st.normal, float))
                             for i, st in enumerate(self.stickers) if st.building_id in ids},
                "face_textures": {bid: dict(self.building_face_textures[bid])
                                  for bid in ids if bid in self.building_face_textures}}

    def _apply_pose(self, base, poly_fn, sticker_fn, solid_fn=None, matrix=None,
                    follow_roof: bool = False, roof_fn=None):
        """*matrix*: the 4x4 move the buildings make (a roof piece goes with them); without it a roof piece locked
        to its walls (or sitting flush when *follow_roof* is True) is fitted to them again, and a free detached one
        stays where it is."""
        base_ft = base.get("face_textures") or {}
        roof_note = ""
        for i, b in enumerate(self.buildings):
            if b.id in base["buildings"]:
                b0 = base["buildings"][b.id]
                if b0.solid is not None and solid_fn is not None:
                    nb = _with_solid(b0, solid_fn(b0))
                else:
                    nb = replace(b0, polygon=poly_fn(b0))
                if matrix is not None:  # pictures glued to the building go with it (map_piece.py)
                    from .map_piece import composed

                    nb = replace(nb, tex_frame=composed(matrix, getattr(b0, "tex_frame", None)))
                if b0.roof is not None:
                    if matrix is not None:
                        nb = replace(nb, roof=b0.roof.transformed(matrix))
                    elif roof_fn is not None:
                        new_roof = roof_fn(b0, nb)
                        if new_roof is not None:
                            nb = replace(nb, roof=new_roof)
                    elif follow_roof or b0.roof.spec.locked:
                        nb, note = self._refit_one_roof(nb, force=follow_roof)
                        if note:
                            roof_note = note
                self.buildings[i] = nb
                if matrix is None:
                    src_ft = base_ft.get(b0.id) if b0.id in base_ft else self.building_face_textures.get(b0.id)
                    if src_ft:
                        self._migrate_face_textures(b0, nb, source_textures=src_ft, target_id=b0.id)
                        self._roof_photo_stays(b0, nb, src_ft)
                        self._sync_merged_face_textures(b0.id)
        for i, (c, n) in base["stickers"].items():
            if i < len(self.stickers):
                self.stickers[i].center, self.stickers[i].normal = sticker_fn(c.copy(), n.copy())
        self._rebuild()
        if roof_note:
            self.last_roof_note = roof_note

    def move_buildings(self, ids, dx: float, dy: float, checkpoint: bool = True, base=None):
        if checkpoint:
            self.checkpoint()
        base = base or self.building_pose(ids)
        shift = _xy_matrix([[1, 0, dx], [0, 1, dy]])
        self._apply_pose(base, lambda b: affinity.translate(b.polygon, dx, dy),
                         lambda c, n: (c + np.array([dx, dy, 0.0]), n),
                         lambda b: b.solid.transformed(shift), shift)

    def rotate_buildings(self, ids, angle_deg: float, origin=None, checkpoint: bool = True, base=None):
        """Turn buildings about *origin* (default: the middle of their footprints)."""
        if checkpoint:
            self.checkpoint()
        base = base or self.building_pose(ids)
        if origin is None:
            ctr = shapely.union_all([b.polygon for b in base["buildings"].values()]).centroid
            origin = (ctr.x, ctr.y)
        origin = (float(origin[0]), float(origin[1]))

        def turn_sticker(c, n):
            c[:2] = rotate_xy(c[None, :2], angle_deg, origin)[0]
            n[:2] = rotate_xy(n[None, :2], angle_deg, (0.0, 0.0))[0]
            return c, n

        t = np.radians(angle_deg)
        c, s_ = np.cos(t), np.sin(t)
        turn = _xy_matrix([[c, -s_, origin[0] - c * origin[0] + s_ * origin[1]],
                           [s_, c, origin[1] - s_ * origin[0] - c * origin[1]]])
        self._apply_pose(base, lambda b: affinity.rotate(b.polygon, angle_deg, origin=origin), turn_sticker,
                         lambda b: b.solid.transformed(turn), turn)

    def push_pull_wall(self, bid: int, ring: int, edge: int, distance: float, checkpoint: bool = True, base=None):
        """Push one wall out (distance > 0) or pull it in; what hangs on that wall (stickers, doors and windows, on a
        plain block lamps and balconies too) moves with it."""
        from . import room_ops

        base = base or self.building_pose([bid])
        b0 = base["buildings"][bid]
        p, q, n = edge_geometry(b0.polygon, ring, edge)
        recesses, poses = self.on_the_wall(bid, ring, edge, base)
        solid_fn = None
        w_fk = f"wall:{ring}:{edge}"
        if b0.solid is not None:  # a shaped building: push the wall face standing on that edge
            mid = (np.asarray(p) + np.asarray(q)) / 2
            point = (mid[0], mid[1], b0.base_z + 0.25 * max(b0.roof_z - b0.base_z, 0.1))
            f = b0.solid.face_at(point, (n[0], n[1], 0.0), tol=0.05)
            if f is None:
                raise FaceError("Push/Pull that wall's face in the 3D view.")
            moved = room_ops.push_wall_face(b0.solid, f, distance, recesses)  # raises before anything changes
            solid_fn = lambda b: moved  # noqa: E731
            w_fk = f"solid:{int(f)}"
            new_poly = None
        else:
            new_poly = push_pull_polygon(b0.polygon, ring, edge, distance)  # raises before anything changes
        sits_flush = self._roof_sits_flush(b0)
        follow_roof = bool(sits_flush and b0.roof is not None and b0.roof.parametric)
        roof_fn = self._roof_stays(b0, (float(p[0]), float(p[1]), b0.base_z), (n[0], n[1], 0.0), distance)
        if roof_fn is None and sits_flush and b0.roof is not None and not b0.roof.parametric:
            partner = self._merged_partner_for(b0, w_fk)
            if partner and partner.startswith("roof_solid:"):
                rf = int(partner.split(":", 1)[1])
                try:
                    pushed_rs = b0.roof.solid.push_pull(rf, distance)
                except FaceError:
                    pushed_rs = None
                if pushed_rs is not None:
                    def roof_fn(_b0, nb, _rs=pushed_rs):
                        from . import roofs

                        F, eave = roofs.walls_top(nb.solid, nb.polygon, nb.roof_z, near=(_b0.roof.outline, _b0.roof.eave))
                        return replace(_b0.roof.with_solid(_rs), outline=F, eave=eave)
        if checkpoint:
            self.checkpoint()
        seg = shapely.LineString([p, q])

        def move_sticker(c, nn):
            if seg.distance(shapely.Point(c[0], c[1])) < 0.05 and float(np.dot(nn[:2], n)) > 0.9:
                c[:2] += n * distance
            return c, nn

        for pose in poses:
            room_ops.move_groups(self, pose, (n[0] * distance, n[1] * distance))
        self._apply_pose(base, lambda b: new_poly, move_sticker, solid_fn,
                         follow_roof=follow_roof, roof_fn=roof_fn)

    def on_the_wall(self, bid: int, ring: int, edge: int, base) -> tuple:
        """([(key, axes, values)] of the doors and windows in that wall, [item_pose] of all that push_pull_wall takes
        along with it), where the drag from *base* (building_pose) started."""
        from . import room_ops

        key = ("wall_groups", bid, ring, edge)
        if key not in base:
            b0 = base["buildings"][bid]
            p, q, n = edge_geometry(b0.polygon, ring, edge)
            found = room_ops.building_wall_groups(self, b0, p, q, n)
            poses = [room_ops.group_pose(self, [x[0] for x in found])]
            if b0.solid is None:
                at = (*(np.asarray(p, float) + q)[:2] / 2, (b0.base_z + b0.roof_z) / 2)
                poses += [side.pose for side in self.hung_at(b0, at, (n[0], n[1], 0.0), base=base)]
            base[key] = ([x[1:] for x in found], poses)
        return base[key]

    # ------------------------------------------------------------------ rooms (room_ops.py)
    def add_room(self, a, b, mode: str = "new", base_z: float = 0.0, thickness: float = 0.15, angle=None):
        """A room dragged from *a* to *b* (one undo step): room_ops.add_room. Returns (room, names of the doors and
        windows deleted with walls that are gone)."""
        from . import room_ops

        return room_ops.add_room(self, a, b, mode, base_z, thickness, angle)

    def room_pose(self) -> dict:
        from . import room_ops

        return room_ops.room_pose(self)

    def pull_room_wall(self, rid: int, edge: int, distance: float, checkpoint: bool = True, base=None):
        """Pull a room wall with its doors and windows (one undo step): room_ops.pull_room_wall."""
        from . import room_ops

        return room_ops.pull_room_wall(self, rid, edge, distance, checkpoint, base)

    def room_openings(self, rid: int) -> list:
        """Ids of the door and window groups standing in room *rid*'s walls."""
        from . import room_ops, rooms

        return room_ops.room_openings(self, rooms.find(self.rooms, rid))

    def rooms_solid(self):
        """The rooms' walls (doors and windows cut through) and floors as one Solid, or None."""
        from . import room_ops

        return room_ops.rooms_solid(self)

    def rooms_mesh(self):
        """rooms_solid as a pyvista PolyData, or None (drawn by the GUI)."""
        from . import room_ops

        return room_ops.rooms_mesh(self)

    def curve_wall(self, bid: int, ring: int, edge: int, bulge: float, per_turn: int = 24, checkpoint: bool = True,
                   base=None):
        """Bend one wall into an arc whose middle stands *bulge* metres out (in, when negative). The building keeps
        its id, so its colours and textures stay as they are, and its walls keep facing outwards."""
        base = base or self.building_pose([bid])
        b0 = base["buildings"][bid]
        if b0.solid is not None:
            raise FaceError("Curve bends the walls of plain blocks: this building has a shaped roof or edited faces "
                            "(Make block turns it back into one).")
        new_poly = bend_edge(b0.polygon, ring, edge, bulge, per_turn)  # raises before anything changes
        if checkpoint:
            self.checkpoint()
        self._apply_pose(base, lambda b: new_poly, lambda c, n: (c, n))
        return self.building(bid)

    def set_building_height(self, bid: int, height: float, checkpoint: bool = True):
        """The height up to the roof (the eaves of a shaped roof, which keeps its shape, stretched)."""
        if checkpoint:
            self.checkpoint()
        for i, b in enumerate(self.buildings):
            if b.id == bid:
                if b.solid is not None:
                    factor = float(height) / max(b.roof_z - b.base_z, 1e-6)
                    self.buildings[i] = _with_solid(b, b.solid.scaled_z(b.base_z, factor))
                else:
                    self.buildings[i] = replace(b, roof_z=b.base_z + height)
        if self.building_mesh is not None:
            self._rebuild()

    def set_wall_length(self, bid: int, side: int, length: float, checkpoint: bool = True) -> Building:
        """Make side *side* of the building's outline (ring corner *side* to the next) *length* long by moving the
        wall at its far end: everything of this building within WALL_ZONE of that end (outline corners, face corners
        such as the back of a window's recess, pictures) and the groups standing wholly there (a door with its frame)
        slide along the side, so a box stays square, a traced wall a few cm off square moves whole and a recess keeps
        its depth. Raises (and changes nothing) for a length that is not more than 0 or that would fold the building
        over itself."""
        length = _num(length, "length")
        b = self.building(int(bid))
        if b is None:
            raise ValueError(f"There is no building #{bid}.")
        if b.id in self.locked_items()[0]:
            raise ValueError(f"Building #{b.id} is on a locked layer.")
        ring = np.asarray(b.polygon.exterior.coords)[:, :2]
        p, q = ring[int(side)], ring[int(side) + 1]
        old = float(np.linalg.norm(q - p))
        if length <= 0:
            raise ValueError("The length must be more than 0.")
        if old < 1e-9:
            raise ValueError("That side has no length to change.")
        u = (q - p) / old
        far = float(q @ u) - max(1e-4, min(WALL_ZONE, 0.2 * old))  # this far along the side or further: the far wall
        d2 = (length - old) * u
        d3 = np.array([d2[0], d2[1], 0.0])
        folds = ValueError("That length would fold the building over itself.")

        def stretched(coords):
            c = np.asarray(coords, float)[:, :2].copy()
            c[c @ u >= far] += d2
            return c

        poly = shapely.Polygon(stretched(b.polygon.exterior.coords),
                               [stretched(r.coords) for r in b.polygon.interiors])
        if not poly.is_valid or poly.area < 1e-6:
            raise folds
        if b.solid is not None:
            along = b.solid.vertices[:, :2] @ u
            moving = along >= far
            if moving.all() or (~moving).any() and along[moving].min() + (length - old) <= along[~moving].max() + 1e-6:
                raise folds  # the far wall's faces would pass through the rest (a recess poking out the back)
            nb = _with_solid(b, b.solid.move_vertices(np.nonzero(moving)[0], d3))
        else:
            nb = replace(b, polygon=orient(poly, 1.0))
        near = b.polygon.buffer(WALL_ZONE)
        gb, gm = set(), set()
        for g in self.groups:  # whole groups standing on the far wall (a door and its frame), nothing else
            if g.parent is not None or g.locked:
                continue
            ib, im = self.group_items(g.id)
            if b.id in ib or not (ib or im):
                continue
            pts = self._items_points(ib, im)[:, :2]
            if len(pts) and (pts @ u >= far - WALL_ZONE).all() and near.contains(shapely.MultiPoint(pts)):
                gb |= ib
                gm |= im
        if checkpoint:
            self.checkpoint()
        self.buildings = [nb if x.id == b.id else x for x in self.buildings]
        if gb or gm:
            pose = self.item_pose(gb, gm, holes=False)  # (the faces moved above: their holes went with the wall)
            self._apply_transform(pose, _translation(*d3))  # members, axes and their pictures
        for st in self.stickers:
            if st.building_id == b.id and np.asarray(st.center)[:2] @ u >= far:
                st.center = np.asarray(st.center, float) + d3
        self._rebuild()
        return self.building(b.id)

    # ------------------------------------------------------------------ SketchUp-style face editing
    def _face_edit(self, bid: int, fn, checkpoint: bool = True, base=None, follow_roof: bool = False,
                   roof_fn=None, hung=None) -> Building:
        """Change a building's faces: *fn(solid)* returns the new Solid (a block becomes faces first); *roof_fn(b0, nb)*
        its roof piece then. With *base*
        (building_pose, for drags) it starts from that copy every time. *hung* (:meth:`hung_push`): the doors and other
        things that go along with the faces. Raises before anything changes."""
        bid = int(bid)
        b0 = base["buildings"].get(bid) if base else self.building(bid)
        if b0 is None:
            raise ValueError(f"There is no building #{bid}.")
        if bid in self.locked_items()[0]:
            raise ValueError(f"Building #{bid} is on a locked layer.")
        b1 = b0 if hung is None else hung.start
        s0 = _solid_of(b1)
        out = fn(s0)
        if s0.marks and out.marks is None:  # softened / hidden lines stay so, also when a pushed face moved them
            from .line_erase import followed_marks

            out = out.with_marks(followed_marks(s0, out))
        nb = _with_solid(b1, out)
        roof_note = ""
        if nb.roof is not None and roof_fn is not None:
            nb, _ = self._refit_one_roof(replace(nb, roof=roof_fn(b1, nb)))  # (free: only its top is noted)
        elif nb.roof is not None and (follow_roof or nb.roof.spec.locked):
            nb, roof_note = self._refit_one_roof(nb, force=follow_roof)
        if hung is not None:
            nb = hung.done(nb)
        if checkpoint:
            self.checkpoint()
        src_ft = base.get("face_textures", {}).get(bid) if base else None
        if hung is None:
            self._put_building(b0, nb, src_ft)
        else:
            hung.put(self, src_ft)
        self._rebuild()
        if roof_note:
            self.last_roof_note = roof_note
        return self.building(bid)  # as rebuilt: its roof piece fitted to the walls again

    # ------------------------------------------------------------------ roof pieces (roofs.py)
    def _roof_target(self, bid: int, base=None) -> Building:
        bid = int(bid)
        b0 = base["buildings"].get(bid) if base else self.building(bid)
        if b0 is None:
            raise ValueError(f"There is no building #{bid}.")
        if bid in self.locked_items()[0]:
            raise ValueError(f"Building #{bid} is on a locked layer.")
        return b0

    def lifted(self, b: Building) -> Building:
        """*b* with an old roof that is part of its walls lifted off as a hand-made roof piece (the walls keep their
        doors, windows and cuts); *b* itself when it has a roof piece already or no sloping roof. Raises FaceError
        (roofs.LIFT_REFUSED) when walls stand above its lowest roof. Changes nothing in the project."""
        from . import roofs

        if b.roof is not None or b.solid is None:
            return b
        walls, lid, _z = roofs.split_at(b.solid)
        if lid is None:
            return b
        nb = _with_solid(replace(b, solid=None), walls)
        F, eave = roofs.walls_top(walls, nb.polygon, nb.roof_z)
        return replace(nb, roof=roofs.RoofPiece(roofs.RoofSpec("custom"), lid, F, eave))

    def _put_roof(self, b0: Building, nb: Building, checkpoint: bool, note: str = "",
                  source_textures: dict | None = None, faces: dict | None = None,
                  walls: dict | None = None, hung=None) -> Building:
        """*faces*, *walls*: as in :meth:`_put_building`; *hung*: as in :meth:`_face_edit`."""
        if hung is not None:
            nb = hung.done(nb)
        if checkpoint:
            self.checkpoint()
        if hung is None:
            self._put_building(b0, nb, source_textures, faces, walls)
        else:
            hung.put(self, source_textures)
        self._rebuild()
        if note:
            self.last_roof_note = note
        return self.building(b0.id)

    def _put_building(self, b0: Building, nb: Building, source_textures: dict | None = None,
                      faces: dict | None = None, walls: dict | None = None) -> None:
        """*nb* in the place of *b0*, with its paint; the project is not rebuilt. *faces*: {face of the new roof: the
        face of the old one it was}, where that is known: its paint goes along. *walls*: the same for the faces of the
        walls' solid."""
        self.buildings = [nb if b.id == b0.id else b for b in self.buildings]
        old = self.building_face_textures.get(b0.id, {}) if source_textures is None else source_textures
        self._migrate_face_textures(b0, nb, source_textures=source_textures)
        if (faces or walls) and old:
            slot = dict(self.building_face_textures.get(b0.id, {}))
            for part, same in (("roof_solid", faces), ("solid", walls)):
                for f, was in (same or {}).items():
                    slot.pop(f"{part}:{f}", None)
                    if f"{part}:{was}" in old:
                        slot[f"{part}:{f}"] = old[f"{part}:{was}"]
            self.building_face_textures[b0.id] = slot
            if not slot:
                self.building_face_textures.pop(b0.id)
        self._roof_photo_stays(b0, nb, old)
        self._sync_merged_face_textures(b0.id)

    def _roof_photo_stays(self, b0: Building, nb: Building, old: dict | None) -> None:
        """The map's photo on the roof of *b0*, which had the pictures *old*, stays in its place on *nb*'s."""
        if old and b0.roof is not None and nb.roof is not None and nb.roof.solid is not b0.roof.solid:
            from .roof_photo import keep_in_place

            keep_in_place(self, b0, old, b0.id)

    def _roof_from(self, b: Building, spec) -> tuple:
        """(piece, kept, lost): the roof *spec* makes on *b*'s walls, the cuts in *b*'s old roof piece made in it
        again."""
        from . import roofs, wallcut

        if b.roof is not None and not b.roof.spec.locked:  # a free roof: where it is, not on the walls' top
            piece = roofs.build(spec, b.roof.outline, b.roof.eave)
        else:
            near = None if b.roof is None else (b.roof.outline, b.roof.eave)
            piece = roofs.build(spec, *roofs.walls_top(b.solid, b.polygon, b.roof_z, near=near))
        zones = b.roof.solid.zones if b.roof is not None else None
        if not zones:
            return piece, 0, 0
        s, kept, lost = wallcut.recut(piece.solid, zones, floor=-math.inf)
        return replace(piece, solid=s), kept, lost

    def set_roof(self, bid: int, spec, checkpoint: bool = True) -> Building:
        """Put the roof *spec* (roofs.RoofSpec) on building *bid* in place of its roof (one undo step); its walls,
        colours, textures, doors, windows and cuts stay. An old roof that is part of the walls is lifted off first;
        one that can't be (walls above its lowest roof) gives way to walls rebuilt up to the eaves, as a Designs roof
        did (last_roof_note says what was lost). last_recut = (cuts made again, cuts lost)."""
        b0 = self._roof_target(bid)
        note = ""
        try:
            b1 = self.lifted(b0)
            kept0 = lost0 = 0
        except FaceError:
            b1, kept0, lost0 = self._walls_to_the_eaves(b0)
            note = ("The old roof couldn't be lifted off, so the walls were rebuilt up to the eaves with their doors, "
                    "windows and cuts; other wall edits were lost (Undo brings them back).")
        if b0.roof is not None and b0.roof.spec.locked != spec.locked:  # a new type keeps the lock (or freedom)
            spec = replace(spec, locked=b0.roof.spec.locked)
        piece, kept, lost = self._roof_from(b1, spec)
        out = self._put_roof(b0, replace(b1, roof=piece), checkpoint, note)
        self.last_recut = (kept0 + kept, lost0 + lost)
        return out

    def put_roof_at(self, bid: int, spec, point, normal, checkpoint: bool = True) -> Building:
        """set_roof on the block of building *bid* under *point* (the Roof tool's click): see roof_blocks.py."""
        from . import roof_blocks

        self.last_roof_note = ""
        return roof_blocks.put(self, bid, spec, point, normal, checkpoint)

    def _walls_to_the_eaves(self, b: Building) -> tuple:
        """(building, kept, lost): *b*'s walls rebuilt as a block up to its eaves with its doors and windows pushed
        in again and its cuts made again."""
        from . import designs, wallcut

        openings = designs.openings_on(self, b.id)
        walls = designs.cut_openings(Solid.from_prism(b.polygon, b.base_z, b.roof_z), openings)[0]
        walls, kept, lost = wallcut.recut(walls, b.solid.zones if b.solid is not None else None)
        return _with_solid(replace(b, solid=None), walls), kept, lost

    def change_roof(self, bid: int, checkpoint: bool = True, base=None, **settings) -> Building:
        """Change building *bid*'s roof settings (roofs.RoofSpec field names: pitch, rise, shift, turn, overhang,
        thickness, parapet, ...): one undo step, or none with checkpoint=False and *base* (building_pose) for drags.
        A pitch sets the rise from it. A hand-made roof is refused: pick a type to start again."""
        from . import roofs

        b0 = self._roof_target(bid, base)
        piece, kept, lost = self._roof_from(b0, self._changed_spec(b0, settings))
        out = self._put_roof(b0, replace(b0, roof=piece), checkpoint, source_textures=self._paint_of(base, b0.id))
        self.last_recut = (kept, lost)
        return out

    @staticmethod
    def _changed_spec(b0, settings: dict):
        """*b0*'s roof settings with *settings* changed (a pitch sets the rise from it, a rise the pitch)."""
        from . import roofs

        if b0.roof is None:
            raise ValueError(f"Building #{b0.id} has no roof piece.")
        if not b0.roof.parametric:
            raise FaceError(roofs.HAND_MADE)
        settings = dict(settings)
        if "pitch" in settings and "rise" not in settings:
            settings["rise"] = None
        elif "rise" in settings and "pitch" not in settings:
            settings["pitch"] = None
        return replace(b0.roof.spec, **settings)

    def roof_preview(self, bid: int, base=None, **settings) -> Building:
        """Building *bid* as change_roof(**settings) would make it, the project left as it is (the Roof tool's live
        drags draw it)."""
        b0 = self._roof_target(bid, base)
        piece, _kept, _lost = self._roof_from(b0, self._changed_spec(b0, settings))
        walls_top_z = float(b0.solid.vertices[:, 2].max()) if b0.solid is not None else float(b0.roof_z)
        return replace(b0, roof=piece, top_z=max(walls_top_z, piece.top()))  # as _refit_roofs sets it

    def delete_roof(self, bid: int, checkpoint: bool = True) -> Building:
        """Take building *bid*'s roof off (one undo step); the walls stay as they are. An old roof that is part of
        the walls is lifted off and taken away."""
        b0 = self._roof_target(bid)
        b1 = self.lifted(b0)
        if b1.roof is None:
            raise ValueError(f"Building #{b0.id} has no roof piece.")
        top = float(b1.solid.vertices[:, 2].max()) if b1.solid is not None else None
        return self._put_roof(b0, replace(b1, roof=None, top_z=top), checkpoint)

    def roof_face_edit(self, bid: int, fn, checkpoint: bool = True, base=None, hung=None) -> Building:
        """Change building *bid*'s roof by hand: *fn(roof solid)* returns the new Solid; the roof becomes hand-made
        (it keeps its shape when the walls change). An old roof that is part of the walls is lifted off first. *hung*:
        as in :meth:`_face_edit`."""
        b0 = self._roof_target(bid, base)
        b1 = self.lifted(b0 if hung is None else hung.start)
        if b1.roof is None:
            raise ValueError(f"Building #{b0.id} has no roof piece.")
        piece = b1.roof.with_solid(fn(b1.roof.solid))
        return self._put_roof(b0, replace(b1, roof=piece), checkpoint, source_textures=self._paint_of(base, b0.id),
                              hung=hung)

    @staticmethod
    def _paint_of(base, bid: int) -> dict | None:
        """The pictures on building *bid*'s faces in *base* (building_pose); None without a base."""
        return None if base is None else dict((base.get("face_textures") or {}).get(bid) or {})

    def move_roof_line(self, bid: int, a, b, delta, checkpoint: bool = True, base=None, add: bool = False) -> Building:
        """Move a corner (*a* and *b* the same point) or the line from *a* to *b* of building *bid*'s roof by *delta*
        (x, y, z), whatever type of roof it is: the slopes next to it follow, one that bends is folded, and the roof
        keeps its thickness, paint, dormers and cuts (roof_points.py). With *add*, a point of a slope that is no corner
        becomes one. The roof is hand-made then. One undo step; FaceError when it can't go there."""
        from . import roof_points, roofs

        b0, b1 = self._roof_piece(bid, base)
        piece = roof_points.moved(b1.roof, a, b, delta, add)
        paint = self._paint_of(base, b0.id)
        now = self.building_face_textures.get(b0.id, {}) if paint is None else paint
        lost = len(b1.roof.solid.zones or ()) - len(piece.solid.zones or ())
        return self._put_roof(b0, self._with_roof(b1, piece), checkpoint, roofs.CUT_LOST if lost > 0 else "", paint,
                              faces=roof_points.came_from(b1.roof, piece) if now and b1 is b0 else None)

    # ------------------------------------------------------------------ a roof of its own: free or locked (roof_alone.py)
    def _roof_piece(self, bid: int, base=None) -> tuple:
        """(building as it is, building with its roof piece): an old roof that is part of the walls lifted off."""
        b0 = self._roof_target(bid, base)
        b1 = self.lifted(b0)
        if b1.roof is None:
            raise ValueError(f"Building #{b0.id} has no roof piece.")
        return b0, b1

    def _with_roof(self, b1: Building, piece) -> Building:
        walls_top_z = float(b1.solid.vertices[:, 2].max()) if b1.solid is not None else float(b1.roof_z)
        return replace(b1, roof=piece, top_z=max(walls_top_z, piece.top()))  # as _refit_roofs sets it

    def set_roof_locked(self, bid: int, locked: bool = True, checkpoint: bool = True) -> Building:
        """Lock building *bid*'s roof to its walls (it is fitted on them now and whenever they change) or free it (it
        stays where it is when they change, and Move, Scale and Push/Pull can work on it alone). One undo step."""
        b0, b1 = self._roof_piece(bid)
        r = b1.roof
        return self._put_roof(b0, replace(b1, roof=replace(r, spec=replace(r.spec, locked=bool(locked)))), checkpoint)

    def align_roof_to_walls(self, bid: int, checkpoint: bool = True) -> Building:
        """Refit building *bid*'s roof flush onto its current walls' top (one undo step), keeping its locked/free
        setting unchanged so both free and locked roofs can be snapped back flush to the walls anytime."""
        from . import roofs

        b0, b1 = self._roof_piece(bid)
        r = b1.roof
        F, eave = roofs.walls_top(b1.solid, b1.polygon, b1.roof_z, near=(r.outline, r.eave))
        if r.fits(F, eave):
            return b1
        if r.parametric:
            new, note = self._refit_roof_piece(r, F, eave)
        else:
            dx = float(F.centroid.x - r.outline.centroid.x)
            dy = float(F.centroid.y - r.outline.centroid.y)
            dz = float(eave - r.eave)
            moved = r.transformed(_translation(dx, dy, dz))
            new = replace(moved, outline=F, eave=eave)
            note = ""
        return self._put_roof(b0, self._with_roof(b1, new), checkpoint, note)

    def set_roof_size(self, bid: int, width=None, length=None, height=None, checkpoint: bool = True) -> Building:
        """Building *bid*'s roof made *width* across its ridge and *length* along it (eaves to eaves), and *height*
        high (roof_alone.height_of): one undo step; the walls stay as they are. A locked roof's width and length are
        its walls': refused (roof_alone.LOCKED_SIZE)."""
        from . import roof_alone

        b0, b1 = self._roof_piece(bid)
        if b1.roof.spec.locked and (width is not None or length is not None):
            raise ValueError(roof_alone.LOCKED_SIZE)
        piece = roof_alone.sized(b1.roof, width=width, length=length, height=height)
        return self._put_roof(b0, self._with_roof(b1, piece), checkpoint)

    def roof_pushed(self, bid: int, point, normal, distance: float, base=None) -> Building:
        """Building *bid* with the face of its roof under *point* pushed out *distance* as Push/Pull does on a free
        roof (roof_alone.pushed): the project left as it is (the drag draws it)."""
        from . import roof_alone

        _b0, b1 = self._roof_piece(bid, base)
        f = b1.roof.solid.face_at(np.asarray(point, float), normal, tol=0.05)
        if f is None:
            raise FaceError("Click on a face of the roof.")
        piece = roof_alone.pushed(b1.roof, f, distance,
                                  hand=lambda s: self.pushed_face(s, point, normal, distance))
        return self._with_roof(b1, piece)

    def roof_pose(self, bid: int) -> dict:
        """Building *bid*'s roof alone as a pose: pass it as *base* to move_items, rotate_items, scale_items or
        stretch.stretch_items and they move, turn, scale or stretch the roof, not the walls."""
        b = self.building(int(bid))
        if b is None or b.roof is None:
            raise ValueError(f"Building #{bid} has no roof piece.")
        return {"roofs": {b.id: replace(b)}, "face_textures": {b.id: dict(self.building_face_textures.get(b.id, {}))}}

    # ------------------------------------------------------------------ which piece a face is in (roofs.py)
    def mark_edge(self, bid: int, a, b, kind, checkpoint: bool = True):
        """Soften (kind "soft": the line is not drawn), harden ("hard": drawn even on a soft fold) or reset (None)
        the edge from *a* to *b* of the building's walls (the Eraser with Ctrl / Alt). A block becomes faces."""
        return self._face_edit(bid, lambda s: s.marked(a, b, kind), checkpoint)

    # ------------------------------------------------------------------ Intersect Faces & Reverse / Orient Faces
    def intersect_faces(self, bids, scope: str = "model", checkpoint: bool = True) -> dict:
        """Non-destructively imprint intersection lines onto faces of *bids* from overlapping buildings/roofs/models.

        *scope* is ``"model"`` (intersect against every other building, roof, and imported 3D model in the project)
        or ``"selection"`` (intersect only against other buildings/roofs within *bids*). Neither target nor cutter
        solids are deleted; full undo/redo is supported.
        """
        from .solid import intersect_faces as _intersect_solid

        scope = str(scope or "model").lower()
        if scope not in ("model", "selection"):
            raise ValueError(f"Unknown intersect_faces scope {scope!r}; expected 'model' or 'selection'.")
        seen: set[int] = set()
        target_ids: list[int] = []
        for raw in (bids or ()):
            i = int(raw)
            if i not in seen and self.building(i) is not None:
                seen.add(i)
                target_ids.append(i)
        if not target_ids:
            raise ValueError("Select at least one building to intersect faces.")

        pool_buildings = list(self.buildings) if scope == "model" else [self.building(i) for i in target_ids]
        pool_buildings = [b for b in pool_buildings if b is not None]
        wall_solids = {b.id: _solid_of(b) for b in pool_buildings}
        roof_solids = {b.id: b.roof.solid for b in pool_buildings if b.roof is not None and b.roof.solid is not None}
        model_meshes = [m.world_mesh() for m in self.models] if scope == "model" else []

        updates: dict[int, tuple[Solid | None, Solid | None, int]] = {}
        for bid in target_ids:
            b = self.building(bid)
            if b is None:
                continue
            w_cur = wall_solids[bid]
            w_cutters = [s for oid, s in wall_solids.items() if oid != bid]
            w_cutters.extend(roof_solids.values())
            w_cutters.extend(model_meshes)
            w_new = _intersect_solid(w_cur, w_cutters)
            w_changed = (len(w_new.faces) != len(w_cur.faces) or len(w_new.vertices) != len(w_cur.vertices))

            r_new = None
            r_changed = False
            if bid in roof_solids:
                r_cur = roof_solids[bid]
                r_cutters = list(wall_solids.values())
                r_cutters.extend(s for oid, s in roof_solids.items() if oid != bid)
                r_cutters.extend(model_meshes)
                r_new = _intersect_solid(r_cur, r_cutters)
                r_changed = (len(r_new.faces) != len(r_cur.faces) or len(r_new.vertices) != len(r_cur.vertices))

            if w_changed or r_changed:
                added = (len(w_new.faces) - len(w_cur.faces) if w_changed else 0) + (
                    len(r_new.faces) - len(roof_solids[bid].faces) if r_changed else 0
                )
                updates[bid] = (w_new if w_changed else None, r_new if r_changed else None, max(0, added))

        if not updates:
            return {"modified": [], "faces_added": 0, "scope": scope}
        if checkpoint:
            self.checkpoint()
        total_added = 0
        modified: list[int] = []
        for idx, b in enumerate(self.buildings):
            if b.id not in updates:
                continue
            w_new, r_new, added = updates[b.id]
            nb = b
            if w_new is not None:
                if w_new.zones is None and b.solid is not None and b.solid.zones:
                    w_new = w_new.with_zones(b.solid.zones)
                nb = replace(nb, solid=w_new)
            if r_new is not None and nb.roof is not None:
                nb = replace(nb, roof=nb.roof.with_solid(r_new))
            self.buildings[idx] = nb
            modified.append(b.id)
            total_added += added
        self._rebuild()
        return {"modified": modified, "faces_added": total_added, "scope": scope}

    def reverse_face(self, bid: int, point=None, normal=None, face: int | None = None,
                     checkpoint: bool = True, roof_part: bool = False) -> Building:
        """Flip the winding / outward normal of a single picked face on building *bid* (with undo/redo)."""
        b = self.building(int(bid))
        if b is None:
            raise ValueError(f"There is no building #{bid}.")
        idx = self.buildings.index(b)
        use_roof = bool(roof_part and b.roof is not None and b.roof.solid is not None)
        s = b.roof.solid if use_roof else _solid_of(b)
        if face is not None:
            fi = int(face)
        else:
            if point is None:
                raise FaceError("Provide a face index or a 3D point on the face to reverse.")
            p = np.asarray(point, float)[:3]
            fi = s.face_at(p, normal, tol=0.05)
            if fi is None:
                fi = s.face_at(p, None, tol=0.05)
            if fi is None:
                raise FaceError("Click directly on a face of the building to reverse it.")
        new_s = s.reverse_face(fi)
        if checkpoint:
            self.checkpoint()
        if use_roof:
            nb = replace(b, roof=b.roof.with_solid(new_s))
        else:
            if new_s.zones is None and b.solid is not None and b.solid.zones:
                new_s = new_s.with_zones(b.solid.zones)
            nb = replace(b, solid=new_s)
        self.buildings[idx] = nb
        self._rebuild()
        return nb

    def reverse_faces(self, bids, faces=None, checkpoint: bool = True) -> list[int]:
        """Flip the winding / normals of *faces* (or all faces if None) on every building in *bids*."""
        seen: set[int] = set()
        target_ids: list[int] = []
        for raw in (bids or ()):
            i = int(raw)
            if i not in seen and self.building(i) is not None:
                seen.add(i)
                target_ids.append(i)
        if not target_ids:
            raise ValueError("Select at least one building to reverse faces.")
        prepared = []
        for bid in target_ids:
            b = self.building(bid)
            s = _solid_of(b).reverse_faces(faces)
            if s.zones is None and b.solid is not None and b.solid.zones:
                s = s.with_zones(b.solid.zones)
            new_roof = b.roof.with_solid(b.roof.solid.reverse_faces()) if (
                faces is None and b.roof is not None and b.roof.solid is not None
            ) else b.roof
            prepared.append((bid, s, new_roof))
        if checkpoint:
            self.checkpoint()
        by_id = {bid: (s, r) for bid, s, r in prepared}
        for idx, b in enumerate(self.buildings):
            if b.id in by_id:
                s, r = by_id[b.id]
                self.buildings[idx] = replace(b, solid=s, roof=r)
        self._rebuild()
        return target_ids

    def orient_faces(self, bids, checkpoint: bool = True) -> list[int]:
        """Consistently orient all faces of each building in *bids* outward (so exterior faces face out cleanly)."""
        seen: set[int] = set()
        target_ids: list[int] = []
        for raw in (bids or ()):
            i = int(raw)
            if i not in seen and self.building(i) is not None:
                seen.add(i)
                target_ids.append(i)
        if not target_ids:
            raise ValueError("Select at least one building to orient faces.")
        prepared = []
        for bid in target_ids:
            b = self.building(bid)
            s = _solid_of(b).orient_faces()
            if s.zones is None and b.solid is not None and b.solid.zones:
                s = s.with_zones(b.solid.zones)
            new_roof = b.roof.with_solid(b.roof.solid.orient_faces()) if (
                b.roof is not None and b.roof.solid is not None
            ) else b.roof
            prepared.append((bid, s, new_roof))
        if checkpoint:
            self.checkpoint()
        by_id = {bid: (s, r) for bid, s, r in prepared}
        for idx, b in enumerate(self.buildings):
            if b.id in by_id:
                s, r = by_id[b.id]
                self.buildings[idx] = replace(b, solid=s, roof=r)
        self._rebuild()
        return target_ids

    def erase_face_edge(self, bid: int, a, b, *, roof_part: bool = False, checkpoint: bool = True) -> bool:
        """Erase an interior coplanar split edge *(a, b)* on building *bid* (or its roof piece when *roof_part*
        is True) and heal the two coplanar faces back into one surface. Returns True when an edge was erased."""
        bid = int(bid)
        bld = self.building(bid)
        if bld is None or bid in self.locked_items()[0]:
            return False
        if roof_part:
            if bld.roof is None or bld.roof.solid is None:
                return False
            s = bld.roof.solid
            ns = s.erase_coplanar_edge(a, b)
            if ns is None or len(ns.faces) >= len(s.faces):
                return False
            if s.marks and ns.marks is None:
                ns = ns.with_marks(ns.carried_marks(s.marks))
            if checkpoint:
                self.checkpoint()
            nb = replace(bld, roof=bld.roof.with_solid(ns))
            self.buildings = [nb if x.id == bid else x for x in self.buildings]
            self._rebuild()
            return True
        if bld.solid is None:
            return False
        s = bld.solid
        ns = s.erase_coplanar_edge(a, b)
        if ns is None or len(ns.faces) >= len(s.faces):
            return False
        if s.marks and ns.marks is None:
            ns = ns.with_marks(ns.carried_marks(s.marks))
        nb = _with_solid(bld, ns)
        if checkpoint:
            self.checkpoint()
        self.buildings = [nb if x.id == bid else x for x in self.buildings]
        self._rebuild()
        return True

    def view_solid(self, bid: int, base=None) -> Solid:
        """Building *bid* as one solid, its walls and its roof piece (roofs.whole): where the face tools find faces
        and edges, and what they draw while the mouse moves."""
        from . import roofs

        b = base["buildings"].get(int(bid)) if base else self.building(int(bid))
        if b is None:
            raise ValueError(f"There is no building #{bid}.")
        return roofs.whole(b)

    @staticmethod
    def _roof_face(b, point, normal) -> int | None:
        """The face of *b*'s roof piece under *point* (facing *normal*), or None. A point below the eaves on a face
        of the walls is the walls'."""
        if b is None or b.roof is None:
            return None
        p = np.asarray(point, float)
        if p[2] < b.roof.eave - 1e-6 and _solid_of(b).face_at(p, normal, tol=0.01) is not None:
            return None
        return b.roof.solid.face_at(p, normal, tol=0.05)

    @staticmethod
    def _flush(piece, f: int) -> bool:
        """Whether face *f* of roof *piece* stands flush on its walls (a gable triangle, a flat slab's edge with no
        overhang, a parapet's outer face): upright, its foot on the walls' top outline at the eaves."""
        s = piece.solid
        if abs(float(s.normal(f)[2])) > 0.01:
            return False
        V = s.vertices[s.faces[f][0]]
        low = float(V[:, 2].min())
        if abs(low - piece.eave) > 1e-3:
            return False
        foot = V[np.abs(V[:, 2] - low) < 1e-6]
        edge = piece.outline.boundary
        return len(foot) >= 2 and all(edge.distance(shapely.Point(*q[:2])) < 0.01 for q in foot)

    def piece_at(self, bid: int, point, normal, base=None) -> str:
        """"roof" or "walls": which piece of building *bid* the face under *point* belongs to, as Push/Pull sees it
        (a roof face standing flush on a wall, a gable triangle, goes with the walls)."""
        b = base["buildings"].get(int(bid)) if base else self.building(int(bid))
        f = self._roof_face(b, point, normal)
        return "roof" if f is not None and not self._flush(b.roof, f) else "walls"

    def _drawn_on(self, b, point, normal, pts=None) -> tuple:
        """("roof" | "walls", a point on that piece's face): where a line, shape or offset drawn on the face under
        *point* (its points *pts*) goes. Raises FaceError for one drawn across the eaves of a gable end."""
        if b is None or b.roof is None:
            return "walls", point
        n = np.asarray(normal, float)
        rs, ws = b.roof.solid, _solid_of(b)
        P = [np.asarray(point, float)] if pts is None else [np.asarray(q, float) for q in pts]
        in_roof = [rs.face_at(q, n, tol=0.05) is not None for q in P]
        in_walls = [ws.face_at(q, n, tol=0.05) is not None for q in P]
        below_eave = all(q[2] <= b.roof.eave + 1e-6 for q in P)
        above_eave = all(q[2] >= b.roof.eave - 1e-6 for q in P)
        if all(in_walls) and (not all(in_roof) or below_eave):
            piece, s = "walls", ws
        elif all(in_roof):
            piece, s = "roof", rs
        elif any(in_walls) and below_eave:
            piece, s = "walls", ws
        elif any(in_roof) and (above_eave or not any(in_walls)):
            piece, s = "roof", rs
        elif any(in_roof) and any(in_walls):
            raise FaceError("Draw it on the wall or on the roof, not across the eaves.")
        else:
            return "walls", point  # the walls' own check says what is wrong
        mid = np.mean(P, axis=0)
        cands = (np.asarray(point, float), mid, *P)
        rep = next((q for q in cands if s.face_at(q, n) is not None),
                   next((q for q in cands if s.face_at(q, n, tol=0.05) is not None), P[0]))
        return piece, rep

    def _edit_drawn(self, bid: int, point, normal, pts, fn, checkpoint: bool = True):
        """A hand edit *fn(solid, face)* on the face under *point* in the piece the drawing *pts* is on."""
        b0 = self._roof_target(bid)
        piece, p = self._drawn_on(b0, point, normal, pts)
        if piece == "roof":
            return self.roof_face_edit(bid, lambda s: fn(s, self._face(s, p, normal)), checkpoint)
        return self._face_edit(bid, lambda s: fn(s, self._face(s, p, normal)), checkpoint)

    @staticmethod
    def _plane_axes(normal) -> tuple:
        """(u, v): two directions in the plane facing *normal* (u level, v up the plane when it stands upright)."""
        n = np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)
        u = np.cross((0.0, 0.0, 1.0), n)
        if np.linalg.norm(u) < 1e-9:
            u = np.array([1.0, 0.0, 0.0])
        u = u / np.linalg.norm(u)
        return u, np.cross(n, u)

    def _eave_parts(self, b, point, normal, outline3d) -> list | None:
        """[("walls" | "roof", points)] a shape drawn on the face under *point* splits into at *b*'s eaves (on an
        upright face of a gable end, each piece takes its part), or None when it all lies on the walls (as before
        there were roof pieces)."""
        if b is None or b.roof is None:
            return None
        n = np.asarray(normal, float)
        P = np.asarray(outline3d, float)
        eave = b.roof.eave
        roof_only = [("roof", P)] if self._roof_face(b, point, n) is not None else None
        if abs(n[2]) >= 0.3 or P[:, 2].min() >= eave - 1e-6:
            return roof_only
        if P[:, 2].max() <= eave + 1e-6:
            return None
        u, v = self._plane_axes(n)
        o = P[0]
        shape = shapely.make_valid(shapely.Polygon(np.column_stack([(P - o) @ u, (P - o) @ v])))
        cut = float(eave - o[2]) / float(v[2])  # the eave line in the plane
        x0, y0, x1, y1 = shape.bounds
        below = shape.intersection(shapely.box(x0 - 1, y0 - 1, x1 + 1, cut))
        q = below.representative_point() if not below.is_empty else None
        on_wall = q is not None and _solid_of(b).face_at(o + q.x * u + q.y * v, n, tol=0.05) is not None
        if not on_wall and _solid_of(b).face_at(point, n, tol=0.05) is None:  # the wall is found under the part
            return roof_only  # below the eaves, wherever the shape was clicked; none there: it is all on the roof
        out = []
        for piece, keep in (("walls", shapely.box(x0 - 1, y0 - 1, x1 + 1, cut)),
                            ("roof", shapely.box(x0 - 1, cut, x1 + 1, y1 + 1))):
            for part in _polygons(shape.intersection(keep), 1e-6):  # solid._polygons
                xy = np.asarray(orient(part, 1.0).exterior.coords)[:-1]
                out.append((piece, o + xy[:, :1] * u + xy[:, 1:2] * v))
        return out

    def _cut_pieces(self, b0, normal, parts, fn, checkpoint: bool = True) -> Building:
        """Cut each of *parts* (_eave_parts) into its piece of building *b0* with *fn(solid, face, points, floor)*,
        in one undo step. The roof keeps its settings: a Cut doesn't make it hand-made."""
        n = np.asarray(normal, float)
        solids = {"walls": _solid_of(b0), "roof": b0.roof.solid}
        changed = set()
        on_walls = any(piece == "walls" for piece, _pts in parts)
        for piece, pts in parts:
            s = solids[piece]
            u, v = self._plane_axes(n)
            q = shapely.Polygon(np.column_stack([(pts - pts[0]) @ u, (pts - pts[0]) @ v])).representative_point()
            f = s.face_at(pts[0] + q.x * u + q.y * v, n, tol=0.05)
            if f is None and piece == "roof" and on_walls:
                continue  # above a long wall's eaves, under the overhang: cut up to the eaves, as before roof pieces
            if f is None:
                raise FaceError("That doesn't fit on the wall.")
            solids[piece] = fn(s, f, pts, -math.inf if piece == "roof" else None)
            changed.add(piece)
        nb = _with_solid(b0, solids["walls"]) if "walls" in changed else b0
        if "roof" in changed:
            nb = replace(nb, roof=replace(b0.roof, solid=solids["roof"]))
        return self._put_roof(b0, nb, checkpoint)

    @staticmethod
    def _roof_sits_flush(b: Building | None) -> bool:
        """Whether building *b* has a roof piece sitting flush on its walls (locked, or unlocked and still fitted
        to the walls' top outline and eave height)."""
        if b is None or b.roof is None:
            return False
        if b.roof.spec.locked:
            return True
        from . import roofs

        return bool(b.roof.fits(*roofs.walls_top(b.solid, b.polygon, b.roof_z,
                                                  near=(b.roof.outline, b.roof.eave))))

    def _gable_over(self, b, point, normal) -> int | None:
        """The upright face of *b*'s roof (a gable's triangle) that stands on the wall face through *point*, on the same
        plane: to the eye they are one wall. None: no roof, or only a level edge of it there."""
        if b is None or b.roof is None:
            return None
        n, q, s = np.asarray(normal, float), np.asarray(point, float), b.roof.solid
        if abs(float(n[2])) > 0.01:
            return None
        for f in range(len(s.faces)):
            P = s.loop_points(f)
            if float(s.normal(f) @ n) < 0.999 or abs(float((P[0] - q) @ n)) > 0.01 or not self._flush(b.roof, f):
                continue
            e = np.roll(P, -1, axis=0) - P
            if np.any((np.abs(e[:, 2]) > 0.02) & (np.hypot(e[:, 0], e[:, 1]) > 0.02)):
                under = self._wall_point_below_roof_face(b, f, P.mean(axis=0))  # (a lifted roof stands clear of it)
                return f if _solid_of(b).face_at(under, n) is not None else None
        return None

    def _roof_stays(self, b0, point, normal, distance: float):
        """What a free roof does when the wall under it is pushed: fn(b0, nb) -> the roof piece. It stays where it is;
        only a gable's triangle goes with its wall (roofs.with_gable_wall). None: the roof goes with the wall (locked
        to it, or a level edge of it lies flush in the wall, as a flat roof's without eaves)."""
        if b0.roof is None or b0.roof.spec.locked:
            return None
        n, q, s = np.asarray(normal, float), np.asarray(point, float), b0.roof.solid
        f = self._gable_over(b0, q, n)
        if f is None:
            level = any(float(s.normal(g) @ n) > 0.999 and abs(float((s.loop_points(g)[0] - q) @ n)) < 0.01
                        and self._flush(b0.roof, g) for g in range(len(s.faces)))
            return None if level and self._roof_sits_flush(b0) else (lambda _b0, _nb: _b0.roof)

        def fn(_b0, _nb):
            from . import roofs, wallcut

            zones = wallcut.follow_push(s, f, distance, s.zones) if s.zones else None
            return roofs.with_gable_wall(b0.roof, f, distance, zones)
        return fn

    def _both_pushed(self, b0, wall_point, roof_point, normal, distance: float, soft) -> Building:
        """*b0* with a hand-made roof's face flush on a wall pushed with it: the wall under it and that face, by
        *distance*."""
        from . import roofs

        walls = self.pushed_face(_solid_of(b0), wall_point, normal, distance, soft)
        nb = _with_solid(b0, walls)
        F, eave = roofs.walls_top(walls, nb.polygon, nb.roof_z, near=(b0.roof.outline, b0.roof.eave))
        rs = self.pushed_face(b0.roof.solid, roof_point, normal, distance)
        return replace(nb, roof=replace(b0.roof.with_solid(rs), outline=F, eave=eave))

    # ---- what hangs on the faces that are pushed (wall_things.py)
    def _faces_pushed(self, b0, point, normal, soft, roof_alone: bool = False) -> set:
        """{("walls" or "roof", face)}: the faces of *b0* that push_pull_face moves for the one under *point*: all of a
        curved wall, and a wall with the part of the roof that stands on it. None for a free roof: it is stretched."""
        from . import roofs

        f = self._roof_face(b0, point, normal)
        n = np.asarray(normal, float) if f is None else b0.roof.solid.normal(f)
        q = point if f is None else self._wall_point_below_roof_face(b0, f, point)
        walls = _solid_of(b0)
        g = walls.face_at(q, n)
        if f is not None:
            if g is None or roof_alone or not self._flush(b0.roof, f) or not (
                    b0.roof.spec.locked or self._roof_stays(b0, q, n, 0.0) is not None
                    or self._merged_partner_for(b0, f"roof_solid:{int(f)}")):
                edge = b0.roof.parametric and roofs.is_gable_edge(b0.roof.solid, f)
                return {("roof", int(f))} if b0.roof.spec.locked and not edge else set()
        elif g is not None:
            f = self._gable_over(b0, q, n)
            if f is None:
                partner = self._merged_partner_for(b0, f"solid:{int(g)}") or ""
                f = int(partner.split(":")[1]) if partner.startswith("roof_solid:") else None
        faces = [] if g is None else walls.wall_run(g, soft) if soft else [g]
        return {("walls", int(k)) for k in faces} | (set() if f is None else {("roof", int(f))})

    def hung_at(self, b0: Building, point, normal, soft=None, base=None, roof_alone: bool = False) -> list:
        """[wall_things.Side]: the doors, windows and other things on the faces of *b0* that push_pull_face moves at
        *point*. With *base* (building_pose) they are found once, where they were."""
        from . import wall_things

        found = wall_things.hung(self, b0, base)
        return found.on(self._faces_pushed(b0, point, normal, soft, roof_alone)) if found.sides else []

    def hung_push(self, b0: Building, sides, distance: float, copy: bool = False, direction=None, base=None):
        """The push of the *sides* (:meth:`hung_at`) that takes their things along (wall_things.Push), or None when
        there is nothing to take, nor to put back after another push from *base*. Raises FaceError when a door or window
        can't go that far."""
        from . import wall_things

        if not sides or abs(float(distance)) < 1e-9:
            if base is None or not wall_things.hung(self, b0, base).went:
                return None
        return wall_things.Push(b0, wall_things.hung(self, b0, base), sides, distance, copy, direction)

    @staticmethod
    def _face(s: Solid, point, normal) -> int:
        f = s.face_at(point, normal)
        if f is None:
            raise FaceError("Click on a face of the building.")
        return f

    def _wall_point_below_roof_face(self, b0: Building, f: int, point) -> np.ndarray:
        """A point on *b0*'s lower wall face directly beneath flush roof face *f*."""
        n = b0.roof.solid.normal(f)
        q = np.asarray(point, float).copy()
        q[2] = b0.roof.eave - 0.01  # the wall under it, on the same plane
        ws = _solid_of(b0)
        if ws.face_at(q, n) is not None:
            return q
        partner = self._merged_partner_for(b0, f"roof_solid:{int(f)}")
        if partner:
            for fk, _k, _fn, fc, *_ in self._face_records(b0):
                if fk == partner and ws.face_at(fc, n) is not None:
                    return np.asarray(fc, float)
        return q

    def _flush_roof_partner_of_wall(self, b0: Building, point, normal):
        """(roof_face_index, roof_face_centroid, normal) when the lower wall under *point*/*normal* has a 1-to-1
        flush merged roof-wall face above it, else None."""
        w_fk = self._face_key_for_building(b0, point, normal, roof_part=False)
        if not w_fk or w_fk.startswith("roof_solid:"):
            return None
        partner = self._merged_partner_for(b0, w_fk)
        if not partner or not partner.startswith("roof_solid:"):
            return None
        rf = int(partner.split(":", 1)[1])
        rs = b0.roof.solid
        if 0 <= rf < len(rs.faces):
            pts = rs.vertices[rs.faces[rf][0]]
            return rf, pts.mean(axis=0), rs.normal(rf)
        return None

    def face_push_preview(self, bid: int, point, normal, distance: float, base=None,
                          soft: float | None = None, copy: bool = False):
        """(V, F, kinds, view_solid) preview of ``push_pull_face`` on building *bid* with a roof piece, matching
        the final commit (sitting-flush roof follows live; detached free roof stays put)."""
        from . import roofs

        b0 = self._roof_target(bid, base)
        if b0.roof is None:
            return None
        hung = self.hung_push(b0, self.hung_at(b0, point, normal, soft, base), distance, copy, base=base)
        if hung is None:
            nb = self._roofed_pushed(b0, point, normal, distance, soft, copy)
        else:
            nb = hung.done(self._roofed_pushed(hung.start, point, normal, distance, soft, copy))
        bm = extrude_buildings([nb])
        return bm.vertices, bm.faces, bm.kinds, roofs.whole(nb)

    def _roofed_pushed(self, b0: Building, point, normal, distance: float, soft, copy: bool) -> Building:
        """*b0*, which has a roof piece, with the face under *point* pushed."""
        sits_flush = self._roof_sits_flush(b0)
        f = self._roof_face(b0, point, normal)
        q = point if f is None else self._wall_point_below_roof_face(b0, f, point)
        stays = self._roof_stays(b0, q, normal if f is None else b0.roof.solid.normal(f), distance)
        if stays is not None:  # a free roof: only this wall, with its gable's triangle
            walls = self.pushed_face(_solid_of(b0), q, normal if f is None else b0.roof.solid.normal(f), distance, soft,
                                     copy)
            nb = _with_solid(b0, walls)
            return replace(nb, roof=stays(b0, nb))
        if f is None:
            if sits_flush and not b0.roof.parametric and not copy:
                hit_r = self._flush_roof_partner_of_wall(b0, point, normal)
                if hit_r is not None:
                    _rf, rpt, rn = hit_r
                    return self._both_pushed(b0, point, rpt, rn, distance, soft)
            walls = self.pushed_face(_solid_of(b0), point, normal, distance, soft, copy)
            nb = _with_solid(b0, walls)
            if sits_flush and (b0.roof.parametric or b0.roof.spec.locked):
                nb, _ = self._refit_one_roof(nb, force=True)
            return nb
        # Flush merged roof-wall face (gable triangle, shed/parapet wall, etc.)
        n = b0.roof.solid.normal(f)
        q = self._wall_point_below_roof_face(b0, f, point)
        if b0.roof.parametric:
            walls = self.pushed_face(_solid_of(b0), q, n, distance, soft, copy)
            return self._refit_one_roof(_with_solid(b0, walls), force=True)[0]
        return self._both_pushed(b0, q, point, n, distance, soft)

    def push_pull_face(self, bid: int, point, normal, distance: float, checkpoint: bool = True, base=None,
                       soft: float | None = None, copy: bool = False, roof_alone: bool = False):
        """Push/Pull the face under *point*: out along its normal (in, if *distance* is negative). With *soft* (the
        Soften angle) the other facets of the curved or many-sided wall (or band) it is part of move with it, as one
        surface with mitred corners (Solid.wall_run).
        A wall goes alone, with the gable's triangle on it (unless *roof_alone*: the press was for the roof); a free roof
        stays where it is (_roof_stays), one locked to its walls is fitted to them again. Its doors, windows and what
        else hangs on it go along (wall_things.py)."""
        was = self._roof_target(bid, base)
        hung = self.hung_push(was, self.hung_at(was, point, normal, soft, base, roof_alone), distance, copy, base=base)
        b0 = was if hung is None else hung.start
        src_ft = self._paint_of(base, was.id)
        sits_flush = self._roof_sits_flush(b0)
        f = self._roof_face(b0, point, normal)
        n = np.asarray(normal, float) if f is None else b0.roof.solid.normal(f)
        q = point if f is None else self._wall_point_below_roof_face(b0, f, point)
        if f is None or (not roof_alone and self._flush(b0.roof, f) and _solid_of(b0).face_at(q, n) is not None):
            stays = self._roof_stays(b0, q, n, distance)
            if stays is not None:  # a free roof: only this wall, with its gable's triangle
                return self._face_edit(bid, lambda s: self.pushed_face(s, q, n, distance, soft, copy), checkpoint, base,
                                       roof_fn=stays, hung=hung)
        if f is None:
            if sits_flush and b0.roof is not None and not b0.roof.parametric and not copy:
                hit_r = self._flush_roof_partner_of_wall(b0, point, normal)
                if hit_r is not None:
                    _rf, rpt, rn = hit_r
                    return self._put_roof(was, self._both_pushed(b0, point, rpt, rn, distance, soft), checkpoint,
                                          source_textures=src_ft, hung=hung)
            from . import line_erase

            follow = bool(sits_flush and b0.roof is not None and b0.roof.parametric)
            sheet = line_erase.is_level_sheet(b0)
            nb = self._face_edit(bid, lambda s: self.pushed_face(s, point, normal, distance, soft, copy),
                                 checkpoint, base, follow_roof=follow, hung=hung)
            return line_erase.settled_block(self, nb.id, b0.base_z) if sheet else nb  # a drawn face is a block now
        is_flush_merged = (
            not roof_alone
            and sits_flush
            and self._flush(b0.roof, f)
            and (b0.roof.spec.locked or self._merged_partner_for(b0, f"roof_solid:{int(f)}") is not None)
        )
        if not is_flush_merged:
            from . import roofs

            edge = not copy and b0.roof.parametric and roofs.is_gable_edge(b0.roof.solid, f)  # a gable end's edge alone
            if edge or not b0.roof.spec.locked:  # free roof (slope/overhang/barge, detached, or roof_alone): roof only
                return self._put_roof(was, self.roof_pushed(bid, point, normal, distance, base), checkpoint,
                                      source_textures=src_ft)
            return self.roof_face_edit(bid, lambda s: self.pushed_face(s, point, normal, distance, soft), checkpoint,
                                       base, hung)
        n = b0.roof.solid.normal(f)
        q = self._wall_point_below_roof_face(b0, f, point)
        if b0.roof.parametric:
            return self._face_edit(bid, lambda s: self.pushed_face(s, q, n, distance, soft, copy), checkpoint, base,
                                   follow_roof=True, hung=hung)
        return self._put_roof(was, self._both_pushed(b0, q, point, n, distance, soft), checkpoint,
                              source_textures=src_ft, hung=hung)

    def pushed_face(self, s: Solid, point, normal, distance: float, soft: float | None = None,
                    copy: bool = False) -> Solid:
        """Solid *s* with the face under *point* pushed or pulled, as push_pull_face does, without changing the
        project (the Push/Pull drag draws it while the mouse moves; ui/facetools.py). A Cut's end face takes its cut
        zone along, so the cut's sides keep the wall's look (wallcut.follow_push). With *copy* (SketchUp's Ctrl)
        a pull leaves the face where it was: new side faces, the faces round it unstretched."""
        f = self._face(s, point, normal)
        out = s.push_pull(s.wall_run(f, soft) if soft else f, distance, new_sides=bool(copy) and distance > 0)
        if s.zones:
            from . import wallcut

            out = out.with_zones(wallcut.follow_push(s, f, distance, s.zones))
        return out

    def line_round(self, bid: int, z: float, checkpoint: bool = True):
        """A level line round every wall of the building at height *z* (in the same heights as base_z): each wall it
        crosses is split there, ready to push the band above or below it in or out."""
        return self._face_edit(bid, lambda s: s.cut_walls(z), checkpoint)

    def push_pull_band(self, bid: int, z: float, distance: float, above: bool = True, checkpoint: bool = True,
                       base=None):
        """Pull the band of walls just above a line round at height *z* (below it, with above=False) out by
        *distance*, or push it in when negative, all the way round with mitred corners."""
        def fn(s):
            faces = s.band_faces(z, above)
            if not faces:
                raise FaceError(f"There is no line round the walls at {z:.2f} m: draw one first.")
            return s.push_pull(faces, distance)

        return self._face_edit(bid, fn, checkpoint, base)

    def pull_roof_edge(self, bid: int, point, distance: float, thickness: float | None = None, checkpoint: bool = True,
                       base=None, soft: float | None = None):
        """Pull the side of the flat roof under *point* (a point on the roof near that side) out sideways by
        *distance*, or in when negative: the roof grows over the gap to the next block, with the top of the walls
        under it (Solid.pull_roof_edge). One undo step; the building keeps its id, colours and textures."""
        return self._face_edit(bid, lambda s: self.roof_edge_pulled(s, point, distance, thickness, soft), checkpoint,
                               base)

    @staticmethod
    def roof_edge_pulled(s: Solid, point, distance: float, thickness: float | None = None,
                         soft: float | None = None) -> Solid:
        """Solid *s* with the side of its flat roof nearest *point* pulled out (see pull_roof_edge), without changing
        the project: the Push/Pull drag draws it while the mouse moves."""
        f = s.face_at(point, (0.0, 0.0, 1.0), tol=0.1)
        if f is None:
            raise FaceError("Press on a flat roof, near the side to pull out.")
        if not distance:
            return s
        return s.pull_roof_edge(f, point, distance, ROOF_EDGE_THICKNESS if thickness is None else thickness,
                                20.0 if soft is None else soft)

    def roof_edge_gaps(self, bid: int, point, base=None) -> list:
        """How far the side of building *bid*'s flat roof nearest *point* can go out before it meets the next block:
        [(gap in m, other building's id)], nearest first. The other block's wall must face back across the gap and
        stand over part of this side's length. Empty for a curved side or when nothing is in front of it."""
        b0 = base["buildings"].get(int(bid)) if base else self.building(bid)
        if b0 is None:
            return []
        s = _solid_of(b0)
        f = s.face_at(point, (0.0, 0.0, 1.0), tol=0.1)
        found = None if f is None else s.roof_edge(f, point)
        if found is None:
            return []
        a, b, walls = found
        n = s.normal(walls[0])
        if any(float(np.dot(s.normal(w), n)) < 0.9999 for w in walls):
            return []  # a curved wall: no one plane to measure from
        n = np.array([n[0], n[1], 0.0]) / max(float(np.hypot(n[0], n[1])), 1e-12)
        e = np.array([-n[1], n[0], 0.0])
        p0 = s.vertices[a]
        pts = s.vertices[[i for w in walls for i in s.faces[w][0]]]
        s0, s1 = float((pts @ e).min()), float((pts @ e).max())
        out = {}
        for o in self.buildings:
            if o.id == int(bid):
                continue
            so = _solid_of(o)
            for g in range(len(so.faces)):
                ng = so.normal(g)
                if abs(ng[2]) > 0.1 or float(np.dot(ng, n)) > -0.98:
                    continue
                q = so.vertices[so.faces[g][0]]
                gap = float(np.dot(q[0] - p0, n))
                t0, t1 = float((q @ e).min()), float((q @ e).max())
                if gap > 0.01 and min(s1, t1) - max(s0, t0) > 0.05:
                    out[o.id] = min(gap, out.get(o.id, gap))
        return sorted((g, i) for i, g in out.items())

    def draw_on_face(self, bid: int, point, normal, points):
        """Draw a shape (3D points on the face under *point*): it becomes a face of its own, ready to Push/Pull. On a
        roof piece it is a hand edit of the roof."""
        return self._edit_drawn(bid, point, normal, points, lambda s, f: s.draw_on_face(f, points))

    def cut_shape(self, bid: int, point, normal, outline3d, depth: float, through: bool = False,
                  checkpoint: bool = True):
        """Cut a shape (3D points on the face under *point*: a square, circle, curve or free drawing) into the
        building: pushed in (*depth* < 0, stopping 2 cm short of the far side), pulled out (> 0), right through a
        wall (*through*) or only drawn (0). One undo step; the cut's faces keep the look of the face it was cut from.
        A shape on a gable end across the eaves of a roof piece is cut into both, each its part; a cut in a roof
        piece keeps its settings and comes back when it is made again (roofs.py)."""
        from . import wallcut

        b0 = self._roof_target(bid)
        parts = self._eave_parts(b0, point, normal, outline3d)
        if parts is None:
            def fn(s):
                f = self._face(s, point, normal)
                return wallcut.cut(s, wallcut.plan_cut(s, f, outline3d), depth, through)

            return self._face_edit(bid, fn, checkpoint)
        return self._cut_pieces(b0, normal, parts, lambda s, f, pts, floor: wallcut.cut(
            s, wallcut.plan_cut(s, f, pts, floor=floor), depth, through), checkpoint)

    def split_face(self, bid: int, point, normal, a, b, *more):
        """Split the face under *point* with a line from *a* to *b* (both on its edges), or with a bent line a, b,
        more... from one edge to another. On a roof piece it is a hand edit of the roof."""
        return self._edit_drawn(bid, point, normal, (a, b, *more), lambda s, f: s.split_face(f, a, b, *more))

    def offset_face(self, bid: int, point, normal, distance: float):
        """A copy of the face's outline *distance* inside it (for a parapet, a window frame, a roof light). On a roof
        piece it is a hand edit of the roof."""
        return self._edit_drawn(bid, point, normal, None, lambda s, f: s.offset_face(f, distance))

    def move_drawn(self, bid: int, point, normal, delta=(0.0, 0.0, 0.0), angle: float = 0.0, centre=None,
                   checkpoint: bool = True, base=None):
        """Move the shape drawn flat on the face under *point* (a Rectangle on a wall or roof, not yet pushed or
        pulled) by *delta* along its face and turn it *angle* degrees about *centre* (its middle when None): the face
        heals where it was (drawnshape.py). On a roof piece it is a hand edit of the roof. With *base* (building_pose,
        for drags) it starts from that copy."""
        from . import drawnshape

        b0 = self._roof_target(bid, base)
        piece, p = self._drawn_on(b0, point, normal)

        def fn(s):
            return drawnshape.move_drawn(s, self._face(s, p, normal), delta, angle, centre)

        if piece == "roof":
            return self.roof_face_edit(bid, fn, checkpoint, base)
        return self._face_edit(bid, fn, checkpoint, base)

    def move_edge(self, bid: int, a, b, delta, checkpoint: bool = True, base=None):
        """Move the edge from *a* to *b* by *delta* (x, y, z): pull a ridge line up for a gable roof. An edge of a
        roof piece only (a ridge, a hip) is a hand edit of the roof; one the walls have too moves the walls.
        A move that would push the building's faces through each other is refused (edge_moves.py). The doors, windows and
        other things on the walls that turn with it go along (edge_things.py)."""
        from . import edge_things, wall_things

        b0 = self._roof_target(bid, base)
        if (b0.roof is not None and edge_things.has_corners(b0.roof.solid, (a, b))
                and not edge_things.has_corners(_solid_of(b0), (a, b))):
            return self.move_roof_line(bid, a, b, delta, checkpoint, base)
        go = edge_things.Stretch(b0, wall_things.hung(self, b0, base), (a, b), delta)
        return self._face_edit(bid, go.moved, checkpoint, base, hung=go)

    def make_block(self, bid: int):
        """Back to a plain block (footprint and height), dropping shaped roofs and face edits."""
        b = self.building(int(bid))
        if b is None or b.solid is None:
            return b
        self.checkpoint()
        nb = replace(b, solid=None, top_z=None)
        self.buildings = [nb if x.id == b.id else x for x in self.buildings]
        self._migrate_face_textures(b, nb)
        self._rebuild()
        return nb

    # ------------------------------------------------------------------ imported 3D models
    def model(self, mid: int) -> ModelObject | None:
        return next((m for m in self.models if m.id == mid), None)

    def _unique_model_name(self, base: str) -> str:
        base = str(base).strip() or "Model"
        taken = {m.name for m in self.models}
        if base not in taken:
            return base
        k = 2
        while f"{base} {k}" in taken:
            k += 1
        return f"{base} {k}"

    def _next_model_id(self) -> int:
        return max((m.id for m in self.models), default=0) + 1

    def scene_bounds(self) -> tuple | None:
        """(min xyz, max xyz) of every building and model, or None for an empty scene."""
        lo, hi = [], []
        for b in self.buildings:
            x0, y0, x1, y1 = b.polygon.bounds
            lo.append([x0, y0, b.base_z])
            hi.append([x1, y1, max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z)])
        for m in self.models:
            a, b = m.bounds()
            lo.append(a)
            hi.append(b)
        if not lo:
            return None
        return np.min(lo, axis=0), np.max(hi, axis=0)

    def import_model(self, path, up_axis: str = "auto", unit_scale: float = 1.0, position=None) -> ModelObject:
        """Bring a 3D model file into the scene (one undo step).

        It is scaled by *unit_scale* (e.g. 0.001 for a file in millimetres) and stands with the middle of its
        base at *position* (x, y[, z]); by default at the origin in an empty scene, else 2 m to the +X side of
        everything already there. It goes on the current layer."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext in (".kmz", ".kml"):
            raise ValueError(f"{path.name} is a Google Earth file: bring it in with ☰ Map → Import Google Earth "
                             "(KMZ, KML)…, or open it, so its models go to their place on the map.")
        from .gdb_import import is_gdb_path

        if is_gdb_path(path):
            raise ValueError(f"{path.name} is an Esri File Geodatabase: bring it in with ☰ Map → Import File "
                             "Geodatabase (GDB)…, or open it, so its buildings go to their place on the map.")
        if ext not in MODEL_EXTS and ext not in OWN_EXTS:
            kinds = ", ".join(sorted(MODEL_EXTS | OWN_EXTS))
            raise ValueError(f"{path.name}: {ext or 'this'} files can't be imported. Use one of {kinds}.")
        scale = _num(unit_scale, "unit scale")
        if scale <= 0:
            raise ValueError("The unit scale must be more than 0.")
        if position is not None:
            pos = [_num(c, "position") for c in list(position)[:3]]
            if len(pos) < 2:
                raise ValueError("The position must be (x, y) or (x, y, z).")
            pos = (pos + [0.0])[:3]
        if not path.is_file():
            raise ValueError(f"{path.name} was not found.")
        try:
            data = load_mesh(path, up_axis)
        except ValueError as e:
            raise ValueError(f"{path.name} has no surfaces (triangles) to import.") from e
        except Exception as e:  # a broken or unreadable file
            if type(e).__name__ == "SketchUpUnavailable":  # the window shows how to set up the SketchUp SDK
                raise
            raise ValueError(f"Could not read {path.name}: {e}") from e
        if isinstance(data, PointCloud):
            raise ValueError(f"{path.name} is a point cloud, not a 3D model: it has no surfaces to import.")
        parts = [p for p in data.parts if len(p.faces)]
        if not parts:
            raise ValueError(f"{path.name} has no surfaces (triangles) to import.")
        allv = np.vstack([np.asarray(p.vertices, float) for p in parts]) * scale
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        local = [MeshPart(vertices=np.asarray(p.vertices, float) * scale - base,
                          faces=np.asarray(p.faces, np.int64), uv=p.uv, image=p.image, color=p.color,
                          name=p.name or f"part{i}")
                 for i, p in enumerate(parts)]
        if position is None:
            sb = self.scene_bounds()
            pos = [0.0, 0.0, 0.0] if sb is None else \
                [float(sb[1][0]) + MODEL_GAP + (hi[0] - lo[0]) / 2, float(sb[0][1] + sb[1][1]) / 2, 0.0]
        self.checkpoint()
        m = ModelObject(id=self._next_model_id(), name=self._unique_model_name(path.stem), parts=local,
                        matrix=_translation(*pos), layer=self.current_layer, source=str(path.resolve()))
        m.import_note = getattr(data, "note", "")
        self.models.append(m)
        from . import geodetect  # a file that knows its place: the model goes there, or the scene is placed

        geodetect.place_imported(self, path, m, data, scale, base)
        return m

    def import_kmz(self, path, height: float = 6.0):
        """A Google Earth KMZ / KML file (one undo step): its 3D models stand where the file says and its outlines
        become buildings (*height* m tall when the file gives none); a design with no place yet takes the file's
        place, and a placemark pin alone says where the design is. Returns a kmz_import.KmzResult."""
        from . import kmz_import

        self.location_note, self.location_guess, self.location_offer = "", None, None
        return kmz_import.import_kmz(self, path, height)

    def import_gdb(self, path, height: float = 6.0):
        """An Esri File Geodatabase (the .gdb folder, a file in it, or a .zip holding one; one undo step): outline
        layers become buildings (*height* m tall when the file gives none), 3D layers (MultiPatch) become models, each
        where the file says on the map; a design with no place yet takes the file's. Returns a gdb_import.GdbResult."""
        from . import gdb_import

        self.location_note, self.location_guess, self.location_offer = "", None, None
        return gdb_import.import_gdb(self, path, height)

    def _photo_local(self, xy, epsg, name: str) -> np.ndarray:
        """A placed photo's corners (real-world X, Y in EPSG:*epsg*, or in the design's own real-world numbers when
        None) as the design's x, y. A design not on the map yet takes the photo's place, as an imported GIS file
        does: a system in metres becomes its Location, degrees place it by latitude and longitude, and real-world
        numbers with no system named are kept as its offset for the Location window to ask about."""
        from .geo import Location
        from .geodetect import has_real_coordinates, location_putting

        xy = np.asarray(xy, float)[:, :2]
        xyz = np.column_stack([xy, np.zeros(len(xy))])
        loc, off = self.location, np.asarray(self.offset, float)
        sb = self.scene_bounds()
        empty = sb is None and self.data is None
        mid = np.zeros(2) if sb is None else (np.asarray(sb[0], float)[:2] + np.asarray(sb[1], float)[:2]) / 2
        cx, cy = xy.mean(axis=0)
        code = None
        if epsg is not None:
            from .gdb_import import _metric_epsg

            import pyproj

            code = _metric_epsg(pyproj.CRS.from_epsg(int(epsg)))
        if epsg is not None and loc.is_set and not (loc.epsg is not None and loc.epsg == code):
            return self.geo_frame().to_local(xyz, crs=f"EPSG:{int(epsg)}")[:, :2]  # another system: turned into ours
        if not loc.is_set and epsg is not None:
            if code is not None:
                if not has_real_coordinates(off):  # the design's own numbers: they now mean these ones
                    self.offset = np.array([round(cx) - (0.0 if empty else mid[0]),
                                            round(cy) - (0.0 if empty else mid[1]), float(off[2])])
                self.location = Location(epsg=code)
            else:  # degrees, feet, Web Mercator: by latitude and longitude, the photo under the design's middle
                import pyproj

                tr = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(int(epsg)), pyproj.CRS.from_epsg(4326),
                                                 always_xy=True)
                lon0, lat0 = (float(v) for v in tr.transform(cx, cy))
                self.location = location_putting(mid, lon0, lat0, 0.0, 0.0)
                self.location_note = f"Placed on the map from {name}: {self.location.describe()}"
                return self.geo_frame().to_local(xyz, crs=f"EPSG:{int(epsg)}")[:, :2]
            self.location_note = f"Placed on the map from {name}: {self.location.describe()}"
        elif not loc.is_set and not has_real_coordinates(off) and max(abs(cx), abs(cy)) > 1000.0:
            # real-world numbers with no system named: kept as the design's offset; the Location window asks
            self.offset = np.array([round(cx) - (0.0 if empty else mid[0]), round(cy) - (0.0 if empty else mid[1]),
                                    float(off[2])])
            self.location_guess = {"what": name}
        return xy - np.asarray(self.offset, float)[:2]

    def add_photo_ground(self, image_path, corners=None, epsg=None, image=None, local_corners=None) -> ModelObject:
        """Lay an aerial photo flat on the ground as a model (one undo step), just above the ground so the
        buildings stand on it.

        *corners* (upper left, upper right, lower right, lower left, in real-world X, Y as a world file or a GeoTIFF
        gives them, in EPSG:*epsg* when the file says) place it exactly (see _photo_local). *local_corners* (four
        scene-local X, Y points in the same order) place a non-georeferenced photo at an exact spot without touching
        the project's location or offset. Without either it lies under the middle of the design, its longest side
        1.3 x the design's longest side (20 m in an empty scene), for the user to move, turn and scale into place.
        *image* is the photo already read (photo_ground.load_photo)."""
        from .photo_ground import ground_part, load_photo

        path = Path(image_path)
        if image is None:
            try:
                image = load_photo(path)
            except Exception as e:
                raise ValueError(f"Could not read the photo {path.name}: {e}") from e
        h, w = image.shape[:2]
        if local_corners is not None:
            local = np.asarray(local_corners, float)
            if local.shape != (4, 2) or not np.all(np.isfinite(local)):
                raise ValueError("local_corners must be four finite (X, Y) ground points.")
            a1 = abs(float((local[1, 0] - local[0, 0]) * (local[2, 1] - local[0, 1])
                           - (local[1, 1] - local[0, 1]) * (local[2, 0] - local[0, 0])))
            a2 = abs(float((local[2, 0] - local[0, 0]) * (local[3, 1] - local[0, 1])
                           - (local[2, 1] - local[0, 1]) * (local[3, 0] - local[0, 0])))
            if 0.5 * (a1 + a2) <= 1e-8:
                raise ValueError("local_corners must enclose a non-zero area.")
        elif corners is not None:
            local = self._photo_local(corners, epsg, path.name)
        else:
            sb = self.scene_bounds()
            if sb is None:
                centre, longest = np.zeros(2), 20.0
            else:
                lo, hi = (np.asarray(v, float) for v in sb)
                centre, longest = (lo[:2] + hi[:2]) / 2, 1.3 * float(max(hi[:2] - lo[:2]))
                longest = longest if longest > 0 else 20.0
            sx, sy = (longest, longest * h / w) if w >= h else (longest * w / h, longest)
            local = centre + np.array([[-sx, sy], [sx, sy], [sx, -sy], [-sx, -sy]]) / 2
        middle = local.mean(axis=0)
        z = self.base_ground_z() + 0.005  # the real ground, not the level being drawn on (a storey 3 m up)
        self.checkpoint()
        m = ModelObject(id=self._next_model_id(), name=self._unique_model_name(path.stem),
                        parts=[ground_part(image, local - middle)], matrix=_translation(middle[0], middle[1], z),
                        layer=self.current_layer, source=str(path.resolve()))
        self.models.append(m)
        self._refresh_geotiff_textures()
        return m

    def import_dxf(self, drawing, layers=None, unit_scale: float | None = None, height: float = 6.0,
                   min_area: float = 1.0) -> list[Building]:
        """Closed outlines of an AutoCAD drawing become buildings (one undo step). See dxf_import for which outlines.

        *drawing* is a path or a dxf_import.DxfDrawing; *layers* the drawing's layers to take (default: those that
        are on). *unit_scale* is metres per drawing unit (default: what the file says, else metres). Buildings with
        no height in the drawing are *height* m tall. Each goes on the layer of the same name, made if missing in
        the drawing's colour. In an empty scene a drawing in real-world coordinates is moved near the origin and
        the offset kept, so exports are in the drawing's coordinates again."""
        from . import dxf_import

        if not isinstance(drawing, dxf_import.DxfDrawing):
            drawing = dxf_import.read_dxf(drawing)
        name = Path(drawing.path).name
        scale = _num(unit_scale, "unit scale") if unit_scale is not None else (drawing.unit_scale or 1.0)
        if scale <= 0:
            raise ValueError("The unit scale must be more than 0.")
        h0 = _num(height, "height")
        if h0 <= 0:
            raise ValueError("The height must be more than 0.")
        fps = dxf_import.footprints(drawing, layers, scale, float(min_area))
        if not fps:
            raise ValueError(f"{name} has no closed outlines on the chosen layers (open lines, text and "
                             "dimensions are left out).")
        self.checkpoint()
        if not self.buildings and not self.models and self.data is None:
            x0 = min(fp.polygon.bounds[0] for fp in fps)
            y0 = min(fp.polygon.bounds[1] for fp in fps)
            x1 = max(fp.polygon.bounds[2] for fp in fps)
            y1 = max(fp.polygon.bounds[3] for fp in fps)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            self.offset = np.array([round(cx), round(cy), 0.0]) if max(abs(cx), abs(cy)) > 1000 else np.zeros(3)
        ox, oy, oz = (float(v) for v in self.offset)
        next_id = max((b.id for b in self.buildings), default=0) + 1
        new = []
        for fp in fps:
            lay = next((x for x in self.layers if x.name.lower() == fp.layer.lower()), None)
            if lay is None:
                info = drawing.layers.get(fp.layer)
                lay = Layer(fp.layer, tuple(info.color) if info else self._next_layer_color())
                self.layers.append(lay)
            poly = orient(affinity.translate(fp.polygon, -ox, -oy), 1.0)
            c = poly.representative_point()
            base = self.ground_z((c.x, c.y)) if fp.base_z is None else fp.base_z - oz
            b = Building(polygon=poly, base_z=base, roof_z=base + (fp.height or h0), id=next_id, layer=lay.name)
            next_id += 1
            new.append(b)
        self.buildings.extend(new)
        self._rebuild()
        from . import geodetect  # a drawing in real-world coordinates: its place, or a guess to confirm

        geodetect.place_drawing(self, drawing.path)
        return new

    # ------------------------------------------------------------------ ArcGIS scene layer packages (SLPK)
    def read_geo(self, path) -> dict:
        """import_geo's slow half, reading the file: safe on a helper thread, as it changes nothing."""
        return self._read_geo(Path(path))

    def import_geo(self, path, height: float = 6.0, content: dict | None = None) -> GeoImport:
        """Bring in an Esri Scene Layer Package (.slpk) at its real place (one undo step): its 3D mesh becomes a
        model on the current layer. A design with no place on Earth yet takes the package's middle as its place. A
        design with a place gets it where it really is, however far that is (GeoImport.distance_m says how far).
        *content*: what read_geo already read (the window reads on a helper thread, then places here). Google Earth
        files and geodatabases come in through import_kmz and import_gdb."""
        path = Path(path)
        h0 = _num(height, "height")
        if h0 <= 0:
            raise ValueError("The height must be more than 0.")
        got = content if content is not None else self.read_geo(path)
        if not (got["outlines"] or got["surfaces"] or got["placed"]):
            raise ValueError(f"{path.name} has no models to bring in.")
        crs = got["crs"]
        system = None
        if crs is not None:
            from .geo import _pyproj

            try:
                system = _pyproj().CRS.from_user_input(crs)
            except Exception as e:
                raise ValueError(f"{path.name} uses a coordinate system that isn't known here ({crs}).") from e
        before = self.scene_bounds()
        real = [np.asarray(rings[0], float)[:, :2] for _n, rings, *_x in got["outlines"]]
        real += [np.asarray(p.vertices, float)[:, :2] for _n, parts, _s in got["surfaces"] for p in parts]
        lo, hi = np.vstack(real).min(axis=0), np.vstack(real).max(axis=0)
        cx, cy = float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2
        self.checkpoint()
        place = (replace(self.location), np.array(self.offset, float), self.earth_dz)  # not part of undo
        try:
            return self._place_geo(got, system, crs, (cx, cy), before, h0)
        except Exception:
            self._restore(self._undo.pop())  # nothing half done
            self.location, self.offset, self.earth_dz = place
            raise

    def _place_geo(self, got: dict, system, crs, centre, before, h0: float) -> GeoImport:
        """import_geo's second half: the design's place, then the buildings and models in it."""
        cx, cy = centre
        if crs is None:
            placed = "as drawn (the file has no coordinate system)"
            if not self.location.is_set and not np.any(self.offset):
                self.offset = np.array([round(cx), round(cy), 0.0]) if max(abs(cx), abs(cy)) > 1000 else np.zeros(3)
        elif not self.location.is_set:
            from .geo import _pyproj

            pyproj = _pyproj()
            if system.is_geographic:
                lon, lat = (cx, cy) if system.to_epsg() == 4326 else pyproj.Transformer.from_crs(
                    system, pyproj.CRS.from_epsg(4326), always_xy=True).transform(cx, cy)
                self.set_location(lat=lat, lon=lon, elevation=min(got["heights"], default=0.0))
            else:
                self.set_location(epsg=system.to_epsg() or int(str(crs).split(":")[-1]))
                if not np.any(self.offset):  # keep an offset a scan or drawing in real coordinates already set
                    zs = [b for _n, _r, b, *_x in got["outlines"] if b is not None]
                    zs += [float(np.asarray(p.vertices)[:, 2].min()) for _n, parts, _s in got["surfaces"] for p in parts]
                    self.offset = np.array([round(cx), round(cy), min(zs, default=0.0)]) \
                        if max(abs(cx), abs(cy)) > 1000 else np.array([0.0, 0.0, min(zs, default=0.0)])
            placed = f"set the design's place from the file ({self.location.describe()})"
        else:
            placed = f"at its real place ({self.location.describe()})"
        frame = None
        if crs is None:
            shift = np.asarray(self.offset, float)

            def to_local(p):
                return np.asarray(p, float) - shift
        else:
            frame = self.geo_frame()

            def to_local(p):
                return frame.to_local(p, crs)

        buildings = self._geo_buildings(got["outlines"], to_local, h0)
        models = []
        for name, parts, source in got["surfaces"]:
            local = [replace(p, vertices=to_local(p.vertices)) for p in parts]
            models.append(self._add_geo_model(name, local, source))
        distance = None
        if before is not None:
            now = [np.asarray(b.polygon.bounds, float).reshape(2, 2) for b in buildings]
            now += [np.vstack([m.bounds()[0][:2], m.bounds()[1][:2]]) for m in models]
            if now:
                allp = np.vstack(now)
                was = (np.asarray(before[0], float)[:2] + np.asarray(before[1], float)[:2]) / 2
                distance = float(np.linalg.norm((allp.min(axis=0) + allp.max(axis=0)) / 2 - was))
        return GeoImport(buildings, models, placed, distance, list(got["notes"]))

    def _read_geo(self, path: Path) -> dict:
        """The package's contents in its own real-world coordinates (system *crs*): outlines [(name, rings (N, 3),
        base, roof, height, top above the ground)] (none in a package), surfaces [(name, MeshParts, source)], placed
        [] (kept for the shape import_geo reads), heights (real heights above sea level that set a new design's
        ground), notes."""
        kind = path.suffix.lower()[1:]
        if kind == "3dml":  # Skyline's TerraExplorer layer: read through Skyline's converter (skyline3dml.py)
            from .skyline3dml import read_3dml as read_slpk
        elif kind == "slpk":
            from .slpk_import import read_slpk
        else:
            raise ValueError(f"{path.name} is not a scene layer package (.slpk) or a Skyline 3DML (.3dml).")

        data = read_slpk(path)
        source = str(path.resolve())
        got = {"crs": f"EPSG:{data.wkid}", "outlines": [], "surfaces": [(path.stem, data.parts, source)], "placed": [],
               "heights": [min(float(np.asarray(p.vertices)[:, 2].min()) for p in data.parts)],
               "notes": list(data.notes), "kind": kind, "had_models": True}
        return got

    def _geo_buildings(self, outlines, to_local, h0: float) -> list:
        """Buildings from real-world outlines (see _read_geo), on the current layer."""
        next_id = max((b.id for b in self.buildings), default=0) + 1
        new = []
        for name, rings, base_real, roof_real, height, top in outlines:
            local = [to_local(np.asarray(r, float)) for r in rings]
            try:
                shape = shapely.make_valid(shapely.Polygon(local[0][:, :2], [r[:, :2] for r in local[1:]]))
            except Exception:
                continue
            corner = [float(v) for v in np.asarray(rings[0], float)[0, :2]]  # real heights turn to local ones here
            for poly in shapely.get_parts(shape):
                if poly.geom_type != "Polygon" or poly.area < 0.01:
                    continue
                c = poly.representative_point()
                base = (float(to_local([[*corner, base_real]])[0, 2]) if base_real is not None
                        else self.ground_z((c.x, c.y)))
                if roof_real is not None:
                    roof = float(to_local([[*corner, roof_real]])[0, 2])
                else:
                    roof = base + float(top or height or h0)
                if roof <= base + 0.01:
                    roof = base + float(height or h0)
                new.append(Building(polygon=orient(poly, 1.0), base_z=base, roof_z=roof, id=next_id,
                                    name=str(name or ""), layer=self.current_layer))
                next_id += 1
        if new:
            self.buildings.extend(new)
            self._rebuild()
        return new

    def _add_geo_model(self, name: str, parts: list, source: str, matrix=None) -> ModelObject:
        """A model from parts in the design's coordinates: moved so the middle of its base is its own origin."""
        allv = np.vstack([np.asarray(p.vertices, float) for p in parts])
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        local = [replace(p, vertices=np.asarray(p.vertices, float) - base, faces=np.asarray(p.faces, np.int64),
                         name=p.name or f"part{i}") for i, p in enumerate(parts)]
        place = _translation(*base) if matrix is None else np.asarray(matrix, float) @ _translation(*base)
        m = ModelObject(id=self._next_model_id(), name=self._unique_model_name(name), parts=local, matrix=place,
                        layer=self.current_layer, source=source)
        self.models.append(m)
        return m

    def remove_models(self, ids):
        """Delete models and the stickers on them (one undo step); models on locked layers stay.
        Like remove_buildings, no ids (or unknown ones) is not an error: nothing happens."""
        asked = {int(i) for i in ids} & {m.id for m in self.models}
        ids = asked - self.locked_items()[1]
        if not ids:
            return
        self.checkpoint()
        self.models = [m for m in self.models if m.id not in ids]
        panel_data.removed(self, (), ids)
        self.stickers = [st for st in self.stickers if st.model_id not in ids]
        owned = set(self._owned_dimensions((), ids))  # its dimensions go too, and its link to a building
        self.dimensions = [d for i, d in enumerate(self.dimensions) if i not in owned]
        self.attached = {m: b for m, b in self.attached.items() if m not in ids}
        self._tidy_groups()
        if any(self.definition(g.definition) is not None and self.definition(g.definition).cut_opening
               for g in self.groups) and self.building_mesh is not None:
            self._rebuild()

    def explode_building(self, bid: int) -> Building:
        """Take a building apart into loose faces and edges, as SketchUp's Explode (loose_faces.py). One undo step."""
        return self.explode_buildings([bid])[0]

    def explode_buildings(self, bids) -> list:
        from . import loose_faces

        return loose_faces.explode(self, bids)

    def make_building_whole(self, bid: int) -> Building:
        """An exploded building is one thing again (loose_faces.py). One undo step."""
        from . import loose_faces

        return loose_faces.whole_again(self, [bid])[0]

    def explode_model(self, mid) -> list:
        """Take an imported model apart (one undo step): each part becomes a model of its own, in the same place,
        on the same layer and in the group the model was in; stickers go to the part they sit on. Returns the new
        model ids, in the order of the parts."""
        m = self.model(int(mid))
        if m is None:
            raise ValueError("That model is not in the design any more.")
        if m.id in self.locked_items()[1]:
            raise ValueError(f"'{m.name}' is locked (its layer or group): unlock it first.")
        parts = [p for p in m.parts if len(p.faces)]
        if len(parts) < 2:
            raise ValueError(f"'{m.name}' is one piece already: there is nothing to explode.")
        if len(parts) > MAX_EXPLODE_PARTS:
            raise ValueError(f"'{m.name}' has {len(parts):,} parts: exploding more than {MAX_EXPLODE_PARTS:,} at "
                             "once would make the app slow.")
        self.checkpoint()
        owner = self.group(self.owner_of("model", m.id))
        next_id = self._next_model_id()  # new ids: a part never takes the exploded model's id
        self.models = [x for x in self.models if x is not m]
        new = []
        for i, p in enumerate(parts):
            v = np.asarray(p.vertices, float)
            lo, hi = v.min(axis=0), v.max(axis=0)
            base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            label = p.name.strip() if p.name and p.name.strip() else f"part {i + 1}"
            x = ModelObject(id=next_id + i, name=self._unique_model_name(f"{m.name} - {label}"),
                            parts=[replace(p, vertices=v - base)], matrix=m.matrix @ _translation(*base),
                            layer=m.layer, source=m.source, color=m.color)
            self.models.append(x)
            new.append(x)
        if owner is not None:
            owner.models = [i for i in owner.models if i != m.id] + [x.id for x in new]
        moved = {i for i, st in enumerate(self.stickers) if st.model_id == m.id}
        for i in moved:
            self.stickers[i].model_id = _nearest_box(self.stickers[i].center, new)
        self._tidy_groups()
        self._refresh_stickers(only=moved)
        return [x.id for x in new]

    def remove_items(self, bids, mids, holes: bool = False, doors: bool = True):
        """Erase buildings and models together, with their stickers (one undo step). Things on locked layers stay. With
        *holes*, the walls close where doors and windows were set in them (door_holes.py). The doors and windows on the
        buildings go too, and those on a locked one among them stay; not with *doors* False, when something else takes
        the place of the buildings."""
        locked_b, locked_m = self.locked_items()
        bids = {int(i) for i in bids} & {b.id for b in self.buildings}
        mids = ({int(i) for i in mids} & {m.id for m in self.models}) - locked_m
        still, bids = bids & locked_b, bids - locked_b
        mids = self._with_attached(bids, mids, doors)  # what was made on a building goes with it
        mids -= opening_fit.on_buildings(self, still) if doors else set()
        if not bids and not mids:
            return
        left = door_holes.start(self, self.groups_within(bids, mids), bids) if holes else None
        self.checkpoint()
        self.attached = {m: b for m, b in self.attached.items() if m not in mids and b not in bids}
        self.buildings = [b for b in self.buildings if b.id not in bids]
        self.models = [m for m in self.models if m.id not in mids]
        gone = {"building": bids, "model": mids}  # a new thing can get the number of a deleted one
        self.ifc_types = {k: v for k, v in self.ifc_types.items() if k[1] not in gone.get(k[0], ())}
        self.soft_models = {k: v for k, v in self.soft_models.items() if k not in mids}
        panel_data.removed(self, bids, mids)
        if self.pbr_overrides:
            dead = {f"building:{i}" for i in bids} | {f"model:{i}" for i in mids}
            self.pbr_overrides = {k: v for k, v in self.pbr_overrides.items() if ":".join(k.split(":")[:2]) not in dead}
        self.stickers = [st for st in self.stickers if st.building_id not in bids and st.model_id not in mids]
        for bid in bids:
            self.building_textures.pop(bid, None)
            self.building_face_textures.pop(bid, None)
            self.geotiff_follow_surfaces.pop(bid, None)
            for ck in [k for k in self._geotiff_tex_cache if k[0] == bid]:
                self._geotiff_tex_cache.pop(ck, None)
        owned = set(self._owned_dimensions(bids, mids))
        self.dimensions = [d for i, d in enumerate(self.dimensions) if i not in owned]
        self._tidy_groups()
        door_holes.follow(self, left, rebuild=False)
        if self.building_mesh is not None:
            self._rebuild()
        else:
            self._refresh_stickers()

    def offset_buildings(self, ids, distance: float):
        """Move every wall of the buildings out (distance > 0) or in, keeping sharp corners (one undo step).
        Stickers on the walls move with them; buildings on locked layers stay."""
        from .cad import offset_footprint

        locked = self.locked_items()[0]
        ids = [int(i) for i in ids if self.building(int(i)) is not None and int(i) not in locked]
        if not ids:
            raise ValueError("Select a building first.")
        shaped = [i for i in ids if self.building(i).solid is not None]
        if shaped:
            raise ValueError(f"Building #{shaped[0]} is made of faces (a shaped roof or face edits): use the Offset "
                             "tool (F) on its faces instead.")
        new = {i: offset_footprint(self.building(i).polygon, float(distance)) for i in ids}  # may raise: nothing changed
        self.checkpoint()
        for k, b in enumerate(self.buildings):
            if b.id in new:
                self.buildings[k] = replace(b, polygon=shapely.geometry.polygon.orient(new[b.id], 1.0))
        for st in self.stickers:
            n = np.asarray(st.normal, float)
            flat = float(np.hypot(n[0], n[1]))
            if st.building_id in new and abs(n[2]) < 0.5 and flat > 1e-9:  # a wall sticker, not a roof one
                c = np.array(st.center, float)
                c[:2] += n[:2] / flat * float(distance)
                st.center = c
        self._rebuild()

    def _need_model(self, mid) -> ModelObject:
        m = self.model(int(mid))
        if m is None:
            raise ValueError(f"There is no model #{mid}.")
        return m

    def rename_model(self, mid: int, name: str):
        m = self._need_model(mid)
        name = str(name).strip()
        if not name:
            raise ValueError("Give the model a name.")
        self.checkpoint()
        m.name = name

    def set_model_color(self, mid: int, rgb):
        """Paint the whole model one colour (rgb 0..255), or None for the file's own colours and textures."""
        m = self._need_model(mid)
        color = None if rgb is None else _rgb(rgb)
        self.checkpoint()
        m.color = color

    # ------------------------------------------------------------------ layers
    def layer(self, name) -> Layer | None:
        return next((lay for lay in self.layers if lay.name == name), None)

    def _need_layer(self, name) -> Layer:
        lay = self.layer(name)
        if lay is None:
            raise ValueError(f"There is no layer called {name!r}.")
        return lay

    def _layer_name_free(self, name: str, ignore: str | None = None) -> str:
        name = str(name).strip()
        if not name:
            raise ValueError("Give the layer a name.")
        if any(lay.name.lower() == name.lower() and lay.name != ignore for lay in self.layers):
            raise ValueError(f"There is already a layer called {name!r}.")
        return name

    def _next_layer_color(self) -> tuple:
        used = {tuple(lay.color) for lay in self.layers}
        free = [c for c in LAYER_PALETTE if c not in used]
        return free[0] if free else LAYER_PALETTE[len(self.layers) % len(LAYER_PALETTE)]

    def add_layer(self, name, color=None) -> Layer:
        name = self._layer_name_free(name)
        lay = Layer(name, self._next_layer_color() if color is None else _rgb(color))
        self.checkpoint()
        self.layers.append(lay)
        return lay

    def rename_layer(self, old, new):
        """Rename a layer; its buildings and models follow. Layer "0" keeps its name."""
        lay = self._need_layer(old)
        if lay.name == DEFAULT_LAYER:
            raise ValueError('Layer "0" can\'t be renamed.')
        new = self._layer_name_free(new, ignore=lay.name)
        if new == lay.name:
            return
        self.checkpoint()
        self._relayer(lay.name, new)
        self._need_layer(old).name = new

    def remove_layer(self, name):
        """Delete a layer; its buildings and models go to layer "0". Layer "0" can't be deleted."""
        lay = self._need_layer(name)
        if lay.name == DEFAULT_LAYER:
            raise ValueError('Layer "0" can\'t be deleted.')
        self.checkpoint()
        self._relayer(lay.name, DEFAULT_LAYER)
        self.layers = [x for x in self.layers if x.name != lay.name]

    def _relayer(self, old: str, new: str):
        self.buildings = [replace(b, layer=new) if b.layer == old else b for b in self.buildings]
        for m in self.models:
            if m.layer == old:
                m.layer = new
        group_tags.relayer(self, old, new)
        if self.current_layer == old:
            self.current_layer = new

    def _set_layer_attr(self, name, attr: str, value):
        lay = self._need_layer(name)
        if getattr(lay, attr) == value:
            return
        self.checkpoint()
        setattr(self._need_layer(name), attr, value)

    def set_layer_visible(self, name, visible: bool):
        self._set_layer_attr(name, "visible", bool(visible))

    def set_layer_locked(self, name, locked: bool):
        self._set_layer_attr(name, "locked", bool(locked))

    def set_layer_color(self, name, rgb):
        self._set_layer_attr(name, "color", _rgb(rgb))

    def _find_tag_folder(self, name: str) -> str | None:
        clean = str(name or "").strip()
        if not clean:
            return None
        for f in self.tag_folders:
            if f == clean:
                return f
        low = clean.lower()
        return next((f for f in self.tag_folders if f.lower() == low), None)

    def add_tag_folder(self, name: str) -> str:
        """Add a tag folder (one undo step). Returns its canonical name."""
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("Give the tag folder a name.")
        existing = self._find_tag_folder(clean)
        if existing is not None:
            return existing
        self.checkpoint()
        self.tag_folders.append(clean)
        return clean

    def rename_tag_folder(self, old: str, new: str) -> bool:
        """Rename a tag folder and update every tag inside it (one undo step)."""
        cur = self._find_tag_folder(old)
        clean = str(new or "").strip()
        if cur is None or not clean:
            return False
        if clean == cur:
            return False
        conflict = self._find_tag_folder(clean)
        if conflict is not None and conflict != cur:
            return False
        self.checkpoint()
        idx = self.tag_folders.index(cur)
        self.tag_folders[idx] = clean
        for lay in self.layers:
            if lay.folder == cur:
                lay.folder = clean
        return True

    def delete_tag_folder(self, name: str) -> bool:
        """Delete a tag folder and ungroup its tags cleanly back to top-level (one undo step)."""
        cur = self._find_tag_folder(name)
        if cur is None:
            return False
        self.checkpoint()
        self.tag_folders = [f for f in self.tag_folders if f != cur]
        for lay in self.layers:
            if lay.folder == cur:
                lay.folder = ""
        return True

    def set_layer_folder(self, layer_name: str, folder: str) -> bool:
        """Assign *layer_name* to *folder* (empty string moves it back to top-level; one undo step)."""
        lay = self.layer(layer_name)
        if lay is None:
            return False
        clean = str(folder or "").strip()
        if clean:
            canon = self._find_tag_folder(clean) or clean
        else:
            canon = ""
        need_add = bool(canon) and self._find_tag_folder(canon) is None
        if lay.folder == canon and not need_add:
            return True
        self.checkpoint()
        if need_add:
            self.tag_folders.append(canon)
        self._need_layer(layer_name).folder = canon
        return True

    def set_layer_dash(self, layer_name: str, dash: str) -> bool:
        """Set a tag's dash line style (one of LAYER_DASHES; one undo step)."""
        lay = self.layer(layer_name)
        if lay is None:
            return False
        raw = str(dash or "Default").strip() or "Default"
        canon = next((p for p in LAYER_DASHES if p.lower() == raw.lower()), None)
        if canon is None:
            return False
        if lay.dash == canon:
            return True
        self.checkpoint()
        self._need_layer(layer_name).dash = canon
        return True

    def set_tag_folder_visible(self, folder: str, visible: bool) -> bool:
        """Show or hide every tag inside *folder* together in one undo step."""
        cur = self._find_tag_folder(folder)
        if cur is None:
            return False
        target = bool(visible)
        members = [lay for lay in self.layers if lay.folder == cur]
        if any(lay.visible != target for lay in members):
            self.checkpoint()
            for lay in self.layers:
                if lay.folder == cur:
                    lay.visible = target
        return True

    def set_current_layer(self, name):
        """Where new buildings and models go (not an undo step of its own)."""
        self.current_layer = self._need_layer(name).name

    def move_to_layer(self, bids, mids, name):
        lay = self._need_layer(name)
        bids, mids = self._selection(bids, mids)
        self.checkpoint()
        self.buildings = [replace(b, layer=lay.name) if b.id in bids else b for b in self.buildings]
        for m in self.models:
            if m.id in mids:
                m.layer = lay.name

    def _layer_flag_items(self, flag) -> tuple:
        names = {lay.name for lay in self.layers if flag(lay)}
        gb, gm = group_tags.flagged(self, names) if names else (set(), set())  # what is in groups on those tags
        return (gb | {b.id for b in self.buildings if b.layer in names},
                gm | {m.id for m in self.models if m.layer in names})

    def hidden_items(self) -> tuple:
        """(building ids, model ids) on hidden layers or hidden storeys."""
        hb, hm = self._layer_flag_items(lambda lay: not lay.visible)
        if self.storeys:
            for st in self.storeys:
                if not st.visible:
                    hb = hb | {b.id for b in self.storey_buildings(st.id)}
        return hb, hm

    def locked_items(self) -> tuple:
        """(building ids, model ids) on locked layers, locked storeys, or inside locked groups."""
        lb, lm = self._layer_flag_items(lambda lay: lay.locked)
        if self.storeys:
            for st in self.storeys:
                if st.locked:
                    lb = lb | {b.id for b in self.storey_buildings(st.id)}
        if any(g.locked for g in self.groups):
            gb, gm = self.locked_group_items()
            lb, lm = lb | gb, lm | gm
        own = {m.id for m in self.models if m.locked}  # a model locked on its own (an orthophoto, say)
        if own:
            lm = lm | own
        return lb, lm

    def set_model_locked(self, mids, locked: bool = True, checkpoint: bool = True) -> int:
        """Lock (or unlock) models *mids* on their own: one undo step. Returns how many changed."""
        want = {int(i) for i in (mids or ())}
        todo = [m for m in self.models if m.id in want and m.locked != bool(locked)]
        if not todo:
            return 0
        if checkpoint:
            self.checkpoint()
        for m in todo:
            m.locked = bool(locked)
        return len(todo)

    # ------------------------------------------------------------------ move / rotate / scale / mirror / copy
    def _selection(self, bids, mids) -> tuple:
        bids = {int(i) for i in (bids or ())} & {b.id for b in self.buildings}
        mids = {int(i) for i in (mids or ())} & {m.id for m in self.models}
        if not bids and not mids:
            raise ValueError("Select a building or a model first.")
        return bids, mids

    def _unlocked(self, bids, mids) -> tuple:
        lb, lm = self.locked_items()
        return bids - lb, mids - lm

    def item_pose(self, bids, mids, holes: bool = True, doors: bool = True) -> dict:
        """Copy of buildings, model placements and their stickers; pass it as *base* to the drag tools
        (move_items, rotate_items, scale_items) so the steps of a drag don't add up. With *holes*, the doors and
        windows in it take the holes they are set in along (door_holes.py). *doors*: as in _with_attached."""
        bids, picked = {int(i) for i in (bids or ())}, {int(i) for i in (mids or ())}
        still = bids & self.locked_items()[0]  # these don't move, and neither do the doors on them
        mids = self._with_attached(bids - still, picked, doors)  # what was made on a building goes too, and its doors
        mids -= opening_fit.on_buildings(self, still)
        along = {i for i in mids - picked if i not in self.attached}
        mine = [i for i, st in enumerate(self.stickers)
                if (st.building_id is not None and st.building_id in bids)
                or (st.model_id is not None and st.model_id in mids)]
        gids = self.groups_within(bids, mids, picked)
        return {"buildings": {b.id: replace(b) for b in self.buildings if b.id in bids},
                "models": {m.id: np.array(m.matrix, float) for m in self.models if m.id in mids},
                "along": along,  # those of them that only go with a building: sizes and middles are without them
                "stickers": {i: (np.array(self.stickers[i].center, float), np.array(self.stickers[i].normal, float))
                             for i in mine},
                "sticker_sizes": {i: (self.stickers[i].width, self.stickers[i].height) for i in mine},
                "dimensions": {i: dims.copy_dimension(self.dimensions[i])
                               for i in self._owned_dimensions(bids, mids)},
                "labels": _labels_of(self, bids, mids),
                "groups": {gid: np.array(self.group(gid).matrix, float) for gid in gids},
                "holes": door_holes.start(self, gids, bids - still) if holes else None}

    def _pose_bounds(self, base, turn: float = 0.0) -> tuple | None:
        """(min xyz, max xyz) of the items in a pose that may move (not locked), on axes turned *turn* degrees."""
        if turn:
            from .stretch import turned

            back = turned(-turn)
        lb, lm = self.locked_items()
        lo, hi = [], []
        for bid, b in base.get("buildings", {}).items():
            if bid in lb:
                continue
            x0, y0, x1, y1 = (affinity.rotate(b.polygon, -turn, origin=(0, 0)) if turn else b.polygon).bounds
            lo.append([x0, y0, b.base_z])
            hi.append([x1, y1, max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z)])
        for mid, matrix in base.get("models", {}).items():
            m = self.model(mid)
            if m is None or mid in lm or mid in base.get("along", ()):
                continue
            a, b = m._bounds_for(back @ matrix if turn else matrix)
            lo.append(a)
            hi.append(b)
        for bid, b in base.get("roofs", {}).items():  # a roof alone (roof_pose)
            if bid not in lb and b.roof is not None:
                V = b.roof.solid.vertices @ back[:3, :3].T if turn else b.roof.solid.vertices
                lo.append(V.min(axis=0))
                hi.append(V.max(axis=0))
        if not lo:
            return None
        return np.min(lo, axis=0), np.max(hi, axis=0)

    def _apply_transform(self, base, a: np.ndarray):
        """Put the (unlocked) items of *base* where transform *a* takes them, with their stickers."""
        lb, lm = self.locked_items()
        scale = _scale_of(a)
        moved_buildings = False
        moved_models = False
        for i, b in enumerate(self.buildings):
            if b.id in base.get("buildings", {}) and b.id not in lb:
                self.buildings[i] = _transform_building(base["buildings"][b.id], a)
                moved_buildings = True
        for m in self.models:
            if m.id in base.get("models", {}) and m.id not in lm:
                m.matrix = a @ base["models"][m.id]
                moved_models = True
        if base.get("roofs"):  # a roof alone (roof_pose): its walls stay
            from . import roof_alone

            for i, b in enumerate(self.buildings):
                b0 = base["roofs"].get(b.id)
                if b0 is not None and b0.roof is not None and b.id not in lb:
                    self.buildings[i] = nb = self._with_roof(b, roof_alone.transformed(b0.roof, a))
                    paint = base.get("face_textures", {}).get(b.id)
                    if paint:
                        self.building_face_textures[b.id] = dict(paint)
                        self._roof_photo_stays(b0, nb, paint)
                    moved_buildings = True
        cutting = False
        for gid, matrix in base.get("groups", {}).items():
            g = self.group(gid)
            if g is not None and not self._stays(g, lb, lm):
                g.matrix = a @ matrix
                d = self.definition(g.definition)
                cutting = cutting or (d is not None and d.cut_opening)
        moved_buildings = moved_buildings or (cutting and self.building_mesh is not None)
        sizes = base.get("sticker_sizes", {})
        moved = set()
        for i, (c, n) in base.get("stickers", {}).items():
            if i >= len(self.stickers):
                continue
            st = self.stickers[i]
            if (st.building_id is not None and st.building_id in lb) or (st.model_id is not None and st.model_id in lm):
                continue
            st.center, st.normal = _transform_sticker_frame(a, c, n)
            if i in sizes:
                kw, kh = _sticker_scales(a, n, scale)  # a stretch (stretch.py): along the sticker's own axes
                st.width, st.height = sizes[i][0] * kw, sizes[i][1] * kh
            moved.add(i)
        for i, d0 in base.get("dimensions", {}).items():  # dimensions measuring these things go with them
            o = d0.get("owner")
            if i < len(self.dimensions) and o and o[1] not in (lb if o[0] == "b" else lm):
                self.dimensions[i] = dims.transformed(d0, a)
        if base.get("labels"):  # text labels put on these things go with them (turning.py)
            from . import turning

            turning.move_labels(self, base, a, lb, lm)
        defer = getattr(self, "_defer_rebuild", None)
        holes = base.get("holes")
        walls = (defer is None or not defer.walls_wait) and door_holes.follow(self, holes, rebuild=False)
        if defer is not None:
            defer.note_deferred(moved_buildings, moved, walls)
        elif moved_buildings:
            self._rebuild()
        elif walls:
            self._rebuild(walls=holes.before, pictures=moved)
        else:
            if moved_models and self.geotiff_follow_surfaces:
                self._refresh_geotiff_textures()
            self._refresh_stickers(only=moved)

    def _stays(self, g, lb, lm) -> bool:
        """Is group *g* locked, or all that is in it (*lb*, *lm*: :meth:`locked_items`)?"""
        if g.locked or not (lb or lm):
            return bool(g.locked)
        bids, mids = self.group_items(g.id)
        return bool(bids or mids) and bids <= lb and mids <= lm

    def _transform_items(self, bids, mids, make, checkpoint: bool, base) -> None:
        """Shared by move/rotate/scale: *make(base)* gives the 4x4 transform once the pose is known."""
        bids, mids = self._selection(bids, mids)
        if not any(self._unlocked(bids, mids)):
            return  # everything picked is on a locked layer
        base = base or self.item_pose(bids, mids)
        a = make(base)
        if checkpoint:
            self.checkpoint()
        self._apply_transform(base, a)

    def _xy_centre(self, base) -> tuple:
        bounds = self._pose_bounds(base)
        if bounds is None:
            return 0.0, 0.0
        lo, hi = bounds
        return float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2

    def move_items(self, bids, mids, dx: float, dy: float, dz: float = 0.0, checkpoint: bool = True, base=None):
        """Move buildings and models (with their stickers); dz lifts buildings' base and roof too."""
        d = (_num(dx, "distance"), _num(dy, "distance"), _num(dz, "distance"))
        self._transform_items(bids, mids, lambda b: _translation(*self._on_glue(b, d)), checkpoint, base)

    def move_new(self, bids, mids, dx: float, dy: float, dz: float = 0.0) -> None:
        """Move things that were just made to where they go, in the undo step that made them: these alone. (Until
        then a copy of a house may stand in another one, and what is on that would seem to be on it.)"""
        self.move_items(bids, mids, dx, dy, dz, checkpoint=False, base=self.item_pose(bids, mids, doors=False))

    def move_each(self, moves) -> None:
        """Move things each its own way, [(bids, mids, dx, dy, dz)], inside the undo step the caller made. What goes
        with each is looked up before any of them moves: a building may come to stand where another one still is."""
        poses = [self.item_pose(bids, mids) for bids, mids, *_d in moves]
        way = {}  # {("b" or "m", number): how far it goes}
        for (bids, mids, *d), base in zip(moves, poses):
            self.move_items(bids, mids, *d, checkpoint=False, base=base)
            way.update({("b", i): d for i in base["buildings"]} | {("m", i): d for i in base["models"]})
        done, (lb, lm) = {i for base in poses for i in base["groups"]}, self.locked_items()
        for g in self.groups:  # a component of several houses that all went the same way: its own place goes with them
            bids, mids = (set(), set()) if g.id in done or self._stays(g, lb, lm) else self.group_items(g.id)
            d = [way.get(key) for key in [("b", i) for i in bids - lb] + [("m", i) for i in mids - lm]]
            if d and None not in d and np.ptp(d, axis=0).max() < 1e-6:
                g.matrix = _translation(*d[0]) @ g.matrix

    @staticmethod
    def _on_glue(base, d) -> tuple:
        """The window drags what is glued to a wall along that wall only (ui/shape_tools.py puts "glue", the wall's
        normal, in the pose)."""
        n = base.get("glue")
        return d if n is None else tuple(float(c) for c in np.asarray(d, float) - n * float(np.dot(d, n)))

    def rotate_items(self, bids, mids, angle_deg: float, origin=None, checkpoint: bool = True, base=None):
        """Turn about the vertical axis through *origin* (x, y); default: the middle of the items' box."""
        angle = _num(angle_deg, "angle")
        o = None if origin is None else _xy(origin, "centre of rotation")
        self._transform_items(bids, mids, lambda b: _rotation_z(angle, self._xy_centre(b) if o is None else o),
                              checkpoint, base)

    def scale_items(self, bids, mids, factor: float, origin=None, checkpoint: bool = True, base=None):
        """Scale uniformly about (x, y) of *origin* (default: middle of the items' box) at the items' lowest z."""
        f = _num(factor, "scale factor")
        if abs(f) < 1e-6:
            raise ValueError("The scale factor must be a non-zero number.")
        o = None if origin is None else _xy(origin, "base point")

        def make(base):
            x, y = self._xy_centre(base) if o is None else o
            bounds = self._pose_bounds(base)
            z = float(bounds[0][2]) if bounds is not None else 0.0
            return _scaling(f, (x, y, z))

        self._transform_items(bids, mids, make, checkpoint, base)

    def mirror_items(self, bids, mids, p1, p2, keep_original: bool = True) -> tuple:
        """Mirror in the vertical plane through the plan line p1-p2. keep_original=True makes mirrored copies
        (returns their ids); False mirrors the items themselves (returns their ids)."""
        p1, p2 = _xy(p1, "first mirror point"), _xy(p2, "second mirror point")
        if np.linalg.norm(p2 - p1) < 1e-9:
            raise ValueError("Pick two different points for the mirror line.")
        a = _reflection(p1, p2)
        if keep_original:
            return self._copy_with(bids, mids, [a])
        bids, mids = self._selection(bids, mids)
        base = self.item_pose(bids, mids)
        bids, mids = self._unlocked(bids, mids)
        if not bids and not mids:
            return [], []
        self.checkpoint()
        self._apply_transform(base, a)
        return [b.id for b in self.buildings if b.id in bids], [m.id for m in self.models if m.id in mids]

    def _copy_with(self, bids, mids, transforms, holes: bool = True) -> tuple:
        """One copy of the items (with stickers and building materials) per transform, in one undo step. With *holes*,
        copies of doors and windows in a wall get holes of their own (door_holes.py)."""
        bids, picked = self._selection(bids, mids)
        mids = self._with_attached(bids, picked)  # copies of a building get copies of what was made on it
        if not transforms:
            return [], []
        src_b = [b for b in self.buildings if b.id in bids]
        src_m = [m for m in self.models if m.id in mids]
        src_st = [st for st in self.stickers
                  if (st.building_id is not None and st.building_id in bids)
                  or (st.model_id is not None and st.model_id in mids)]
        full, owners = self.groups_within(bids, mids, picked), self._owner_maps()
        had = {g.id for g in self.groups}
        self.checkpoint()
        next_b = max((b.id for b in self.buildings), default=0) + 1
        next_m = self._next_model_id()
        new_b, new_m, first_new_sticker = [], [], len(self.stickers)
        for a in transforms:
            bmap, mmap, scale = {}, {}, _scale_of(a)
            for b in src_b:
                nb = replace(_transform_building(b, a), id=next_b)
                next_b += 1
                self.buildings.append(nb)
                bmap[b.id] = nb.id
                new_b.append(nb.id)
                if ("building", b.id) in self.ifc_types:
                    self.ifc_types["building", nb.id] = self.ifc_types["building", b.id]
                if b.id in self.building_textures:
                    self.building_textures[nb.id] = dict(self.building_textures[b.id])
                if b.id in self.building_face_textures:
                    self.building_face_textures[nb.id] = dict(self.building_face_textures[b.id])
                if b.id in self.geotiff_follow_surfaces:
                    self.geotiff_follow_surfaces[nb.id] = set(self.geotiff_follow_surfaces[b.id])
            for m in src_m:
                nm = ModelObject(id=next_m, name=self._unique_model_name(f"{m.name} copy"), parts=list(m.parts),
                                 matrix=a @ m.matrix, layer=m.layer, source=m.source, color=m.color)
                next_m += 1
                self.models.append(nm)
                mmap[m.id] = nm.id
                new_m.append(nm.id)
                if ("model", m.id) in self.ifc_types:
                    self.ifc_types["model", nm.id] = self.ifc_types["model", m.id]
                if m.id in self.soft_models:
                    self.soft_models[nm.id] = self.soft_models[m.id]
            panel_data.copied(self, bmap, mmap)
            for k, v in list(self.pbr_overrides.items()) if self.pbr_overrides else ():  # glass stays glass
                kind, num, *rest = k.split(":", 2)
                new = {"building": bmap, "model": mmap}.get(kind, {}).get(int(num)) if num.isdigit() else None
                if new is not None:
                    self.pbr_overrides[":".join([kind, str(new), *rest])] = dict(v)
            for st in src_st:
                c, n = _transform_sticker_frame(a, st.center, st.normal)
                self.stickers.append(replace(st, center=c, normal=n, width=st.width * scale,
                                             height=st.height * scale, building_id=bmap.get(st.building_id),
                                             model_id=mmap.get(st.model_id), decal=None))
            for m in src_m:
                if self.attached.get(m.id) in bmap:
                    self.attached[mmap[m.id]] = bmap[self.attached[m.id]]
            if full or self.groups:
                self._copy_groups(full, owners, bmap, mmap, a)
        if holes:
            door_holes.add(self, [g.id for g in self.groups if g.id not in had], own=new_b)
        if new_b or any(self.definition(self.group(g).definition) is not None
                        and self.definition(self.group(g).definition).cut_opening for g in full):
            self._rebuild()
        else:
            self._refresh_stickers(only=set(range(first_new_sticker, len(self.stickers))))
        return new_b, new_m

    def copy_items(self, bids, mids, dx: float, dy: float, dz: float = 0.0) -> tuple:
        """Copies moved by (dx, dy, dz): new ids, same layer, stickers and per-building materials copied too."""
        d = (_num(dx, "distance"), _num(dy, "distance"), _num(dz, "distance"))
        return self._copy_with(bids, mids, [_translation(*d)])

    def array_items(self, bids, mids, rows: int, cols: int, dx: float, dy: float) -> tuple:
        """rows x cols grid: copies at (c * dx, r * dy), the original being the (0, 0) one."""
        rows, cols = _count(rows, "rows"), _count(cols, "columns")
        if rows < 1 or cols < 1:
            raise ValueError("An array needs at least 1 row and 1 column.")
        dx, dy = _num(dx, "spacing"), _num(dy, "spacing")
        offsets = [(c * dx, r * dy) for r in range(rows) for c in range(cols) if (r, c) != (0, 0)]
        self._selection(bids, mids)
        made = self._copy_with(bids, mids, [_translation(x, y) for x, y in offsets])
        return copy_rows.record(self, made, len(offsets), bids, mids, "grid", rows=rows, cols=cols, dx=dx, dy=dy)

    def polar_array_items(self, bids, mids, count: int, center, total_angle: float = 360.0) -> tuple:
        """*count* items around *center* (the original is one): a full circle spreads them evenly, a smaller
        angle puts the last copy at that angle."""
        count = _count(count, "number of items")
        if count < 2:
            raise ValueError("A polar array needs at least 2 items.")
        total = _num(total_angle, "angle")
        if total == 0:
            raise ValueError("The angle to fill can't be 0.")
        c = _xy(center, "centre")
        step = total / count if math.isclose(abs(total), 360.0) else total / (count - 1)
        self._selection(bids, mids)
        made = self._copy_with(bids, mids, [_rotation_z(step * i, c) for i in range(1, count)])
        return copy_rows.record(self, made, count - 1, bids, mids, "polar", count=count, angle=total,
                                centre=[float(c[0]), float(c[1])])

    # ------------------------------------------------------------------ 3D model
    def _building_mesh_now(self) -> BuildingMesh:
        """The 3D blocks of the buildings, with the openings that components cut in them."""
        return self._mesh_of(self.buildings)

    def _mesh_of(self, buildings) -> BuildingMesh:
        mesh = extrude_buildings(buildings, self.__dict__.setdefault("_building_blocks", {}))
        openings = self.component_openings() if self.groups else []
        if openings:
            from .openings import cut_openings
            mesh = cut_openings(mesh, openings)
        return mesh

    def _rebuild(self, walls=None, pictures=()):
        """The buildings' mesh and all that hangs on it. When only the *walls* of some buildings changed (their ids),
        the pictures far from those stay as they are; *pictures*: the numbers of others that moved."""
        self._refit_roofs()
        self.building_mesh = self._building_mesh_now()
        self._refresh_stickers(only=None if walls is None else self._pictures_near(walls) | set(pictures))
        dims_follow.follow(self)  # dimensions go with the corners they measure
        self._refresh_geotiff_textures()
        return self.building_mesh

    def set_geotiff_follow(self, bid: int, surfaces, enabled: bool = True) -> None:
        """Enable or disable live GeoTIFF texture tracking for *bid*'s *surfaces*."""
        bid_i = int(bid)
        surfs = [str(s) for s in surfaces if str(s) in NAME_KINDS]
        if not surfs:
            return
        if enabled:
            self.geotiff_follow_surfaces.setdefault(bid_i, set()).update(surfs)
        else:
            self.clear_geotiff_follow(bid_i, surfs)

    def clear_geotiff_follow(self, bid: int | None = None, surfaces=None) -> None:
        """Stop live GeoTIFF texture tracking for *bid* (or all buildings) and *surfaces* (or all surfaces)."""
        if bid is None:
            if surfaces is None:
                self.geotiff_follow_surfaces.clear()
                self._geotiff_tex_cache.clear()
                return
            s_set = {str(s) for s in surfaces}
            for b_id in list(self.geotiff_follow_surfaces):
                slot = self.geotiff_follow_surfaces[b_id]
                slot.difference_update(s_set)
                if not slot:
                    self.geotiff_follow_surfaces.pop(b_id, None)
                for s in s_set:
                    self._geotiff_tex_cache.pop((b_id, s), None)
            return
        bid_i = int(bid)
        if surfaces is None:
            self.geotiff_follow_surfaces.pop(bid_i, None)
            for ck in [k for k in self._geotiff_tex_cache if k[0] == bid_i]:
                self._geotiff_tex_cache.pop(ck, None)
            return
        s_set = {str(s) for s in surfaces}
        slot = self.geotiff_follow_surfaces.get(bid_i)
        if slot is not None:
            slot.difference_update(s_set)
            if not slot:
                self.geotiff_follow_surfaces.pop(bid_i, None)
        for s in s_set:
            self._geotiff_tex_cache.pop((bid_i, s), None)

    def is_geotiff_following(self, bid: int, surface: str = "roof") -> bool:
        """True when building *bid*'s *surface* is tracked for live GeoTIFF texture following."""
        return str(surface) in self.geotiff_follow_surfaces.get(int(bid), ())

    def _refresh_geotiff_textures(self, bids=None, *, force: bool = False) -> int:
        if not self.geotiff_follow_surfaces or (not force and not self.auto_geotiff_follow):
            return 0
        from . import map_texture_copy as mtc

        return mtc.refresh_geotiff_textures(self, bids=bids, force=force)

    @staticmethod
    def _refit_roof_piece(r, F, eave: float) -> tuple:
        """(piece, note): refit roof piece *r* onto walls' top (*F*, *eave*), preserving its ridge orientation and
        recutting any roof CutZones. Falls back to shifting *r* vertically when hand-made or unable to rebuild."""
        from . import roofs, wallcut

        if r.fits(F, eave):
            return r, ""
        dz = eave - r.eave
        new = None
        if r.parametric:
            spec = roofs.oriented_spec(r.spec, r.outline, F)
            if spec.kind == "drawn":  # its ridge goes up and down with the eaves
                spec = replace(spec, ridge=tuple((x, y, z + dz) for x, y, z in spec.ridge))
            try:
                new = roofs.build(spec, F, eave)
                if r.solid.zones:
                    up = _translation(0.0, 0.0, dz)
                    s, _kept, _lost = wallcut.recut(new.solid, [c.transformed(up) for c in r.solid.zones],
                                                    floor=-math.inf)
                    new = replace(new, solid=s)
            except (FaceError, ValueError):
                new = None
        if new is not None:
            return new, ""
        moved = r.moved_z(dz)
        note = ""
        if r.parametric or not moved.fits(F, eave):  # a hand-made roof just moved with the eaves fits
            note = ("The roof no longer fits the walls, so it stays as it was. Pick a "
                    "roof type to fit it again.")
        new = replace(moved if not moved.parametric else moved.with_solid(moved.solid), outline=F, eave=eave)
        return new, note

    @staticmethod
    def _refit_one_roof(b: Building, force: bool = False) -> tuple[Building, str]:
        """Refit *b*'s roof piece onto *b*'s walls when locked or when *force* is True (e.g. a sitting-flush roof
        following a merged wall Push/Pull). Preserves ``spec.locked``, ridge orientation, roof cuts via
        ``wallcut.recut``, and updates ``top_z``. Returns ``(updated_building, note)``."""
        from . import roofs

        r = b.roof
        if r is None:
            return b, ""
        note = ""
        F, eave = (roofs.walls_top(b.solid, b.polygon, b.roof_z, near=(r.outline, r.eave)) if (r.spec.locked or force)
                   else (r.outline, r.eave))
        if not r.fits(F, eave):  # (an unforced free roof always fits: it stays where it is)
            r, note = Project._refit_roof_piece(r, F, eave)
        walls_top_z = float(b.solid.vertices[:, 2].max()) if b.solid is not None else float(b.roof_z)
        top = max(walls_top_z, r.top())
        if r is not b.roof or b.top_z is None or abs(b.top_z - top) > 1e-9:
            return replace(b, roof=r, top_z=top), note
        return b, note

    def _refit_roofs(self):
        """Each roof piece locked to its walls (RoofSpec.locked) fitted to them again when they changed (a wall
        pushed, the height changed): a roof made from settings is made again on them (its cuts made again); a roof
        edited by hand, or one its settings can't make there, stays as it was, moved up or down with the eaves, and
        last_roof_note says so. A free roof stays where it is (roof_alone.py). Never raises; also keeps each
        building's top_z (walls and roof together)."""
        self.last_roof_note = ""
        for i, b in enumerate(self.buildings):
            if b.roof is None:
                continue
            nb, note = self._refit_one_roof(b, force=False)
            if note:
                self.last_roof_note = note
            if nb is not b:
                self.buildings[i] = nb
                if nb.roof is not b.roof and b.id in self.building_face_textures:
                    old = self.building_face_textures[b.id]
                    self._migrate_face_textures(b, nb)
                    self._roof_photo_stays(b, nb, old)
                    self._sync_merged_face_textures(nb.id)

    def build_3d(self):
        self.checkpoint()
        return self._rebuild()

    def clear_3d(self):
        self.checkpoint()
        self.building_mesh = None
        self._refresh_stickers()

    def target_mesh(self):
        """(vertices, faces) that stickers go on: the buildings (or, before they are built, the loaded mesh file)
        plus every imported model, all in one mesh; None if there is nothing."""
        meshes = []
        if self.building_mesh is not None and len(self.building_mesh.faces):
            meshes.append((self.building_mesh.vertices, self.building_mesh.faces))
        elif self.mesh_data is not None:
            meshes.append(self.mesh_data.combined())
        meshes += [m.world_mesh() for m in self.models]
        meshes = [(v, f) for v, f in meshes if len(f)]
        if not meshes:
            return None
        if len(meshes) == 1:
            return meshes[0]
        V, F, base = [], [], 0
        for v, f in meshes:
            V.append(np.asarray(v, float))
            F.append(np.asarray(f, np.int64) + base)
            base += len(v)
        return np.vstack(V), np.vstack(F)

    # ------------------------------------------------------------------ stickers
    def _building_wall_mesh(self, bid: int):
        """(vertices, faces) of building *bid* in self.building_mesh, or None."""
        bm = self.building_mesh
        if bm is None or not len(bm.faces):
            return None
        mask = bm.building_ids == int(bid)
        if not np.any(mask):
            return None
        return bm.vertices, bm.faces[mask]

    def _decal_for(self, st: Sticker, tm=None) -> Decal:
        if st.wrap and st.building_id is not None and self.building_mesh is not None:
            b = self.building(st.building_id)
            if b is not None:
                wm = self._building_wall_mesh(b.id)
                d = wrap_decal(b.polygon, b.base_z, b.roof_z, st.center, st.normal, st.width, st.height,
                               st.rotation, offset=self.sticker_offset, wall_mesh=wm, fold_roof=(b.roof is None))
                if d is not None:
                    return d  # otherwise (on the roof, recessed face, or another building) projected below
        if st.building_id is not None and self.building_mesh is not None and len(self.building_mesh.faces):
            # Building sticker (e.g. wrap=False, roof, or recessed alcove): project onto buildings only (not door/
            # window 3D models) with tight relief so recessed door/window openings stay open.
            return make_decal(self.building_mesh.vertices, self.building_mesh.faces,
                              st.center, st.normal, st.width, st.height, st.rotation,
                              offset=self.sticker_offset, two_sided=st.two_sided, relief=0.02)
        tm = self.target_mesh() if tm is None else tm
        if tm is None:
            raise ValueError("Nothing to stick it on yet: draw a building or import a 3D model first.")
        return make_decal(tm[0], tm[1], st.center, st.normal, st.width, st.height, st.rotation,
                          offset=self.sticker_offset, two_sided=st.two_sided)

    def _new_sticker(self, image, center, normal, width, height=None, rotation=0.0, opacity=1.0, name="sticker",
                     two_sided=False, backdrop=False) -> Sticker:
        if height is None:
            height = width * image.shape[0] / image.shape[1]
        st = Sticker(name=name, image=image, center=np.asarray(center, float), normal=np.asarray(normal, float),
                     width=float(width), height=float(height), rotation=float(rotation), opacity=float(opacity),
                     two_sided=bool(two_sided), backdrop=bool(backdrop))
        self._attach(st)
        st.decal = self._decal_for(st)
        if len(st.decal.faces) == 0:
            raise ValueError("Nothing to stick to there. Click straight onto a wall or roof.")
        return st

    def add_sticker(self, image, center, normal, width, height=None, rotation=0.0, opacity=1.0, name="sticker",
                    two_sided=False, backdrop=False):
        st = self._new_sticker(image, center, normal, width, height, rotation, opacity, name, two_sided, backdrop)
        self.checkpoint()
        self.stickers.append(st)
        return st

    def add_stickers(self, rows, remove=()) -> list[Sticker]:
        """Several stickers (*rows* of add_sticker's keyword arguments) added, and the stickers in *remove* taken
        away, in one Undo step. A row with nothing to stick to is left out; when nothing changes, there is no Undo
        step."""
        made = []
        for row in rows:
            try:
                made.append(self._new_sticker(**row))
            except ValueError:
                continue
        gone = [st for st in self.stickers if any(st is r for r in remove)]
        if not made and not gone:
            return []
        self.checkpoint()
        self.stickers = [st for st in self.stickers if all(st is not g for g in gone)] + made
        return made

    def update_sticker(self, st: Sticker, checkpoint: bool = True, **changes):
        """Change a sticker. Pass checkpoint=False for the steps of a drag (call checkpoint() once first)."""
        if checkpoint:
            self.checkpoint()
        for k, v in changes.items():
            setattr(st, k, np.array(v, float) if k in ("center", "normal") else v)
        if "center" in changes:
            self._attach(st)
        st.decal = self._decal_for(st)
        return st

    def remove_sticker(self, st: Sticker):
        self.checkpoint()
        self.stickers.remove(st)

    def _pictures_near(self, bids) -> set:
        """The numbers of the stickers on the buildings *bids*, or so close that they may reach one."""
        out, bids = set(), {int(i) for i in bids}
        boxes = np.array([(*b.polygon.bounds[:2], b.base_z, *b.polygon.bounds[2:],
                           max(b.roof_z, b.roof.top() if b.roof is not None else b.roof_z))
                          for b in self.buildings if b.id in bids], float).reshape(-1, 6)
        for i, st in enumerate(self.stickers):
            c, far = np.asarray(st.center, float), 2.0 * max(st.width, st.height) + 1.0
            near = np.all((c > boxes[:, :3] - far) & (c < boxes[:, 3:] + far), axis=1)
            if st.building_id in bids or near.any():
                out.add(i)
        return out

    def _refresh_stickers(self, only=None):
        """Project the stickers onto target_mesh() again (*only*: just the stickers with those indices)."""
        if only is not None and not only:
            return
        tm = self.target_mesh()
        for i, st in enumerate(self.stickers):
            if only is None or i in only:
                st.decal = None if tm is None else self._decal_for(st, tm)

    # ------------------------------------------------------------------ surface materials
    @staticmethod
    def _face_records(b: Building) -> list[tuple]:
        """[(face_key, kind_name, normal, centroid, lo, hi, is_roof_part)] for every face of *b*."""
        from .outlines import solid_kinds

        out = []
        if b is None:
            return out
        if b.solid is not None:
            s = b.solid
            norms = s.normals()
            sk = solid_kinds(s)
            for fi, face in enumerate(s.faces):
                pts = s.vertices[face[0]]
                out.append((f"solid:{fi}", KIND_NAMES[int(sk[fi])], norms[fi], pts.mean(axis=0),
                            pts.min(axis=0), pts.max(axis=0), False))
        else:
            poly = orient(b.polygon, 1.0)
            z0, z1 = float(b.base_z), float(b.roof_z)
            for ring_idx, ring in enumerate([poly.exterior, *poly.interiors]):
                coords = np.asarray(ring.coords)[:, :2]
                for e in range(len(coords) - 1):
                    a, c = coords[e], coords[e + 1]
                    dc = c - a
                    length = float(np.hypot(dc[0], dc[1]))
                    n = np.array([dc[1] / length, -dc[0] / length, 0.0], float) if length > 1e-12 else np.zeros(3)
                    pts = np.array([[a[0], a[1], z0], [c[0], c[1], z0], [c[0], c[1], z1], [a[0], a[1], z1]], float)
                    out.append((f"wall:{ring_idx}:{e}", "walls", n, pts.mean(axis=0),
                                pts.min(axis=0), pts.max(axis=0), False))
            if not poly.is_empty:
                x0, y0, x1, y1 = poly.bounds
                rp = poly.representative_point()
                out.append(("roof:0", "roof", np.array([0.0, 0.0, 1.0], float), np.array([rp.x, rp.y, z1], float),
                            np.array([x0, y0, z1], float), np.array([x1, y1, z1], float), False))
                out.append(("floor:0", "floor", np.array([0.0, 0.0, -1.0], float), np.array([rp.x, rp.y, z0], float),
                            np.array([x0, y0, z0], float), np.array([x1, y1, z0], float), False))
        roof = getattr(b, "roof", None)
        if roof is not None:
            rs = roof.solid
            rnorms = rs.normals()
            rk = roof.kinds()
            for fi, face in enumerate(rs.faces):
                pts = rs.vertices[face[0]]
                out.append((f"roof_solid:{fi}", KIND_NAMES[int(rk[fi])], rnorms[fi], pts.mean(axis=0),
                            pts.min(axis=0), pts.max(axis=0), True))
        return out

    def _face_key_kind(self, b: Building | int | None, face_key: str | None) -> str:
        """Surface kind ("walls", "roof", or "floor") for *face_key* on building *b* (or building id)."""
        from .outlines import solid_kinds

        if isinstance(b, (int, np.integer)):
            b = self.building(int(b))
        if not face_key:
            return "walls"
        fk = str(face_key)
        if fk.startswith("wall:"):
            return "walls"
        if fk.startswith("roof:"):
            return "roof"
        if fk.startswith("floor:"):
            return "floor"
        if fk.startswith("solid:") and b is not None and b.solid is not None:
            try:
                fi = int(fk.split(":", 1)[1])
                sk = solid_kinds(b.solid)
                if 0 <= fi < len(sk):
                    return KIND_NAMES[int(sk[fi])]
            except (ValueError, IndexError):
                pass
        if fk.startswith("roof_solid:") and b is not None and b.roof is not None:
            try:
                fi = int(fk.split(":", 1)[1])
                rk = b.roof.kinds()
                if 0 <= fi < len(rk):
                    return KIND_NAMES[int(rk[fi])]
            except (ValueError, IndexError):
                pass
        return "walls"

    def building_face_keys(self, bid: int) -> list[tuple[str, str]]:
        """[(face_key, surface_kind)] for every face of building *bid*."""
        b = self.building(int(bid))
        if b is None:
            return []
        return [(fk, kind) for fk, kind, *_ in self._face_records(b)]

    def face_key_at(self, bid: int, point, normal, roof_part: bool = False) -> str | None:
        """Canonical face key (`"wall:<ring>:<edge>"`, `"roof:0"`, `"floor:0"`, `"solid:<fi>"`, `"roof_solid:<fi>"`)
        for the single face of building *bid* under *point* / *normal*, or None."""
        b = self.building(int(bid)) if bid is not None else None
        return self._face_key_for_building(b, point, normal, roof_part=roof_part)

    @staticmethod
    def _face_key_for_building(b: Building | None, point, normal, roof_part: bool = False) -> str | None:
        """Canonical face key for the single face of building *b* under *point* / *normal*, or None."""
        if b is None:
            return None
        n = np.asarray(normal, float).ravel()[:3]
        nlen = float(np.linalg.norm(n))
        if nlen > 1e-12:
            n = n / nlen
        p = np.asarray(point, float).ravel()[:3]

        def _match_roof():
            if b.roof is None:
                return None
            fi = b.roof.solid.face_at(p, n, tol=0.15)
            if fi is not None:
                return f"roof_solid:{int(fi)}"
            return None

        if roof_part:
            hit = _match_roof()
            if hit is not None:
                return hit

        if b.solid is not None:
            fi = b.solid.face_at(p, n, tol=0.1)
            if fi is not None:
                return f"solid:{int(fi)}"
        else:
            if n[2] > 0.5 and abs(float(p[2]) - float(b.roof_z)) <= 0.15:
                return "roof:0"
            if n[2] < -0.5 and abs(float(p[2]) - float(b.base_z)) <= 0.15:
                return "floor:0"
            if abs(n[2]) <= 0.5:
                poly = orient(b.polygon, 1.0)
                best = None
                pxy = p[:2]
                nxy = n[:2]
                nxy_len = float(np.hypot(nxy[0], nxy[1]))
                if nxy_len > 1e-12:
                    nxy = nxy / nxy_len
                for ring_idx, ring in enumerate([poly.exterior, *poly.interiors]):
                    coords = np.asarray(ring.coords)[:, :2]
                    for e in range(len(coords) - 1):
                        a, c = coords[e], coords[e + 1]
                        dc = c - a
                        L = float(np.hypot(dc[0], dc[1]))
                        if L < 1e-12:
                            continue
                        en = np.array([dc[1] / L, -dc[0] / L], float)
                        align = float(np.dot(nxy, en)) if nxy_len > 1e-12 else 1.0
                        if align < 0.7:
                            continue
                        t = float(np.clip(np.dot(pxy - a, dc) / (L * L), 0.0, 1.0))
                        proj = a + t * dc
                        dist = float(np.linalg.norm(pxy - proj))
                        score = dist - 0.02 * align
                        if best is None or score < best[0]:
                            best = (score, dist, f"wall:{ring_idx}:{e}")
                if best is not None and best[1] <= 0.5:
                    return best[2]

        if not roof_part:
            hit = _match_roof()
            if hit is not None:
                return hit

        return None

    @classmethod
    def _merged_seam_pairs(cls, b: Building | None) -> list[tuple[str, str]]:
        """[(wall_face_key, roof_face_key)] for 1-to-1 coplanar flush wall / roof-wall pairs across *b*'s eaves
        seam, matching ``roofs._seam_pairs``: only undivided 1-to-1 pairs merge."""
        if b is None or b.roof is None:
            return []
        from .outlines import solid_kinds

        roof = b.roof
        eave = float(roof.eave)
        tol_z = 1e-3
        tol_plane = 1e-3
        tol_end = 1e-2
        cos_tol = math.cos(math.radians(0.5))

        def _eave_edges(verts, loop):
            edges = []
            m = len(loop)
            for i in range(m):
                p = verts[loop[i]]
                q = verts[loop[(i + 1) % m]]
                if abs(float(p[2]) - eave) <= tol_z and abs(float(q[2]) - eave) <= tol_z:
                    if float(np.hypot(q[0] - p[0], q[1] - p[1])) > 1e-4:
                        edges.append((p, q))
            return edges

        # 1. Flush vertical roof-wall faces at z ≈ eave
        rs = roof.solid
        rnorms = rs.normals()
        rk = roof.kinds()
        roof_faces = []  # (r_fk, n, p0, edges)
        for rf in range(len(rs.faces)):
            if KIND_NAMES[int(rk[rf])] != "walls" or not cls._flush(roof, rf):
                continue
            rn = np.asarray(rnorms[rf], float)
            edges = _eave_edges(rs.vertices, rs.faces[rf][0])
            if not edges:
                continue
            roof_faces.append((f"roof_solid:{rf}", rn, edges[0][0], edges))
        if not roof_faces:
            return []

        # 2. Vertical lower wall faces touching z ≈ eave
        wall_faces = []  # (w_fk, n, p0, edges)
        if b.solid is not None:
            ws = b.solid
            wnorms = ws.normals()
            wk = solid_kinds(ws)
            for wf in range(len(ws.faces)):
                if KIND_NAMES[int(wk[wf])] != "walls":
                    continue
                wn = np.asarray(wnorms[wf], float)
                if abs(float(wn[2])) > 0.01:
                    continue
                edges = _eave_edges(ws.vertices, ws.faces[wf][0])
                if not edges:
                    continue
                wall_faces.append((f"solid:{wf}", wn, edges[0][0], edges))
        else:
            if abs(float(b.roof_z) - eave) <= tol_z:
                poly = orient(b.polygon, 1.0)
                for ring_idx, ring in enumerate([poly.exterior, *poly.interiors]):
                    coords = np.asarray(ring.coords)[:, :2]
                    for e in range(len(coords) - 1):
                        a, c = coords[e], coords[e + 1]
                        dc = c - a
                        L = float(np.hypot(dc[0], dc[1]))
                        if L <= 1e-4:
                            continue
                        wn = np.array([dc[1] / L, -dc[0] / L, 0.0], float)
                        pa = np.array([float(a[0]), float(a[1]), eave], float)
                        pc = np.array([float(c[0]), float(c[1]), eave], float)
                        wall_faces.append((f"wall:{ring_idx}:{e}", wn, pa, [(pa, pc)]))
        if not wall_faces:
            return []

        # 3. Match overlapping coplanar eave edges using a shared local tangent axis per wall face
        w_partners: dict[str, set[str]] = {}
        r_partners: dict[str, set[str]] = {}
        pair_spans: dict[tuple[str, str], tuple[float, float, float, float]] = {}

        for w_fk, wn, wp0, wedges in wall_faces:
            u = np.array([-float(wn[1]), float(wn[0]), 0.0], float)
            ul = float(np.linalg.norm(u))
            if ul < 1e-12:
                continue
            u /= ul
            w_segs = []
            for p, q in wedges:
                a, c = float(np.dot(p - wp0, u)), float(np.dot(q - wp0, u))
                w_segs.append((a, c) if a <= c else (c, a))
            w_lo = min(s[0] for s in w_segs)
            w_hi = max(s[1] for s in w_segs)
            for r_fk, rn, rp0, redges in roof_faces:
                if float(np.dot(wn, rn)) < cos_tol:
                    continue
                if abs(float(np.dot(rp0 - wp0, wn))) >= tol_plane:
                    continue
                r_segs = []
                for p, q in redges:
                    a, c = float(np.dot(p - wp0, u)), float(np.dot(q - wp0, u))
                    r_segs.append((a, c) if a <= c else (c, a))
                if any(min(wh, rh) - max(wl, rl) > 1e-3 for wl, wh in w_segs for rl, rh in r_segs):
                    w_partners.setdefault(w_fk, set()).add(r_fk)
                    r_partners.setdefault(r_fk, set()).add(w_fk)
                    pair_spans[(w_fk, r_fk)] = (w_lo, w_hi, min(s[0] for s in r_segs), max(s[1] for s in r_segs))

        pairs = []
        for w_fk, rset in w_partners.items():
            if len(rset) != 1:
                continue
            r_fk = next(iter(rset))
            if len(r_partners.get(r_fk, ())) != 1:
                continue
            wl, wh, rl, rh = pair_spans[(w_fk, r_fk)]
            if abs(wl - rl) <= tol_end and abs(wh - rh) <= tol_end:
                pairs.append((w_fk, r_fk))
        return pairs

    @classmethod
    def _merged_partner_for(cls, b: Building | None, face_key: str) -> str | None:
        """The 1-to-1 flush coplanar seam partner of *face_key* on building *b*, or None."""
        fk = str(face_key or "")
        if not fk or b is None or b.roof is None:
            return None
        for w_fk, r_fk in cls._merged_seam_pairs(b):
            if w_fk == fk:
                return r_fk
            if r_fk == fk:
                return w_fk
        return None

    def merged_face_keys(self, bid: int, face_key: str) -> list[str]:
        """[*face_key*] plus any 1-to-1 flush coplanar wall / roof-wall seam partner on building *bid*
        (matching ``roofs._seam_pairs``). Split faces and detached roofs return ``[face_key]`` alone."""
        fk = str(face_key or "")
        if not fk:
            return []
        b = self.building(int(bid))
        partner = self._merged_partner_for(b, fk)
        return [fk, partner] if partner is not None else [fk]

    def _sync_merged_face_textures(self, bid: int):
        """Ensure 1-to-1 flush merged wall / roof-wall seam pairs share the same per-face texture when
        either partner has one (e.g. a wall painted before a gable roof is placed, or a roof refitted)."""
        slot = self.building_face_textures.get(int(bid))
        if not slot:
            return
        b = self.building(int(bid))
        if b is None or b.roof is None:
            return
        for w_fk, r_fk in self._merged_seam_pairs(b):
            wt = slot.get(w_fk)
            rt = slot.get(r_fk)
            if wt is not None and rt is None:
                slot[r_fk] = wt
            elif rt is not None and wt is None:
                slot[w_fk] = rt

    def face_texture_at(self, bid: int, point=None, normal=None, roof_part: bool = False,
                        face_key: str | None = None) -> SurfaceTexture | None:
        """Resolved texture on building *bid*'s clicked face: per-face -> per-building -> all-buildings -> None."""
        bid = int(bid)
        if face_key is not None:
            fk = str(face_key)
            kind = self._face_key_kind(bid, fk)
        else:
            if point is None or normal is None:
                return None
            fk = self.face_key_at(bid, point, normal, roof_part=roof_part)
            kind = self._face_key_kind(bid, fk) if fk is not None else self.surface_kind_at(bid, point, normal)
        if fk is not None:
            tex = self.building_face_textures.get(bid, {}).get(fk)
            if tex is not None:
                return tex
        tex = self.building_textures.get(bid, {}).get(kind)
        if tex is not None:
            return tex
        return self.textures.get(kind)

    def _sticker_matches_records(self, b: Building, st: Sticker, face_keys: set[str], recs: list[tuple]) -> bool:
        """True when sticker *st* sits on one of building *b*'s faces in *face_keys* (whose records are *recs*)."""
        if st.building_id != b.id or not recs:
            return False
        fk_main = self._face_key_for_building(b, st.center, st.normal, roof_part=False)
        if fk_main in face_keys:
            return True
        if b.roof is not None:
            fk_roof = self._face_key_for_building(b, st.center, st.normal, roof_part=True)
            if fk_roof in face_keys:
                return True
        sn = np.asarray(st.normal, float).ravel()[:3]
        sn_len = float(np.linalg.norm(sn))
        sc = np.asarray(st.center, float).ravel()[:3]
        if sn_len > 1e-12:
            sn = sn / sn_len
            for _fk, _kind, fn, centroid, lo, hi, _is_roof in recs:
                if float(np.dot(sn, fn)) <= 0.9:
                    continue
                dist = float(np.dot(sc - centroid, fn))
                if abs(dist) > 0.25:
                    continue
                proj = sc - dist * fn
                if np.all(proj >= lo - 0.02) and np.all(proj <= hi + 0.02):
                    return True
        decal = st.decal
        if decal is not None and len(decal.faces):
            V = np.asarray(decal.vertices, float)
            F = np.asarray(decal.faces, np.int64)
            T = V[F]
            cross = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            areas = 0.5 * np.linalg.norm(cross, axis=1)
            total = float(areas.sum())
            if total > 1e-9:
                norms = cross / np.maximum(2.0 * areas[:, None], 1e-12)
                mids = T.mean(axis=1)
                hit_mask = np.zeros(len(F), bool)
                for _fk, _kind, fn, centroid, lo, hi, _is_roof in recs:
                    aligned = (norms @ fn) > 0.9
                    dist = (mids - centroid) @ fn
                    near = np.abs(dist) <= 0.12
                    proj = mids - dist[:, None] * fn
                    in_box = np.all((proj >= lo - 0.02) & (proj <= hi + 0.02), axis=1)
                    hit_mask |= aligned & near & in_box
                if float(areas[hit_mask].sum()) >= 0.5 * total:
                    return True
        return False

    def _clear_stickers_on_faces(self, bid: int, face_keys, extra=()) -> int:
        """Remove stickers attached to any face in *face_keys* of building *bid* (plus any in *extra* on *bid*).
        Caller owns checkpointing. Returns how many stickers were removed."""
        if not self.stickers:
            return 0
        b = self.building(int(bid))
        if b is None:
            return 0
        fk_set = {str(k) for k in face_keys}
        recs = [rec for rec in self._face_records(b) if rec[0] in fk_set]
        extra_ids = {id(s) for s in (extra or ()) if s is not None and s.building_id == b.id}
        kept = [
            st for st in self.stickers
            if id(st) not in extra_ids and not self._sticker_matches_records(b, st, fk_set, recs)
        ]
        removed = len(self.stickers) - len(kept)
        if removed:
            self.stickers = kept
        return removed

    def _clear_stickers_on_surfaces(self, bid: int, kinds, extra=()) -> int:
        """Remove stickers attached to any surface in *kinds* ("walls"/"roof"/"floor") of building *bid*."""
        if not self.stickers:
            return 0
        b = self.building(int(bid))
        if b is None:
            return 0
        kind_set = set(kinds)
        recs = [rec for rec in self._face_records(b) if rec[1] in kind_set]
        fk_set = {rec[0] for rec in recs}
        extra_ids = {id(s) for s in (extra or ()) if s is not None and s.building_id == b.id}
        kept = [
            st for st in self.stickers
            if id(st) not in extra_ids and not self._sticker_matches_records(b, st, fk_set, recs)
        ]
        removed = len(self.stickers) - len(kept)
        if removed:
            self.stickers = kept
        return removed

    def set_face_texture(self, bid: int, face_key: str, image, tile_w: float, tile_h: float | None = None,
                         name: str = "", checkpoint: bool = True, include_merged: bool = True,
                         clear_stickers: bool = True, extra_stickers=()) -> SurfaceTexture:
        """Tile *image* over one single face (*face_key*) of building *bid* (SketchUp-style Paint Bucket).
        When *include_merged* is True (default), any 1-to-1 flush coplanar wall / roof-wall seam partner is painted
        with the same SurfaceTexture instance in the same undo step.
        When *clear_stickers* is True (default), stickers sitting on the painted face(s) are replaced by the painted
        material in the same undo step."""
        bid = int(bid)
        if self.building(bid) is None:
            raise ValueError(f"There is no building #{bid}.")
        fk = str(face_key)
        if not fk:
            raise ValueError("A face key is required.")
        keys = self.merged_face_keys(bid, fk) if include_merged else [fk]
        if checkpoint:
            self.checkpoint()
        tex = SurfaceTexture(image, float(tile_w), float(tile_h or tile_w), name)
        slot = self.building_face_textures.setdefault(bid, {})
        for k in keys:
            slot[k] = tex
        if fk == "roof":
            self.clear_geotiff_follow(bid, ["roof"])
        if clear_stickers:
            self._clear_stickers_on_faces(bid, keys, extra=extra_stickers)
        return tex

    def clear_face_texture(self, bid: int, face_key: str | None = None, kind: str | None = None,
                           checkpoint: bool = True, include_merged: bool = True):
        """Clear per-face texture override(s) on building *bid* (one *face_key*, one surface *kind*, or all)."""
        bid = int(bid)
        slot = self.building_face_textures.get(bid)
        if not slot:
            return
        if face_key is not None:
            cand = self.merged_face_keys(bid, str(face_key)) if include_merged else [str(face_key)]
            keys = [k for k in cand if k in slot]
        elif kind is not None:
            b = self.building(bid)
            kinds = set(["walls", "roof", "floor"] if kind == "all" else _kinds_of(kind))
            keys = [fk for fk in list(slot) if self._face_key_kind(b, fk) in kinds]
        else:
            keys = list(slot)
        if not keys:
            return
        if checkpoint:
            self.checkpoint()
        for fk in keys:
            slot.pop(fk, None)
        if not slot:
            self.building_face_textures.pop(bid, None)

    @staticmethod
    def _face_outline(b: Building, key: str):
        """The outline (points of its loops, the outer one first) of building *b*'s face *key*, or None."""
        kind, _, i = str(key).partition(":")
        s = b.solid if kind == "solid" else b.roof.solid if kind == "roof_solid" and b.roof is not None else None
        if s is not None:
            return [np.asarray(s.vertices[loop], float) for loop in s.faces[int(i)]]
        poly = orient(b.polygon, 1.0)
        rings = [np.asarray(ring.coords)[:-1, :2] for ring in (poly.exterior, *poly.interiors)]
        z0, z1 = float(b.base_z), float(b.roof_z)
        if kind in ("roof", "floor"):
            return [np.column_stack([ring, np.full(len(ring), z1 if kind == "roof" else z0)]) for ring in rings]
        if kind != "wall":
            return None
        ring_idx, _, e = i.partition(":")
        ring = rings[int(ring_idx)]
        a, c = ring[int(e)], ring[(int(e) + 1) % len(ring)]
        return [np.array([[*a, z0], [*c, z0], [*c, z1], [*a, z1]], float)]

    def _migrate_face_textures(self, b_old: Building, b_new: Building, source_textures: dict | None = None,
                               target_id: int | None = None):
        """Carry per-face textures from *b_old* onto matching faces of *b_new* after solid promotion or face edits. A
        face takes the paint of the face it was: of the old ones near its plane, the one it covers most of. That may be
        one without paint: a plain wall stays plain however near its plane a painted door is."""
        src_id = int(b_old.id)
        dst_id = src_id if target_id is None else int(target_id)
        old_map = dict(source_textures) if source_textures is not None else dict(
            self.building_face_textures.get(src_id, {})
        )
        if not old_map:
            return
        old_recs = self._face_records(b_old)
        new_recs = self._face_records(b_new)
        old_by_key = {rec[0]: rec for rec in old_recs}
        painted_old = [(*rec, old_map[rec[0]]) for rec in old_recs if rec[0] in old_map]
        if not painted_old:
            return
        migrated: dict[str, SurfaceTexture] = {}
        matched_old: set[str] = set()
        unmatched_new: list = []
        plain_old = [rec for rec in old_recs if rec[0] not in old_map]
        plain_at = [np.array([rec[k] for rec in plain_old], float).reshape(-1, 3) for k in (2, 3, 4, 5)]
        outlines: dict = {}

        def flat(b, key, n):
            """The face *key* of *b* as a polygon, seen along *n*."""
            u = np.cross(n, (0.0, 0.0, 1.0) if abs(float(n[2])) < 0.9 else (1.0, 0.0, 0.0))
            u /= np.linalg.norm(u)
            at = (id(b), key)
            if at not in outlines:
                outlines[at] = self._face_outline(b, key)
            loops = outlines[at]
            if not loops:
                return shapely.Polygon()
            axes = np.column_stack([u, np.cross(n, u)])
            return shapely.Polygon(loops[0] @ axes, [h @ axes for h in loops[1:]]).buffer(0)

        def covers(rec, new_poly, ofk) -> tuple:
            """How much of the old face *ofk* the new face *rec* covers: the share of it, and the area."""
            old_poly = flat(b_old, ofk, rec[2])
            area = float(new_poly.intersection(old_poly).area) if old_poly.area > 1e-9 else 0.0
            return (round(area / old_poly.area, 2), area) if area > 1e-9 else (0.0, 0.0)

        def plain_near(rec, reach) -> list:
            """The keys of the old faces without paint that the new face *rec* may have been."""
            _k, nk, nn, nc, nlo, nhi, nroof = rec
            if not plain_old:
                return []
            on, oc, olo, ohi = plain_at
            ok = (on @ nn > 0.96) & (np.abs(np.einsum("ij,ij->i", nc - oc, on)) <= reach)
            if np.isfinite(reach):
                ok &= np.all((nlo <= ohi + 0.15) & (nhi >= olo - 0.15), axis=1)
            return [plain_old[i][0] for i in np.flatnonzero(ok)
                    if plain_old[i][1] == nk and plain_old[i][6] == nroof]

        def was(rec, painted, reach=0.15, gone=None):
            """Which of *painted* [(score, texture, old key)] the new face *rec* was, or None: a face without paint."""
            plain = [k for k in plain_near(rec, reach) if gone is None or k in gone]
            if not plain and len(painted) == 1:
                return painted[0]
            new_poly = flat(b_new, rec[0], rec[2])
            much = [(covers(rec, new_poly, row[2]), -row[0], row) for row in painted]
            share, _s, best = max(much, key=lambda t: t[:2])
            for k in plain:
                here = covers(rec, new_poly, k)
                if here[0] > share[0] or (here[0] == share[0] and here[1] > share[1] * 1.001 + 1e-9):
                    return None
            return best

        def edge_of(slope, n, roof) -> bool:  # the upright edge of a roof looks much the way its steep slope did
            return bool(roof) and abs(float(n[2])) < 0.05 and float(slope[2]) > 0.15

        for rec in new_recs:
            nfk, nk, nn, nc, nlo, nhi, nroof = rec
            # Fast exact-key match when geometry family, kind, and normal stayed the same
            same = old_by_key.get(nfk)
            if (same is not None and nfk in old_map and same[6] == nroof and same[1] == nk
                    and float(np.dot(same[2], nn)) > 0.96 and not edge_of(same[2], nn, nroof)
                    and abs(float(np.dot(nc - same[3], same[2]))) <= 0.15
                    and all(np.allclose(p, q, rtol=0.0, atol=1e-6) for p, q in ((nc, same[3]), (nlo, same[4]),
                                                                                (nhi, same[5])))):
                migrated[nfk] = old_map[nfk]
                matched_old.add(nfk)
                continue
            near = []
            for ofk, ok, on, oc, olo, ohi, oroof, otex in painted_old:
                if oroof != nroof or ok != nk:
                    continue
                if float(np.dot(on, nn)) <= 0.96 or edge_of(on, nn, nroof):
                    continue
                pdist = abs(float(np.dot(nc - oc, on)))
                if pdist > 0.15:
                    continue
                if ofk != nfk and not (np.all(nlo <= ohi + 0.15) and np.all(nhi >= olo - 0.15)):
                    continue
                near.append((pdist + 0.01 * float(np.linalg.norm(nc - oc)), otex, ofk))
            if near:
                best = was(rec, near)
                if best is not None:
                    migrated[nfk] = best[1]
                    matched_old.add(best[2])
            else:
                unmatched_new.append(rec)
        # Second pass: faces translated along their own normal (e.g. Push/Pull on a painted wall/roof)
        remaining_old = [row for row in painted_old if row[0] not in matched_old]
        if remaining_old and unmatched_new:
            still_unmatched = []
            new_n, new_c, new_lo, new_hi = (np.array([rec[k] for rec in new_recs], float) for k in (2, 3, 4, 5))
            gone = {ofk for ofk, _ok, on, oc, olo, ohi, _r in plain_old  # the plain faces that are not where they were
                    if not np.any((new_n @ on > 0.9999) & (np.abs((new_c - oc) @ on) < 1e-3)
                                  & np.all((new_lo <= ohi + 1e-3) & (new_hi >= olo - 1e-3), axis=1))}
            for rec in unmatched_new:
                nfk, nk, nn, nc, _nlo, _nhi, nroof = rec
                near = []
                for ofk, ok, on, oc, olo, ohi, oroof, otex in remaining_old:
                    if oroof != nroof or ok != nk or float(np.dot(on, nn)) <= 0.96 or edge_of(on, nn, nroof):
                        continue
                    proj = nc - float(np.dot(nc - oc, on)) * on
                    if not (np.all(proj >= olo - 0.15) and np.all(proj <= ohi + 0.15)):
                        continue
                    tdist = float(np.linalg.norm(proj - oc))
                    ndist = abs(float(np.dot(nc - oc, on)))
                    near.append((tdist + 0.05 * ndist, otex, ofk))
                if near:
                    best = was(rec, near, np.inf, gone)
                    if best is not None:
                        migrated[nfk] = best[1]
                        matched_old.add(best[2])
                else:
                    still_unmatched.append(rec)
            # Third pass (refitted roof slopes/faces whose bbox shifted further than 0.15 m when walls resized)
            remaining_roof = [row for row in painted_old if row[0] not in matched_old and row[6]]
            if remaining_roof and still_unmatched:
                def looks_the_same_way(p, q) -> bool:  # two slopes, the one steeper than the other
                    a, b = (float(np.hypot(v[0], v[1])) for v in (p, q))
                    return min(p[2], q[2], a, b) > 0.05 and float(p[:2] @ q[:2]) > 0.98 * a * b
                for nfk, nk, nn, nc, _nlo, _nhi, nroof in still_unmatched:
                    if not nroof:
                        continue
                    best = None
                    for ofk, ok, on, oc, _olo, _ohi, _oroof, otex in remaining_roof:
                        if ok != nk or edge_of(on, nn, True) or (
                                float(np.dot(on, nn)) <= 0.98 and not looks_the_same_way(on, nn)):
                            continue
                        score = float(np.linalg.norm(nc - oc))
                        if best is None or score < best[0]:
                            best = (score, otex, ofk)
                    if best is not None:
                        migrated[nfk] = best[1]
                        matched_old.add(best[2])
        if migrated:
            self.building_face_textures[dst_id] = migrated
        elif dst_id in self.building_face_textures:
            self.building_face_textures.pop(dst_id, None)

    def set_surface_texture(self, kind: str, image, tile_w: float, tile_h: float | None = None, name: str = "",
                            building_ids=None, clear_stickers: bool = False, extra_stickers=()):
        """Tile *image* over walls/roof/floor ("all" = walls + roof).

        With *building_ids*, only those buildings get it (overriding the all-buildings material).
        With *clear_stickers* True (e.g. Paint Bucket), stickers on the painted surface(s) are replaced in the same
        undo step.
        """
        kinds = _kinds_of(kind)
        kind_set = set(kinds)
        self.checkpoint()
        tex = SurfaceTexture(image, float(tile_w), float(tile_h or tile_w), name)
        for k in kinds:
            if building_ids is None:
                self.textures[k] = tex
            else:
                for bid in building_ids:
                    self.building_textures.setdefault(int(bid), {})[k] = tex
        if building_ids is not None:
            for bid in building_ids:
                self.clear_geotiff_follow(int(bid), kinds)
        targets = list(self.building_face_textures) if building_ids is None else [int(b) for b in building_ids]
        for bid in targets:
            slot = self.building_face_textures.get(bid)
            if not slot:
                continue
            b = self.building(bid)
            for fk in [fk for fk in list(slot) if self._face_key_kind(b, fk) in kind_set]:
                slot.pop(fk, None)
        self.building_face_textures = {bid: d for bid, d in self.building_face_textures.items() if d}
        if clear_stickers:
            st_targets = [b.id for b in self.buildings] if building_ids is None else [int(b) for b in building_ids]
            for bid in st_targets:
                self._clear_stickers_on_surfaces(bid, kind_set, extra=extra_stickers)

    def clear_surface_texture(self, kind: str, building_ids=None):
        kinds = ["walls", "roof", "floor"] if kind == "all" else _kinds_of(kind)
        kind_set = set(kinds)
        self.checkpoint()
        targets = list(self.building_textures) if building_ids is None else [int(b) for b in building_ids]
        for k in kinds:
            if building_ids is None:
                self.textures.pop(k, None)
            for bid in targets:
                self.building_textures.get(bid, {}).pop(k, None)
        self.building_textures = {bid: d for bid, d in self.building_textures.items() if d}
        if building_ids is None:
            self.clear_geotiff_follow(None, kinds)
        else:
            for bid in building_ids:
                self.clear_geotiff_follow(int(bid), kinds)
        ftargets = list(self.building_face_textures) if building_ids is None else [int(b) for b in building_ids]
        for bid in ftargets:
            slot = self.building_face_textures.get(bid)
            if not slot:
                continue
            b = self.building(bid)
            for fk in [fk for fk in list(slot) if self._face_key_kind(b, fk) in kind_set]:
                slot.pop(fk, None)
        self.building_face_textures = {bid: d for bid, d in self.building_face_textures.items() if d}

    def set_color(self, kind: int, rgb):
        self.checkpoint()
        self.colors[kind] = tuple(int(c) for c in rgb)

    def surface_kind_at(self, bid: int, point, normal) -> str:
        """"roof", "floor" or "walls": which of building *bid*'s surfaces the face under *point* is (the Paint
        Bucket's choice). A steep face off the ground, like a spire's, is roof (Solid.roof_faces)."""
        n = np.asarray(normal, float)
        if n[2] < -0.5:
            return "floor"
        b = self.building(int(bid)) if bid is not None else None
        s = self.view_solid(b.id) if b is not None else None  # its walls and its roof piece
        f = s.face_at(point, n, tol=0.1) if s is not None else None
        if f is None:
            return "roof" if n[2] > 0.5 else "walls"
        return "roof" if s.roof_faces()[f] else "walls"

    # ------------------------------------------------------------------ scene
    def _surface_object(self, name, V, F, tex, color, base_uv=None, base_image=None, z_ref=None, wall_limit=0.5,
                        bids=None):
        if tex is not None and getattr(tex, "pinned", None) is not None and bids is not None:
            from .map_piece import pinned_uv  # a picture glued to its building: laid in the building's own frame

            v, f, uv = pinned_uv(self, V, F, tex, bids)
            return exp.SceneObject(name, v, f, uv=uv, image=tex.image, color=(255, 255, 255))
        if tex is not None:
            if z_ref is None:
                z_ref = float(V[:, 2].min()) if len(V) else 0.0
            v, f, uv = box_uv(V, F, tex.tile_w, tex.tile_h, wall_limit=wall_limit, z_ref=z_ref)
            return exp.SceneObject(name, v, f, uv=uv, image=tex.image, color=(255, 255, 255))
        return exp.SceneObject(name, V, F, uv=base_uv, image=base_image, color=color)

    def _building_mesh_objects(self, hidden=None, plain: bool = False, hidden_roofs=None) -> list:
        return self._mesh_objects(self.building_mesh, hidden, plain, hidden_roofs=hidden_roofs)

    def building_triangles(self, bid: int) -> tuple:
        """(vertices, (n, 3) triangles, kinds) of building *bid* as the model draws it now (wallcut.CutPreview)."""
        bm = self.building_mesh
        if bm is None or not len(bm.faces):
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8)
        m = bm.building_ids == int(bid)
        v, f, _ = _subset(bm.vertices, bm.faces, m)
        return v, f, bm.kinds[m]

    def building_block(self, bid: int) -> BuildingMesh:
        """Building *bid* as it is now, a mesh of its own: also between the steps of a drag, before the _rebuild."""
        return self._mesh_of([self.building(int(bid))])

    def stick_on_block(self, bid: int, block: BuildingMesh) -> list:
        """The stickers on building *bid*, put on its *block* (:meth:`building_block`) as it is now."""
        mine = [st for st in self.stickers if st.building_id == bid]
        whole, self.building_mesh = self.building_mesh, block
        try:
            for st in mine:
                st.decal = self._decal_for(st)
        finally:
            self.building_mesh = whole
        return mine

    def preview_objects(self, bid: int, V, F, kinds) -> list:
        """Surfaces that draw building *bid* as the mesh (V, F, kinds) in place of its own (a Cut being pushed or
        pulled), with its own textures and colours, as model_objects would draw it."""
        V = np.asarray(V, float)
        F = np.asarray(F, np.int64).reshape(-1, 3)
        bid = int(bid)
        fks = None
        fov = self.building_face_textures.get(bid)
        if fov and len(F):
            b = self.building(bid)
            recs = [rec for rec in self._face_records(b) if rec[0] in fov] if b is not None else []
            if recs:
                fks = np.full(len(F), "", dtype=object)
                p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
                tc = (p0 + p1 + p2) / 3.0
                tn = np.cross(p1 - p0, p2 - p0)
                tlen = np.linalg.norm(tn, axis=1, keepdims=True)
                valid = tlen[:, 0] > 1e-12
                tn[valid] /= tlen[valid]
                for fk, _k, fn, fc, flo, fhi, _rf in recs:
                    align = (tn @ fn) > 0.96
                    pdist = np.abs((tc - fc) @ fn) <= 0.15
                    in_box = np.all((tc >= flo - 0.15) & (tc <= fhi + 0.15), axis=1)
                    hit = valid & align & pdist & in_box & (fks == "")
                    if hit.any():
                        fks[hit] = fk
                # Second pass: triangles on faces translated along their own normal during a live Push/Pull drag
                unmatched = valid & (fks == "")
                if unmatched.any():
                    for fk, _k, fn, fc, flo, fhi, _rf in recs:
                        align = unmatched & ((tn @ fn) > 0.96)
                        if not align.any():
                            continue
                        idx = np.nonzero(align)[0]
                        proj = tc[idx] - ((tc[idx] - fc) @ fn)[:, None] * fn
                        in_box = np.all((proj >= flo - 0.15) & (proj <= fhi + 0.15), axis=1)
                        if in_box.any():
                            fks[idx[in_box]] = fk
                            unmatched = valid & (fks == "")
                            if not unmatched.any():
                                break
        bm = BuildingMesh(V, F, np.asarray(kinds, np.uint8), np.full(len(F), bid, np.int32), face_keys=fks)
        return self._mesh_objects(bm)

    def _mesh_objects(self, bm, hidden=None, plain: bool = False, hidden_roofs=None) -> list:
        base_of = {b.id: b.base_z for b in self.buildings}
        face_base = np.array([base_of.get(int(i), 0.0) for i in bm.building_ids])
        shown = ~np.isin(bm.building_ids, list(hidden)) if hidden else np.ones(len(bm.kinds), bool)
        parts = getattr(bm, "parts", None)
        if hidden_roofs and parts is not None:
            shown = shown & ~((parts == 1) & np.isin(bm.building_ids, list(hidden_roofs)))
        fks = getattr(bm, "face_keys", None)
        face_ov_all = {} if plain else getattr(self, "building_face_textures", {})
        out, paints = [], {}  # paints: texture id -> its number, in the order they come (depth_order.py)
        for kind, kname in KIND_NAMES.items():
            kmask = (bm.kinds == kind) & shown
            if not kmask.any():
                continue
            groups = {None: [None if plain else self.textures.get(kname), kmask.copy()]}  # texture id -> [tex, faces]
            for bid, overrides in ({} if plain else self.building_textures).items():
                tex = overrides.get(kname)
                if tex is None:
                    continue
                m = kmask & (bm.building_ids == bid)
                groups[None][1] &= ~m
                groups.setdefault(id(tex), [tex, np.zeros_like(kmask)])[1] |= m
            if face_ov_all and fks is not None:
                wide = [g[1] for g in groups.values()]  # (no two faces share a triangle: only these have them)
                for bid, face_ov in face_ov_all.items():
                    if not face_ov:
                        continue
                    own = np.nonzero(kmask & (bm.building_ids == bid))[0]
                    own_fks = fks[own]
                    for fk, tex in face_ov.items():
                        m = own[own_fks == fk]
                        if not len(m):
                            continue
                        for g in wide:
                            g[m] = False
                        groups.setdefault(id(tex), [tex, np.zeros_like(kmask)])[1][m] = True
            for key, (tex, mask) in groups.items():
                if not mask.any():
                    continue
                sub_groups = self._split_mask_by_pbr(bm, kname, mask, fks, plain)
                for pbr_props, sub_mask in sub_groups:
                    if not sub_mask.any():
                        continue
                    v, f, _ = _subset(bm.vertices, bm.faces, sub_mask)
                    name = kname if key is None else f"{kname}_{tex.name or 'custom'}"
                    from_above = kname == "roof" and tex is not None and mapphoto.material_source(tex.name) is not None
                    obj = self._surface_object(name, v, f, tex, self.colors[kind], z_ref=face_base[sub_mask],
                                               wall_limit=0.0 if from_above else 0.5,  # a map photo: seen from above
                                               bids=bm.building_ids[sub_mask])
                    obj.building_ids = bm.building_ids[sub_mask].copy()
                    parts = getattr(bm, "parts", None)  # which triangles are a roof piece's (picking a roof)
                    obj.roof_part = (parts[sub_mask] == 1) if parts is not None else np.zeros(int(sub_mask.sum()), bool)
                    if fks is not None:
                        obj.face_keys = fks[sub_mask].copy()
                    obj.pbr = pbr_props
                    obj.back = -1 if key is None else paints.setdefault(key, len(paints))
                    out.append(obj)
        for obj in out:  # walls in the same place: the paint is seen, not a flicker of both
            obj.back = depth_order.PLAIN if obj.back < 0 else depth_order.steps_back(obj.back, len(paints))
        return out

    def _split_mask_by_pbr(self, bm, kname: str, mask, fks, plain: bool) -> list:
        """Partition *mask* by effective PBR override so per-building/per-face PBR renders independently."""
        if plain or not self.pbr_overrides:
            return [(None, mask)]
        surf_raw = self.pbr_overrides.get(pbr_mat.pbr_key_surface(kname))
        surf_pbr = pbr_mat.PBRProperties.from_dict(surf_raw) if surf_raw is not None else None
        # Fast path: only surface-level overrides exist (no building: overrides)
        bld_keys = [k for k in self.pbr_overrides if k.startswith("building:")]
        if not bld_keys:
            return [(surf_pbr, mask)]
        # Build ordered buckets keyed by PBRProperties.key_tuple() (or None)
        buckets: dict[object, list] = {}
        remaining = mask.copy()
        # Apply in order of decreasing specificity: face -> building:kind -> building
        face_entries: list[tuple[int, str, pbr_mat.PBRProperties]] = []
        kind_entries: list[tuple[int, pbr_mat.PBRProperties]] = []
        whole_entries: list[tuple[int, pbr_mat.PBRProperties]] = []
        for k in bld_keys:
            parts = k.split(":", 3)
            if len(parts) < 2:
                continue
            try:
                bid = int(parts[1])
            except ValueError:
                continue
            props = pbr_mat.PBRProperties.from_dict(self.pbr_overrides[k])
            if len(parts) == 4 and parts[2] == "face":
                face_entries.append((bid, parts[3], props))
            elif len(parts) == 3 and parts[2] == kname:
                kind_entries.append((bid, props))
            elif len(parts) == 2:
                whole_entries.append((bid, props))

        def _claim(sub, props):
            nonlocal remaining
            hit = remaining & sub
            if not hit.any():
                return
            remaining &= ~hit
            pkey = props.key_tuple()
            if pkey not in buckets:
                buckets[pkey] = [props, np.zeros_like(mask)]
            buckets[pkey][1] |= hit

        if fks is not None:
            for bid, fk, props in face_entries:
                _claim((bm.building_ids == bid) & (fks == fk), props)
        for bid, props in kind_entries:
            _claim(bm.building_ids == bid, props)
        for bid, props in whole_entries:
            _claim(bm.building_ids == bid, props)
        out = []
        if remaining.any():
            out.append((surf_pbr, remaining))
        for props, sub in buckets.values():
            if sub.any():
                out.append((props, sub))
        return out

    # ------------------------------------------------------------------ PBR materials & architectural 3D lights
    def get_pbr(self, key: str) -> pbr_mat.PBRProperties:
        """Return the stored PBRProperties for *key*, or Default Matte if unset."""
        raw = self.pbr_overrides.get(str(key))
        return pbr_mat.PBRProperties.from_dict(raw) if raw is not None else pbr_mat.PBRProperties()

    def set_pbr_override(self, key: str, pbr: pbr_mat.PBRProperties | dict) -> pbr_mat.PBRProperties:
        """Store a PBR material override for *key* (surface, building, face, or model) with undo support."""
        clean_key = str(key).strip()
        if not clean_key:
            raise ValueError("PBR override key must be non-empty.")
        props = pbr_mat.PBRProperties.from_dict(pbr)
        self.checkpoint()
        self.pbr_overrides[clean_key] = props.to_dict()
        return props

    def clear_pbr_override(self, key: str) -> bool:
        """Remove a PBR override for *key* (undoable). Returns True if an override was removed."""
        clean_key = str(key).strip()
        if clean_key not in self.pbr_overrides:
            return False
        self.checkpoint()
        self.pbr_overrides.pop(clean_key, None)
        return True

    def resolve_pbr(
        self,
        *,
        building_id: int | None = None,
        kind: str | None = None,
        face_key: str | None = None,
        model_id: int | None = None,
    ) -> pbr_mat.PBRProperties | None:
        """Resolve the most specific PBR override for a model or building surface, or None if default."""
        if not self.pbr_overrides:
            return None
        if model_id is not None:
            raw = self.pbr_overrides.get(pbr_mat.pbr_key_model(model_id))
            return pbr_mat.PBRProperties.from_dict(raw) if raw is not None else None
        candidates: list[str] = []
        if building_id is not None:
            if face_key:
                candidates.append(pbr_mat.pbr_key_building(building_id, face_key=face_key))
            if kind:
                candidates.append(pbr_mat.pbr_key_building(building_id, kind=kind))
            candidates.append(pbr_mat.pbr_key_building(building_id))
        if kind:
            candidates.append(pbr_mat.pbr_key_surface(kind))
        for k in candidates:
            raw = self.pbr_overrides.get(k)
            if raw is not None:
                return pbr_mat.PBRProperties.from_dict(raw)
        return None

    def _next_scene_light_id(self) -> str:
        used = {lt.id for lt in self.scene_lights}
        n = 1
        while f"light_{n}" in used:
            n += 1
        return f"light_{n}"

    def scene_light(self, light_id: str) -> scene_lighting.SceneLight | None:
        for lt in self.scene_lights:
            if lt.id == light_id:
                return lt
        return None

    def add_scene_light(
        self,
        kind: str = "point",
        position=None,
        target=None,
        *,
        name: str | None = None,
        kelvin: float = 3000.0,
        intensity: float = 1.5,
        cone_angle: float = 45.0,
        range_m: float = 15.0,
        enabled: bool = True,
        light_id: str | None = None,
    ) -> scene_lighting.SceneLight:
        """Add an architectural 3D light fixture to the project (undoable)."""
        raw_kind = str(kind or "point").strip().lower()
        clean_kind = raw_kind if raw_kind in scene_lighting.LIGHT_KINDS else "point"
        lid = str(light_id).strip() if light_id else self._next_scene_light_id()
        if any(lt.id == lid for lt in self.scene_lights):
            lid = self._next_scene_light_id()
        count_kind = sum(1 for lt in self.scene_lights if lt.kind == clean_kind) + 1
        label = str(name).strip() if name else f"{scene_lighting.LIGHT_KIND_LABELS[clean_kind]} {count_kind}"
        pos = [0.0, 0.0, 3.0] if position is None else [float(c) for c in position[:3]]
        if target is None:
            if clean_kind == "strip":
                tgt = [pos[0] + 3.0, pos[1], pos[2]]
            else:
                tgt = [pos[0], pos[1], max(0.0, pos[2] - 3.0)]
        else:
            tgt = [float(c) for c in target[:3]]
        light = scene_lighting.SceneLight(
            id=lid,
            name=label,
            kind=clean_kind,
            position=pos,
            target=tgt,
            kelvin=kelvin,
            intensity=intensity,
            cone_angle=cone_angle,
            range_m=range_m,
            enabled=enabled,
        )
        self.checkpoint()
        self.scene_lights.append(light)
        return light

    def update_scene_light(self, light_id: str, **kwargs) -> scene_lighting.SceneLight:
        """Update properties of an existing SceneLight by *light_id* (undoable)."""
        idx = next((i for i, lt in enumerate(self.scene_lights) if lt.id == light_id), None)
        if idx is None:
            raise KeyError(f"Unknown scene light {light_id!r}")
        cur = self.scene_lights[idx]
        data = cur.to_dict()
        for field_name in ("name", "kind", "position", "target", "kelvin", "intensity", "cone_angle", "range_m", "enabled"):
            if field_name in kwargs and kwargs[field_name] is not None:
                data[field_name] = kwargs[field_name]
        updated = scene_lighting.SceneLight.from_dict(data)
        assert updated is not None
        self.checkpoint()
        self.scene_lights[idx] = updated
        return updated

    def toggle_scene_light(self, light_id: str, enabled: bool | None = None) -> scene_lighting.SceneLight:
        """Enable or disable a placed SceneLight (toggles when *enabled* is None)."""
        cur = self.scene_light(light_id)
        if cur is None:
            raise KeyError(f"Unknown scene light {light_id!r}")
        new_state = (not cur.enabled) if enabled is None else bool(enabled)
        return self.update_scene_light(light_id, enabled=new_state)

    def remove_scene_light(self, light_id: str) -> bool:
        """Delete a placed SceneLight by *light_id* (undoable). Returns True if removed."""
        idx = next((i for i, lt in enumerate(self.scene_lights) if lt.id == light_id), None)
        if idx is None:
            return False
        self.checkpoint()
        self.scene_lights.pop(idx)
        return True

    def set_lighting_preset(self, preset: str) -> str:
        """Switch the project's active lighting atmosphere preset (undoable)."""
        canonical = scene_lighting.normalize_lighting_preset(preset)
        if canonical == self.lighting_preset:
            return canonical
        self.checkpoint()
        self.lighting_preset = canonical
        return canonical

    def _hidden_sets(self, hidden, hidden_models) -> tuple:
        hb, hm = self.hidden_items()
        return set(hidden or ()) | hb, set(hidden_models or ()) | hm

    def model_objects(self, hidden=None, plain: bool = False, hidden_models=None, scan: bool = True,
                      hidden_roofs=None) -> list:
        """Surfaces to draw or export; *hidden* building ids, *hidden_models* model ids and *hidden_roofs*
        building ids whose separate roof piece is hidden are left out (the viewer's hide boxes), and so is
        everything on a hidden layer.
        *plain*: buildings in their plain wall and roof colours, without surface textures (Present mode's Before),
        models without their paint colour; an imported mesh keeps its own textures.
        *scan*: False leaves out the scan's own mesh (for drawing some of the buildings and models apart)."""
        hidden, hidden_models = self._hidden_sets(hidden, hidden_models)
        if self.building_mesh is not None and len(self.building_mesh.faces):
            out = self._building_mesh_objects(hidden, plain, hidden_roofs=hidden_roofs)
        else:
            out = self._mesh_data_objects(plain) if scan else []
        share = features.enabled("speed")
        uses, marked = {}, []  # key -> models drawing it; the surfaces that may share
        for m in self.models:
            if m.id in hidden_models or lines3d.is_lines(m):  # free lines have no surface: the window draws them
                continue
            painted = m.color is not None and not plain
            placed = share and m.id not in self.soft_models and _similarity(m.matrix)  # mirrored or stretched: a mapper of its own
            m_pbr = None if plain else self.resolve_pbr(model_id=m.id)
            for p, (name, v, f, uv, image, color) in zip(m.parts, m.world_parts()):
                if painted:
                    out.append(exp.SceneObject(f"{m.name}_{name}", v, f, color=tuple(m.color), model_id=m.id, pbr=m_pbr))
                else:
                    out.append(exp.SceneObject(f"{m.name}_{name}", v, f, uv=uv, image=image,
                                               color=color or self.colors[WALL], model_id=m.id, pbr=m_pbr))
                if placed and len(f):
                    o = out[-1]
                    key = (id(p.vertices), id(p.faces), id(o.uv), o.image is not None)
                    uses.setdefault(key, set()).add(m.id)
                    marked.append((o, key, m.matrix, p))
        for o, key, matrix, p in marked:
            if len(uses[key]) > 1:
                o.instance, o.source = (key, matrix.copy()), p
        return out

    def _mesh_data_objects(self, plain: bool) -> list:
        out = []
        if self.mesh_data is not None:
            for part in self.mesh_data.parts:
                if plain or not self.textures:
                    out.append(exp.SceneObject(part.name, part.vertices, part.faces, uv=part.uv, image=part.image,
                                               color=part.color or self.colors[WALL]))
                    continue
                kinds = surface_kinds(part.vertices, part.faces)
                for kind, kname in KIND_NAMES.items():
                    mask = kinds == kind
                    if not mask.any():
                        continue
                    v, f, used = _subset(part.vertices, part.faces, mask)
                    uv = part.uv[used] if part.uv is not None else None
                    out.append(self._surface_object(f"{part.name}_{kname}", v, f, self.textures.get(kname),
                                                    part.color or self.colors[kind], uv, part.image))
        return out

    def sticker_objects(self, hidden=None, hidden_models=None) -> list:
        """Sticker surfaces; those on hidden buildings / models (or on hidden layers) are left out."""
        hidden, hidden_models = self._hidden_sets(hidden, hidden_models)
        return [exp.SceneObject(f"sticker_{st.name}", st.decal.vertices, st.decal.faces, uv=st.decal.uv,
                                image=st.image, opacity=st.opacity)
                for st in self.stickers
                if st.decal is not None and len(st.decal.faces)
                and not (st.building_id is not None and st.building_id in hidden)
                and not (st.model_id is not None and st.model_id in hidden_models)]

    # ------------------------------------------------------------------ scene tree
    def rename_building(self, bid: int, name: str):
        self.checkpoint()
        for i, b in enumerate(self.buildings):
            if b.id == bid:
                self.buildings[i] = replace(b, name=str(name).strip())

    def scene_outline(self) -> dict:
        """What the scene tree shows: every building with its materials, separate roof piece, and stickers."""
        from . import roof_alone, roofs

        def material(bid, kname):
            b = self.building(bid)
            face_ov = self.building_face_textures.get(bid, {})
            if face_ov:
                names = [t.name or "custom image" for fk, t in face_ov.items() if self._face_key_kind(b, fk) == kname]
                if names:
                    uniq = list(dict.fromkeys(names))
                    if len(uniq) == 1:
                        return f"{uniq[0]} ({len(names)} face{'s' if len(names) != 1 else ''})"
                    return f"mixed ({len(names)} faces)"
            tex = self.building_textures.get(bid, {}).get(kname)
            if tex is not None:
                return tex.name or "custom image"
            tex = self.textures.get(kname)
            return f"{tex.name or 'custom image'} (all buildings)" if tex is not None else "colour"

        def roof_meta(b):
            r = getattr(b, "roof", None)
            if r is None:
                return {"has_roof": False, "roof_kind": None, "roof_label": None,
                        "roof_locked": False, "roof_size": None}
            kind = r.spec.kind
            try:
                size = roof_alone.size_of(r) if len(r.solid.vertices) else None
            except Exception:
                size = None
            return {
                "has_roof": True,
                "roof_kind": kind,
                "roof_label": roofs.LABELS.get(kind, kind),
                "roof_locked": bool(r.spec.locked),
                "roof_size": size,
            }

        ids = {b.id for b in self.buildings}
        mids = {m.id for m in self.models}
        rows = [{"id": b.id, "name": b.name, "label": f"{b.name}  (#{b.id})" if b.name else f"#{b.id}",
                 "area": b.area, "height": b.height, "layer": b.layer,
                 "walls": material(b.id, "walls"), "roof": material(b.id, "roof"),
                 **roof_meta(b),
                 "stickers": [{"index": i, "name": st.name} for i, st in enumerate(self.stickers)
                              if st.building_id == b.id]}
                for b in self.buildings]
        models = [{"id": m.id, "name": m.name, "label": f"{m.name}  (model)", "layer": m.layer,
                   "triangles": m.triangles, "locked": bool(m.locked),
                   "stickers": [{"index": i, "name": st.name} for i, st in enumerate(self.stickers)
                                if st.model_id == m.id]}
                  for m in self.models]
        others = [{"index": i, "name": st.name} for i, st in enumerate(self.stickers)
                  if st.building_id not in ids and st.model_id not in mids]
        return {"buildings": rows, "models": models, "other_stickers": others}

    def scene_objects(self) -> list:
        from . import see_through

        return see_through.with_opacity(self.model_objects() + self.sticker_objects())

    # ------------------------------------------------------------------ export
    def export_3d(self, path, georeferenced: bool = False):
        objs = self.scene_objects()
        if not objs:
            raise ValueError("Nothing to export yet.")
        exp.export_mesh(objs, path, offset=self.offset if georeferenced else None)

    def export_outlines(self, path, three_d: bool = False):
        """The buildings' outlines as DXF or GeoJSON, in real-world coordinates: flat footprints, or with *three_d*
        the roof and base rings and the corner edges from roof to bottom."""
        dxf = Path(path).suffix.lower() == ".dxf"
        if not self.buildings and not (dxf and three_d and lines3d.line_models(self)):
            raise ValueError("There are no buildings yet: draw one, or Find outlines in a scan.")
        if three_d:
            (exp.export_dxf_3d if dxf else exp.export_geojson_3d)(self.buildings, path, offset=self.offset)
            if dxf:
                lines3d.add_to_dxf(path, self, self.offset)  # the free lines go along
        else:
            (exp.export_dxf if dxf else exp.export_geojson)(self.buildings, path, offset=self.offset)

    # ------------------------------------------------------------------ map formats
    def set_location(self, epsg=None, lat=None, lon=None, elevation: float = 0.0, north: float = 0.0):
        """Where the design is on Earth: by its coordinate system (EPSG code of the real-world coordinates) or by
        the latitude / longitude of the drawing's origin, turned so its +Y points *north* degrees clockwise from
        true north. Checked before it is kept. Not an undo step: undo never moves the design on the map."""
        from .geo import check_epsg, check_lat_lon, norm_north

        old = self.location
        if epsg is not None and str(epsg).strip():
            loc = Location(epsg=check_epsg(epsg))
        else:
            lat, lon = check_lat_lon(lat, lon)
            loc = Location(lat=lat, lon=lon, elevation=float(elevation), north=norm_north(north or 0.0))
        self.location = loc
        new = self.location
        if self.earth_dz is not None:  # Earth-centred models placed before and after still meet
            same_kind = (old.epsg is None) == (new.epsg is None) and old.is_set
            self.earth_dz = (self.earth_dz + (new.elevation - old.elevation) if same_kind and new.epsg is None
                             else (self.earth_dz if same_kind and old.epsg == new.epsg else None))
        return self.location

    def geo_frame(self) -> GeoFrame:
        return GeoFrame(self.location, self.offset, self.ground_z())

    def export_map(self, path, overwrite: bool = False):
        """The design for maps and GIS, by *path*'s extension: .kmz (Google Earth), .gdb (Esri File Geodatabase,
        a folder), .slpk (Esri Scene Layer Package) or .3dml (Skyline 3DML, through Skyline's converter)."""
        from . import gis_export, slpk

        ext = Path(path).suffix.lower()
        if ext not in (".kmz", ".gdb", ".slpk", ".3dml"):
            raise ValueError("Map formats are .kmz, .gdb, .slpk and .3dml.")
        frame = self.geo_frame()
        if ext == ".3dml":
            from . import skyline3dml

            return skyline3dml.export_3dml(self.scene_objects(), frame, path, self.display_title)
        if ext == ".kmz":
            return gis_export.export_kmz(self.scene_objects(), self.buildings, frame, path, self.display_title,
                                         self.ground_z())
        if ext == ".slpk":
            return slpk.export_slpk(self.scene_objects(), frame, path, self.display_title)
        mesh = self.building_mesh if self.building_mesh is not None else extrude_buildings(self.buildings)
        buildings, models = group_tags.as_shown(self)
        return gis_export.export_gdb(path, frame, buildings, mesh, models, overwrite=overwrite)

    # ------------------------------------------------------------------ save / open
    def to_dict(self) -> dict:
        """Plain JSON-serializable dict of the project's document state (used by save() and in-memory round-trips)."""
        doc = {
            "version": PROJECT_VERSION,
            "source": self.source,
            "title": self.title,
            "description": self.description,
            "up_axis": self.up_axis,
            "bin_layout": self.bin_layout,
            "offset": self.offset.tolist(),
            "location": self.location.to_dict(),
            "earth_dz": self.earth_dz,
            **({"map_size": float(self.map_size)} if self.map_size > 0 else {}),
            **({"map_terrain": True} if self.map_terrain else {}),
            **({"map_round_photo": True} if self.map_round_photo else {}),
            **({"axes": _axes_to_doc(self.axes)} if self.axes and _axes_to_doc(self.axes) is not None else {}),
            "outline_params": asdict(self.outline_params),
            "buildings": [_building_row(b) for b in self.buildings],
            "built_3d": self.building_mesh is not None,
            "colors": {KIND_NAMES[k]: list(v) for k, v in self.colors.items()},
            "textures": {},
            "building_textures": {},
            "stickers": [],
            "layers": [lay.to_dict() for lay in self.layers],
            "current_layer": self.current_layer,
            "annotations": copy.deepcopy(self.annotations),
            "scenes": copy.deepcopy(self.scenes),
            "models": [],
            "groups": [g.to_dict() for g in self.groups],
            "definitions": [],
        }
        if self.tag_folders:
            doc["tag_folders"] = list(self.tag_folders)
        if self.fog:
            doc["fog"] = copy.deepcopy(self.fog)
        anim_norm = anim_engine.normalize_animation_settings(getattr(self, "animation_settings", None))
        if anim_norm != anim_engine.default_animation_settings():
            doc["animation_settings"] = anim_norm
        if self.section_planes:
            doc["section_planes"] = [_copy_section_plane(sp) for sp in self.section_planes]
        if self.section_planes or (not self.section_fill_enabled) or self.section_fill_color != DEFAULT_SECTION_FILL_COLOR:
            doc["section_fill_enabled"] = bool(self.section_fill_enabled)
            doc["section_fill_color"] = str(self.section_fill_color)
        if self.dimensions:  # only when there are some: files without dimensions stay as they were
            doc["dimensions"] = copy.deepcopy(self.dimensions)
        if self.guides:
            doc["guides"] = [_guide_to_doc(g) for g in self.guides]
        if self.guide_points:
            doc["guide_points"] = [np.asarray(q, float).tolist() for q in self.guide_points]
        turned = getattr(self.data, "turned", None)
        if turned is not None:  # Turn the scan: the scan is read again from its file and turned as it was
            doc["scan_turn"] = np.asarray(turned, float).tolist()
        attached = [[m, b] for m, b in sorted(self.attached.items())
                    if self.model(m) is not None and self.building(b) is not None]
        if attached:
            doc["attached"] = attached
        if self.compact:
            doc["compact"] = dict(self.compact)
        if self.sheets:
            doc["sheets"] = copy.deepcopy(self.sheets)
        for key in ("survey_points", "contours", "profiles"):  # survey items (survey/model.py), when there are any
            if getattr(self, key):
                doc[key] = copy.deepcopy(getattr(self, key))
        if self.rooms:  # only when there are some (room_ops.py)
            from . import room_ops

            doc["rooms"] = room_ops.rooms_to_doc(self.rooms)
        if self.display_unit != units_mod.DEFAULT_UNIT:
            doc["display_unit"] = self.display_unit
        if self.storeys:
            doc["storeys"] = st_mod.storeys_to_doc(self.storeys)
        if self.active_storey_id is not None and self.storey(self.active_storey_id) is not None:
            doc["active_storey_id"] = int(self.active_storey_id)
        if self.soft_models:
            doc["soft_models"] = [[int(k), float(v)] for k, v in sorted(self.soft_models.items())]
        if self.ifc_types:
            from .ifc_export import types_to_doc

            doc["ifc_types"] = types_to_doc(self.ifc_types)
        if self.ifc_seed:
            doc["ifc_seed"] = self.ifc_seed
        if self.report_prices:
            doc["report_prices"] = _prices_to_doc(self.report_prices)
        more = scans.to_doc(self)  # only when there is more than one scan
        if more:
            doc["more_scans"] = more
        if self.realism:
            doc["realism"] = copy.deepcopy(self.realism)
        if self.panel_data:
            doc["panel_data"] = panel_data.to_doc(self)
        if self.pbr_overrides:
            doc["pbr_overrides"] = copy.deepcopy(self.pbr_overrides)
        if self.scene_lights:
            doc["scene_lights"] = [lt.to_dict() for lt in self.scene_lights]
        if self.lighting_preset and self.lighting_preset != scene_lighting.DEFAULT_LIGHTING_PRESET:
            doc["lighting_preset"] = self.lighting_preset
        follow = {
            str(bid): sorted(surfs)
            for bid, surfs in sorted(self.geotiff_follow_surfaces.items())
            if surfs and self.building(bid) is not None
        }
        if follow:
            doc["geotiff_follow_surfaces"] = follow
        if not self.auto_geotiff_follow:
            doc["auto_geotiff_follow"] = False
        return doc

    @classmethod
    def from_dict(cls, doc: dict) -> "Project":
        """Build a Project from a JSON document dict (the inverse of to_dict())."""
        prj = cls()
        doc = doc if isinstance(doc, dict) else {}
        prj.source = doc.get("source")
        prj.title = str(doc.get("title", "") or "")
        prj.description = str(doc.get("description", "") or "")
        saving = doc.get("compact")
        prj.compact = ({"lock_textures": bool(saving.get("lock_textures", True)),
                        "texture_size": int(saving.get("texture_size", 2048))}
                       if isinstance(saving, dict) else None)
        prj.up_axis = doc.get("up_axis", "auto")
        prj.bin_layout = doc.get("bin_layout", "auto")
        prj.offset = np.asarray(doc.get("offset", [0, 0, 0]), float)
        prj.location = Location.from_dict(doc.get("location"))
        dz = doc.get("earth_dz")
        prj.earth_dz = float(dz) if isinstance(dz, (int, float)) and math.isfinite(dz) else None
        prj.axes = _axes_from(doc.get("axes"))
        prj.map_terrain = doc.get("map_terrain") is True
        prj.map_round_photo = doc.get("map_round_photo") is True
        size = doc.get("map_size")
        prj.map_size = (min(float(size), MAX_MAP_SIZE)
                        if isinstance(size, (int, float)) and math.isfinite(size) and size > 0 else 0.0)
        prj.outline_params = OutlineParams(**doc.get("outline_params", {}))
        prj.colors = {NAME_KINDS[k]: tuple(v) for k, v in doc.get("colors", {}).items()} or dict(OLD_COLORS)
        prj.buildings = [_building_from_row(b) for b in doc.get("buildings", [])]
        prj.building_mesh = extrude_buildings(prj.buildings) if doc.get("built_3d") else None
        prj.layers = [Layer.from_dict(lay) for lay in doc.get("layers", []) if isinstance(lay, dict) and "name" in lay]
        raw_folders = doc.get("tag_folders")
        prj.tag_folders = _clean_tag_folders(raw_folders)
        raw_fog = doc.get("fog")
        prj.fog = copy.deepcopy(raw_fog) if isinstance(raw_fog, dict) else {}
        prj._tidy_layers(doc.get("current_layer", DEFAULT_LAYER))
        prj.annotations = _load_annotations_doc(doc)
        prj.section_planes = _load_section_planes_doc(doc)
        prj.section_fill_enabled = bool(doc.get("section_fill_enabled", True))
        prj.section_fill_color = _norm_hex_color(doc.get("section_fill_color"), DEFAULT_SECTION_FILL_COLOR)
        prj.dimensions = [dims.copy_dimension(d) for d in doc.get("dimensions", [])]
        raw_guides = doc.get("guides")
        prj.guides = [g for row in (raw_guides if isinstance(raw_guides, list) else ())
                      if (g := _guide_from_doc(row)) is not None]
        prj.guide_points = _guide_points_from(doc.get("guide_points"))
        prj.attached = {int(m): int(b) for m, b in doc.get("attached", [])}
        prj.scenes = [normalize_scene(s, default_id=f"scene-{i + 1}")
                      for i, s in enumerate(doc.get("scenes", [])) if isinstance(s, dict)]
        prj.animation_settings = anim_engine.normalize_animation_settings(doc.get("animation_settings"))
        sheets = doc.get("sheets")
        prj.sheets = [copy.deepcopy(s) for s in sheets if isinstance(s, dict)] if isinstance(sheets, list) else []
        for key in ("survey_points", "contours", "profiles"):
            items = doc.get(key)
            setattr(prj, key, [copy.deepcopy(s) for s in items if isinstance(s, dict)]
                    if isinstance(items, list) else [])
        from . import room_ops

        prj.rooms = room_ops.rooms_from_doc(doc.get("rooms"))
        prj.display_unit = units_mod.normalize_unit(doc.get("display_unit"))
        raw_storeys = doc.get("storeys")
        prj.storeys = st_mod.storeys_from_doc(raw_storeys) if isinstance(raw_storeys, list) else []
        raw_active = doc.get("active_storey_id")
        prj.active_storey_id = (int(raw_active) if isinstance(raw_active, (int, float))
                                and not isinstance(raw_active, bool)
                                and prj.storey(int(raw_active)) is not None else None)
        prj.ifc_types, prj.ifc_seed = _ifc_from_doc(doc)
        prj.soft_models = _soft_from_doc(doc.get("soft_models"))
        prj.report_prices = _prices_from_doc(doc.get("report_prices"))
        scans.from_doc(prj, doc.get("more_scans"), read=False)
        prj.realism = realism_mod.clean(doc.get("realism"))
        prj.panel_data = panel_data.clean(doc.get("panel_data"))
        prj.pbr_overrides = _pbr_overrides_from_doc(doc.get("pbr_overrides"))
        prj.scene_lights = _scene_lights_from_doc(doc.get("scene_lights"))
        prj.lighting_preset = scene_lighting.normalize_lighting_preset(doc.get("lighting_preset"))
        prj.geotiff_follow_surfaces = _geotiff_follow_from_doc(doc.get("geotiff_follow_surfaces"))
        prj.auto_geotiff_follow = bool(doc.get("auto_geotiff_follow", True))
        prj.extra_doc = {k: copy.deepcopy(v) for k, v in doc.items() if k not in KNOWN_KEYS}
        if "storeys" in doc and not isinstance(raw_storeys, list):
            prj.extra_doc["storeys"] = copy.deepcopy(raw_storeys)
        prj.groups = [Group.from_dict(g) for g in doc.get("groups", [])]
        prj._tidy_layers(prj.current_layer)  # a layer for every group's tag
        prj._tidy_groups()
        if prj.building_mesh is not None and prj.groups:
            prj.building_mesh = prj._building_mesh_now()
        prj.mark_saved()
        return prj

    def save(self, path, backup=None):
        """Save the project (zip, version 3): settings in project.json, images as PNG, each model's geometry
        as models/model_<id>.npz, so the project does not need the original model files. With *backup* (a path beside
        it) the file that was at *path* is kept there."""
        doc = self.to_dict()
        if doc.get("more_scans") and isinstance(path, (str, os.PathLike)):
            doc["more_scans"] = scans.with_places(doc["more_scans"], path)
        from .projectzip import ZipWriter

        def _write_zip(target):
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
                w = ZipWriter(z, compact=self.compact)  # copies share their parts: geometry and images written once
                for k, t in self.textures.items():
                    doc["textures"][k] = w.texture(t)
                for bid, overrides in self.building_textures.items():
                    doc["building_textures"][str(bid)] = {k: w.texture(t) for k, t in overrides.items()}
                if self.building_face_textures:
                    doc["building_face_textures"] = {
                        str(bid): {fk: w.texture(t) for fk, t in overrides.items()}
                        for bid, overrides in self.building_face_textures.items() if overrides
                    }
                if self.materials:
                    doc["materials"] = [w.texture(t) for t in self.materials]
                doc["stickers"] = [w.sticker(st) for st in self.stickers]
                doc["models"] = [w.model(m) for m in self.models]
                doc["definitions"] = [w.definition(d) for d in self.definitions]
                for k, v in self.extra_doc.items():  # keys from a copy with more features: kept, never over ours
                    doc.setdefault(k, v)
                z.writestr("project.json", json.dumps(doc, indent=1))

        if isinstance(path, (str, os.PathLike)):
            dest = Path(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
            os.close(fd)
            try:
                _write_zip(tmp_name)
                if backup is not None and dest.is_file():
                    _keep_backup(dest, Path(backup))
                os.replace(tmp_name, dest)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        else:
            _write_zip(path)
        self.mark_saved()

    @classmethod
    def open(cls, path):
        """Open a project: version 3 (.ptsm) or an older .vynl file. In an old file whose source was a 3D model
        file, that file comes in as a model where it was; a point cloud source is left out (the buildings stay)."""
        from .projectzip import ZipReader

        prj = cls()
        with zipfile.ZipFile(path) as z:
            doc = json.loads(z.read("project.json"))
            reader = ZipReader(z)
            version = int(doc.get("version", 1))
            src = doc.get("source")
            src_ok = bool(src) and Path(src).exists()
            legacy_model = None
            if version >= 3:
                if src_ok:  # the data file of an outlines-from-a-scan job
                    prj.load(src, doc.get("up_axis", "auto"), doc.get("bin_layout", "auto"))
                    if doc.get("scan_turn") is not None:
                        prj._put_scan_turn(doc["scan_turn"])
            elif src_ok and Path(src).suffix.lower() in MODEL_EXTS:
                legacy_model = src
            prj.source = src
            prj.title = str(doc.get("title", "") or "")
            prj.description = str(doc.get("description", "") or "")
            saving = doc.get("compact")
            prj.compact = ({"lock_textures": bool(saving.get("lock_textures", True)),
                            "texture_size": int(saving.get("texture_size", 2048))}
                           if isinstance(saving, dict) else None)
            prj.up_axis = doc.get("up_axis", "auto")
            prj.bin_layout = doc.get("bin_layout", "auto")
            prj.offset = np.asarray(doc.get("offset", [0, 0, 0]), float)
            prj.location = Location.from_dict(doc.get("location"))
            dz = doc.get("earth_dz")
            prj.earth_dz = float(dz) if isinstance(dz, (int, float)) and math.isfinite(dz) else None
            prj.axes = _axes_from(doc.get("axes"))  # turned drawing axes (ui/rectaxes.py)
            prj.map_terrain = doc.get("map_terrain") is True
            prj.map_round_photo = doc.get("map_round_photo") is True
            size = doc.get("map_size")
            prj.map_size = (min(float(size), MAX_MAP_SIZE)  # as the Location window's box allows
                            if isinstance(size, (int, float)) and math.isfinite(size) and size > 0 else 0.0)
            prj.outline_params = OutlineParams(**doc.get("outline_params", {}))
            prj.colors = {NAME_KINDS[k]: tuple(v) for k, v in doc.get("colors", {}).items()} or dict(OLD_COLORS)
            prj.buildings = [_building_from_row(b) for b in doc.get("buildings", [])]
            built = doc.get("built_3d") or (version < 3 and bool(src) and legacy_model is None and bool(prj.buildings))
            prj.building_mesh = extrude_buildings(prj.buildings) if built else None

            for k, t in doc.get("textures", {}).items():
                prj.textures[k] = reader.texture(t)
            for bid, overrides in doc.get("building_textures", {}).items():
                prj.building_textures[int(bid)] = {k: reader.texture(t) for k, t in overrides.items()}
            for bid, overrides in doc.get("building_face_textures", {}).items():
                if isinstance(overrides, dict):
                    prj.building_face_textures[int(bid)] = {str(fk): reader.texture(t) for fk, t in overrides.items()}
            prj.materials = reader.kept_materials(doc.get("materials"))

            prj.layers = [Layer.from_dict(lay) for lay in doc.get("layers", []) if isinstance(lay, dict) and "name" in lay]
            prj.tag_folders = _clean_tag_folders(doc.get("tag_folders"))
            raw_fog = doc.get("fog")
            prj.fog = copy.deepcopy(raw_fog) if isinstance(raw_fog, dict) else {}
            prj.models = reader.models(doc.get("models", []))
            if legacy_model is not None:
                prj._add_legacy_model(legacy_model, doc.get("up_axis", "auto"))
            prj._tidy_layers(doc.get("current_layer", DEFAULT_LAYER))
            prj.annotations = _load_annotations_doc(doc)
            prj.section_planes = _load_section_planes_doc(doc)
            prj.section_fill_enabled = bool(doc.get("section_fill_enabled", True))
            prj.section_fill_color = _norm_hex_color(doc.get("section_fill_color"), DEFAULT_SECTION_FILL_COLOR)
            prj.dimensions = [dims.copy_dimension(d) for d in doc.get("dimensions", [])]
            raw_guides = doc.get("guides")
            prj.guides = [g for row in (raw_guides if isinstance(raw_guides, list) else ())
                          if (g := _guide_from_doc(row)) is not None]
            prj.guide_points = _guide_points_from(doc.get("guide_points"))
            prj.attached = {int(m): int(b) for m, b in doc.get("attached", [])}
            prj.scenes = [normalize_scene(s, default_id=f"scene-{i + 1}")
                          for i, s in enumerate(doc.get("scenes", [])) if isinstance(s, dict)]
            prj.animation_settings = anim_engine.normalize_animation_settings(doc.get("animation_settings"))

            sheets = doc.get("sheets")  # drawing sheets: anything but a list (e.g. null) is none
            prj.sheets = [copy.deepcopy(s) for s in sheets if isinstance(s, dict)] if isinstance(sheets, list) else []
            for key in ("survey_points", "contours", "profiles"):  # survey items (survey/model.py)
                items = doc.get(key)
                setattr(prj, key, [copy.deepcopy(s) for s in items if isinstance(s, dict)]
                        if isinstance(items, list) else [])
            from . import room_ops

            prj.rooms = room_ops.rooms_from_doc(doc.get("rooms"))
            prj.display_unit = units_mod.normalize_unit(doc.get("display_unit"))
            raw_storeys = doc.get("storeys")
            prj.storeys = st_mod.storeys_from_doc(raw_storeys) if isinstance(raw_storeys, list) else []
            raw_active = doc.get("active_storey_id")
            prj.active_storey_id = (int(raw_active) if isinstance(raw_active, (int, float))
                                    and not isinstance(raw_active, bool)
                                    and prj.storey(int(raw_active)) is not None else None)
            prj.ifc_types, prj.ifc_seed = _ifc_from_doc(doc)
            prj.soft_models = _soft_from_doc(doc.get("soft_models"))
            prj.report_prices = _prices_from_doc(doc.get("report_prices"))
            scans.from_doc(prj, doc.get("more_scans"), path)
            prj.realism = realism_mod.clean(doc.get("realism"))
            prj.panel_data = panel_data.clean(doc.get("panel_data"))
            prj.pbr_overrides = _pbr_overrides_from_doc(doc.get("pbr_overrides"))
            prj.scene_lights = _scene_lights_from_doc(doc.get("scene_lights"))
            prj.lighting_preset = scene_lighting.normalize_lighting_preset(doc.get("lighting_preset"))
            prj.geotiff_follow_surfaces = _geotiff_follow_from_doc(doc.get("geotiff_follow_surfaces"))
            prj.auto_geotiff_follow = bool(doc.get("auto_geotiff_follow", True))
            prj.extra_doc = {k: copy.deepcopy(v) for k, v in doc.items() if k not in KNOWN_KEYS}
            if "storeys" in doc and not isinstance(raw_storeys, list):
                prj.extra_doc["storeys"] = copy.deepcopy(raw_storeys)

            prj.groups = [Group.from_dict(g) for g in doc.get("groups", [])]
            prj._tidy_layers(prj.current_layer)  # a layer for every group's tag
            prj.definitions = [reader.definition(d) for d in doc.get("definitions", [])]
            prj._tidy_groups()
            if prj.building_mesh is not None and prj.groups:
                prj.building_mesh = prj._building_mesh_now()

            for s in doc.get("stickers", []):
                st = reader.sticker(s)
                if legacy_model is not None and st.building_id is None and st.model_id is None:
                    st.model_id = prj._model_at(st.center)
                prj.stickers.append(st)
        if prj.geotiff_follow_surfaces:
            from .map_texture_copy import name_photos

            name_photos(prj)
        prj._refresh_stickers()
        prj.mark_saved()  # what was just opened is what is saved
        return prj

    def _add_legacy_model(self, path, up_axis: str):
        """An old project's mesh file, as a model with its original (file) coordinates so stickers line up."""
        try:
            data = load_mesh(path, up_axis)
        except Exception:
            return None
        if not isinstance(data, MeshModel) or not data.parts:
            return None
        m = ModelObject(id=self._next_model_id(), name=self._unique_model_name(Path(path).stem),
                        parts=list(data.parts), matrix=np.eye(4), layer=DEFAULT_LAYER, source=str(path))
        self.models.append(m)
        return m

    def _tidy_layers(self, current: str):
        """Layer "0" first, a layer for every layer name in use, a current layer that exists."""
        if self.layer(DEFAULT_LAYER) is None:
            self.layers.insert(0, Layer(DEFAULT_LAYER))
        for name in [b.layer for b in self.buildings] + [m.layer for m in self.models] + sorted(group_tags.used(self)):
            if self.layer(name) is None:
                self.layers.append(Layer(name, self._next_layer_color()))
        self.tag_folders = _clean_tag_folders(self.tag_folders)
        seen = {f.lower(): f for f in self.tag_folders}
        for lay in self.layers:
            if lay.folder:
                canon = seen.get(lay.folder.lower())
                if canon is None:
                    self.tag_folders.append(lay.folder)
                    seen[lay.folder.lower()] = lay.folder
                else:
                    lay.folder = canon
        self.current_layer = current if self.layer(current) is not None else DEFAULT_LAYER


def _geotiff_follow_from_doc(raw) -> dict[int, set[str]]:
    """Deserialize persisted geotiff_follow_surfaces ({str(bid): [surface, ...]}) cleanly."""
    out: dict[int, set[str]] = {}
    if not isinstance(raw, dict):
        return out
    for bid_s, surfs in raw.items():
        try:
            bid_i = int(bid_s)
        except (TypeError, ValueError):
            continue
        if isinstance(surfs, (list, tuple, set)):
            clean = {str(s) for s in surfs if str(s) in NAME_KINDS}
            if clean:
                out[bid_i] = clean
    return out


def _clean_tag_folders(raw) -> list[str]:
    """Ordered, deduplicated non-empty tag folder names from a project file."""
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            clean = item.strip()
            if clean and clean.lower() not in seen:
                out.append(clean)
                seen.add(clean.lower())
    return out


def _axes_frame_3d(origin, x_axis, y_axis=None, z_axis=None):
    """Build a right-handed 3D orthonormal axes dict or None if identity/invalid."""
    o = np.asarray(origin, float).ravel()
    if o.size == 2:
        o = np.array([o[0], o[1], 0.0], float)
    elif o.size >= 3:
        o = o[:3].astype(float)
    else:
        return None
    if not np.all(np.isfinite(o)):
        return None
    x = np.asarray(x_axis, float).ravel()
    if x.size < 3 or not np.all(np.isfinite(x[:3])):
        return None
    x = x[:3].astype(float)
    nx = float(np.linalg.norm(x))
    if nx < 1e-9:
        return None
    x = x / nx
    y = None
    if y_axis is not None:
        yv = np.asarray(y_axis, float).ravel()
        if yv.size >= 3 and np.all(np.isfinite(yv[:3])):
            yp = yv[:3] - float(np.dot(yv[:3], x)) * x
            ny = float(np.linalg.norm(yp))
            if ny > 1e-9:
                y = yp / ny
    if y is None and z_axis is not None:
        zv = np.asarray(z_axis, float).ravel()
        if zv.size >= 3 and np.all(np.isfinite(zv[:3])):
            yp = np.cross(zv[:3], x)
            ny = float(np.linalg.norm(yp))
            if ny > 1e-9:
                y = yp / ny
    if y is None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
        y = np.cross(ref, x)
        y = y / float(np.linalg.norm(y))
    z = np.cross(x, y)
    nz = float(np.linalg.norm(z))
    if nz < 1e-9:
        return None
    z = z / nz
    y = np.cross(z, x)
    y = y / float(np.linalg.norm(y))
    if (np.allclose(o, (0.0, 0.0, 0.0), atol=1e-9)
            and np.allclose(x, (1.0, 0.0, 0.0), atol=1e-9)
            and np.allclose(y, (0.0, 1.0, 0.0), atol=1e-9)
            and np.allclose(z, (0.0, 0.0, 1.0), atol=1e-9)):
        return None
    ang = math.degrees(math.atan2(float(x[1]), float(x[0]))) if math.hypot(x[0], x[1]) > 1e-9 else 0.0
    ang = (ang + 180.0) % 360.0 - 180.0
    if abs(ang) < 1e-9:
        ang = 0.0
    return {
        "angle": float(ang),
        "origin": [float(o[0]), float(o[1]), float(o[2])],
        "x_axis": [float(x[0]), float(x[1]), float(x[2])],
        "y_axis": [float(y[0]), float(y[1]), float(y[2])],
        "z_axis": [float(z[0]), float(z[1]), float(z[2])],
    }


def _axes_to_doc(value):
    """Serialize Project.axes (2D legacy or full 3D orthonormal frame) to a JSON-friendly dict."""
    return _axes_from(value)


def _axes_from(value):
    """Turned drawing axes read from a project file: full 3D orthonormal frame dict or None.
    Backward-compatible with legacy 2D {"angle", "origin": [x, y]} files."""
    if not isinstance(value, dict):
        return None
    raw_origin = value.get("origin", (0.0, 0.0, 0.0))
    if "x_axis" in value:
        try:
            return _axes_frame_3d(raw_origin, value["x_axis"], value.get("y_axis"), value.get("z_axis"))
        except (TypeError, ValueError):
            return None
    try:
        angle = float(value.get("angle", 0.0))
        origin = [float(c) for c in raw_origin]
    except (TypeError, ValueError):
        return None
    if len(origin) not in (2, 3) or not all(math.isfinite(c) for c in (angle, *origin)):
        return None
    if len(origin) == 2:
        origin.append(0.0)
    rad = math.radians(angle)
    c, s = math.cos(rad), math.sin(rad)
    return _axes_frame_3d(origin, (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))


def _prices_to_doc(prices) -> list:
    """Prices typed in the report: [[key, price], ...], the key a text or a list of texts."""
    return [[list(k) if isinstance(k, tuple) else k, v] for k, v in sorted((prices or {}).items(), key=str)]


def _prices_from_doc(rows) -> dict:
    out = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, list) and len(row) == 2 and isinstance(row[1], (int, float)) and not isinstance(row[1], bool):
            out[tuple(map(str, row[0])) if isinstance(row[0], list) else str(row[0])] = float(row[1])
    return out


def _soft_from_doc(rows) -> dict:
    """{model id: angle} of a project file (Soften the Selected Models); rows that are not that are left out."""
    return {int(r[0]): min(180.0, max(0.0, float(r[1]))) for r in rows if isinstance(r, list) and len(r) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in r)
            } if isinstance(rows, list) else {}


def _ifc_from_doc(doc) -> tuple:
    """(element types, the design's number for GUIDs) of a project file."""
    if not doc.get("ifc_types") and not doc.get("ifc_seed"):
        return {}, ""
    from .ifc_export import types_from_doc

    return types_from_doc(doc.get("ifc_types")), str(doc.get("ifc_seed") or "")


def _pbr_overrides_from_doc(raw) -> dict[str, dict]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict] = {}
    for key, val in raw.items():
        clean = str(key or "").strip()
        if not clean or not isinstance(val, dict):
            continue
        out[clean] = pbr_mat.PBRProperties.from_dict(val).to_dict()
    return out


def _scene_lights_from_doc(raw) -> list[scene_lighting.SceneLight]:
    if not isinstance(raw, list):
        return []
    out: list[scene_lighting.SceneLight] = []
    seen: set[str] = set()
    for row in raw:
        lt = scene_lighting.SceneLight.from_dict(row)
        if lt is not None and lt.id not in seen:
            out.append(lt)
            seen.add(lt.id)
    return out
