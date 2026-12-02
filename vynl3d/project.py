"""The working state of one job: source data, outlines, 3D model, textures and stickers."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from shapely import wkt

from . import export as exp
from .loaders import MeshModel, PointCloud, load_file
from .outlines import (FLOOR, ROOF, WALL, Building, BuildingMesh, OutlineParams, extrude_buildings,
                       outlines_from_mesh, outlines_from_points)
from .texturing import Decal, box_uv, make_decal, surface_kinds

KIND_NAMES = {WALL: "walls", ROOF: "roof", FLOOR: "floor"}
NAME_KINDS = {v: k for k, v in KIND_NAMES.items()}

DEFAULT_COLORS = {WALL: (222, 214, 200), ROOF: (150, 82, 66), FLOOR: (110, 110, 110)}
UNDO_LIMIT = 50


@dataclass
class Sticker:
    name: str
    image: np.ndarray  # RGBA
    center: np.ndarray
    normal: np.ndarray
    width: float
    height: float
    rotation: float = 0.0
    opacity: float = 1.0
    two_sided: bool = False
    decal: Decal | None = field(default=None, repr=False)


@dataclass
class SurfaceTexture:
    image: np.ndarray
    tile_w: float
    tile_h: float
    name: str = ""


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


def _copy_sticker(st: Sticker) -> Sticker:
    return replace(st, center=np.array(st.center, float), normal=np.array(st.normal, float))


class Project:
    def __init__(self):
        self.source: str | None = None
        self.up_axis = "auto"
        self.bin_layout = "auto"
        self.data: PointCloud | MeshModel | None = None
        self.offset = np.zeros(3)
        self.buildings: list[Building] = []
        self.building_mesh: BuildingMesh | None = None
        self.textures: dict[str, SurfaceTexture] = {}  # surface name -> texture, all buildings
        self.building_textures: dict[int, dict[str, SurfaceTexture]] = {}  # building id -> overrides
        self.stickers: list[Sticker] = []
        self.colors = dict(DEFAULT_COLORS)
        self.outline_params = OutlineParams()
        self.sticker_offset = 0.01  # metres in front of the surface
        self._undo: list[dict] = []
        self._redo: list[dict] = []

    # ------------------------------------------------------------------ undo / redo
    def _state(self) -> dict:
        return {
            "buildings": [replace(b) for b in self.buildings],
            "building_mesh": self.building_mesh,
            "textures": dict(self.textures),
            "building_textures": {bid: dict(d) for bid, d in self.building_textures.items()},
            "stickers": [_copy_sticker(st) for st in self.stickers],
            "colors": dict(self.colors),
        }

    def _restore(self, s: dict):
        self.buildings = [replace(b) for b in s["buildings"]]
        self.building_mesh = s["building_mesh"]
        self.textures = dict(s["textures"])
        self.building_textures = {bid: dict(d) for bid, d in s["building_textures"].items()}
        self.stickers = [_copy_sticker(st) for st in s["stickers"]]
        self.colors = dict(s["colors"])

    def checkpoint(self):
        """Remember the current state so the next change can be undone."""
        self._undo.append(self._state())
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()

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

    def load(self, path, up_axis: str = "auto", bin_layout: str = "auto"):
        data = load_file(path, up_axis=up_axis, bin_layout=bin_layout)
        return self.set_data(data, path, up_axis, bin_layout)

    def set_data(self, data, path, up_axis: str = "auto", bin_layout: str = "auto"):
        """Use already-loaded data (lets the GUI load in a background thread)."""
        self.data = data
        self.source = str(Path(path).resolve())
        self.up_axis, self.bin_layout = up_axis, bin_layout
        self.offset = np.asarray(self.data.offset, float)
        self.buildings = []
        self.building_mesh = None
        self.stickers = []
        self.textures = {}
        self.building_textures = {}
        self._undo.clear()
        self._redo.clear()
        return self.data

    # ------------------------------------------------------------------ outlines
    def extract_outlines(self, params: OutlineParams | None = None, mesh_method: str = "footprint",
                         section_height: float = 1.0, mesh_regularize: bool = False):
        if self.data is None:
            raise ValueError("Open a LAS, BIN or OBJ file first.")
        self.checkpoint()
        if params is not None:
            self.outline_params = params
        p = self.outline_params
        if self.is_point_cloud:
            self.buildings = outlines_from_points(self.data, p)
        else:
            v, f = self.data.combined()
            self.buildings = outlines_from_mesh(v, f, method=mesh_method, section_height=section_height,
                                                regularize=mesh_regularize, angle_tol=p.angle_tol)
        self.building_textures = {}
        if self.building_mesh is not None:
            self._rebuild()
        return self.buildings

    def remove_buildings(self, ids):
        ids = set(ids)
        self.checkpoint()
        self.buildings = [b for b in self.buildings if b.id not in ids]
        for bid in ids:
            self.building_textures.pop(bid, None)
        if self.building_mesh is not None:
            self._rebuild()

    def set_building_height(self, bid: int, height: float, checkpoint: bool = True):
        if checkpoint:
            self.checkpoint()
        for i, b in enumerate(self.buildings):
            if b.id == bid:
                self.buildings[i] = replace(b, roof_z=b.base_z + height)
        if self.building_mesh is not None:
            self._rebuild()

    # ------------------------------------------------------------------ 3D model
    def _rebuild(self):
        self.building_mesh = extrude_buildings(self.buildings)
        self._refresh_stickers()
        return self.building_mesh

    def build_3d(self):
        self.checkpoint()
        return self._rebuild()

    def clear_3d(self):
        self.checkpoint()
        self.building_mesh = None
        self._refresh_stickers()

    def target_mesh(self):
        """(vertices, faces) that stickers and textures go on, or None."""
        if self.building_mesh is not None and len(self.building_mesh.faces):
            return self.building_mesh.vertices, self.building_mesh.faces
        if self.is_mesh:
            return self.data.combined()
        return None

    # ------------------------------------------------------------------ stickers
    def _decal_for(self, st: Sticker) -> Decal:
        tm = self.target_mesh()
        if tm is None:
            raise ValueError("Build the 3D model first (Outlines tab → Build 3D).")
        return make_decal(tm[0], tm[1], st.center, st.normal, st.width, st.height, st.rotation,
                          offset=self.sticker_offset, two_sided=st.two_sided)

    def add_sticker(self, image, center, normal, width, height=None, rotation=0.0, opacity=1.0, name="sticker",
                    two_sided=False):
        if height is None:
            height = width * image.shape[0] / image.shape[1]
        st = Sticker(name=name, image=image, center=np.asarray(center, float), normal=np.asarray(normal, float),
                     width=float(width), height=float(height), rotation=float(rotation), opacity=float(opacity),
                     two_sided=bool(two_sided))
        st.decal = self._decal_for(st)
        if len(st.decal.faces) == 0:
            raise ValueError("Nothing to stick to there. Click straight onto a wall or roof.")
        self.checkpoint()
        self.stickers.append(st)
        return st

    def update_sticker(self, st: Sticker, checkpoint: bool = True, **changes):
        """Change a sticker. Pass checkpoint=False for the steps of a drag (call checkpoint() once first)."""
        if checkpoint:
            self.checkpoint()
        for k, v in changes.items():
            setattr(st, k, np.array(v, float) if k in ("center", "normal") else v)
        st.decal = self._decal_for(st)
        return st

    def remove_sticker(self, st: Sticker):
        self.checkpoint()
        self.stickers.remove(st)

    def _refresh_stickers(self):
        if self.target_mesh() is None:
            for st in self.stickers:
                st.decal = None
            return
        for st in self.stickers:
            st.decal = self._decal_for(st)

    # ------------------------------------------------------------------ surface materials
    def set_surface_texture(self, kind: str, image, tile_w: float, tile_h: float | None = None, name: str = "",
                            building_ids=None):
        """Tile *image* over walls/roof/floor ("all" = walls + roof).

        With *building_ids*, only those buildings get it (overriding the all-buildings material).
        """
        kinds = _kinds_of(kind)
        self.checkpoint()
        tex = SurfaceTexture(image, float(tile_w), float(tile_h or tile_w), name)
        for k in kinds:
            if building_ids is None:
                self.textures[k] = tex
            else:
                for bid in building_ids:
                    self.building_textures.setdefault(int(bid), {})[k] = tex

    def clear_surface_texture(self, kind: str, building_ids=None):
        kinds = ["walls", "roof", "floor"] if kind == "all" else _kinds_of(kind)
        self.checkpoint()
        targets = list(self.building_textures) if building_ids is None else [int(b) for b in building_ids]
        for k in kinds:
            if building_ids is None:
                self.textures.pop(k, None)
            for bid in targets:
                self.building_textures.get(bid, {}).pop(k, None)
        self.building_textures = {bid: d for bid, d in self.building_textures.items() if d}

    def set_color(self, kind: int, rgb):
        self.checkpoint()
        self.colors[kind] = tuple(int(c) for c in rgb)

    # ------------------------------------------------------------------ scene
    def _surface_object(self, name, V, F, tex, color, base_uv=None, base_image=None, z_ref=None):
        if tex is not None:
            if z_ref is None:
                z_ref = float(V[:, 2].min()) if len(V) else 0.0
            v, f, uv = box_uv(V, F, tex.tile_w, tex.tile_h, z_ref=z_ref)
            return exp.SceneObject(name, v, f, uv=uv, image=tex.image, color=(255, 255, 255))
        return exp.SceneObject(name, V, F, uv=base_uv, image=base_image, color=color)

    def _building_mesh_objects(self) -> list:
        bm = self.building_mesh
        base_of = {b.id: b.base_z for b in self.buildings}
        face_base = np.array([base_of.get(int(i), 0.0) for i in bm.building_ids])
        out = []
        for kind, kname in KIND_NAMES.items():
            kmask = bm.kinds == kind
            if not kmask.any():
                continue
            groups = {None: [self.textures.get(kname), kmask.copy()]}  # texture identity -> [texture, faces]
            for bid, overrides in self.building_textures.items():
                tex = overrides.get(kname)
                if tex is None:
                    continue
                m = kmask & (bm.building_ids == bid)
                groups[None][1] &= ~m
                groups.setdefault(id(tex), [tex, np.zeros_like(kmask)])[1] |= m
            for key, (tex, mask) in groups.items():
                if not mask.any():
                    continue
                v, f, _ = _subset(bm.vertices, bm.faces, mask)
                name = kname if key is None else f"{kname}_{tex.name or 'custom'}"
                obj = self._surface_object(name, v, f, tex, self.colors[kind], z_ref=face_base[mask])
                obj.building_ids = bm.building_ids[mask].copy()
                out.append(obj)
        return out

    def model_objects(self) -> list:
        if self.building_mesh is not None and len(self.building_mesh.faces):
            return self._building_mesh_objects()
        out = []
        if self.is_mesh:
            for part in self.data.parts:
                if not self.textures:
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

    def sticker_objects(self) -> list:
        return [exp.SceneObject(f"sticker_{st.name}", st.decal.vertices, st.decal.faces, uv=st.decal.uv,
                                image=st.image, opacity=st.opacity)
                for st in self.stickers if st.decal is not None and len(st.decal.faces)]

    def scene_objects(self) -> list:
        return self.model_objects() + self.sticker_objects()

    # ------------------------------------------------------------------ export
    def export_3d(self, path, georeferenced: bool = False):
        objs = self.scene_objects()
        if not objs:
            raise ValueError("Nothing to export yet.")
        offset = self.offset if georeferenced else None
        if Path(path).suffix.lower() == ".obj":
            exp.export_obj(objs, path, offset=offset)
        else:
            exp.export_glb(objs, path, offset=offset)

    def export_outlines(self, path):
        if not self.buildings:
            raise ValueError("Extract outlines first.")
        if Path(path).suffix.lower() == ".dxf":
            exp.export_dxf(self.buildings, path, offset=self.offset)
        else:
            exp.export_geojson(self.buildings, path, offset=self.offset)

    # ------------------------------------------------------------------ save / open
    def save(self, path):
        doc = {
            "version": 2,
            "source": self.source,
            "up_axis": self.up_axis,
            "bin_layout": self.bin_layout,
            "offset": self.offset.tolist(),
            "outline_params": asdict(self.outline_params),
            "buildings": [{"id": b.id, "wkt": b.polygon.wkt, "base_z": b.base_z, "roof_z": b.roof_z}
                          for b in self.buildings],
            "built_3d": self.building_mesh is not None,
            "colors": {KIND_NAMES[k]: list(v) for k, v in self.colors.items()},
            "textures": {},
            "building_textures": {},
            "stickers": [],
        }
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            written = {}

            def tex_entry(t: SurfaceTexture):
                if id(t) not in written:
                    fn = f"images/texture_{len(written)}.png"
                    z.writestr(fn, _png_bytes(t.image))
                    written[id(t)] = fn
                return {"file": written[id(t)], "tile_w": t.tile_w, "tile_h": t.tile_h, "name": t.name}

            for k, t in self.textures.items():
                doc["textures"][k] = tex_entry(t)
            for bid, overrides in self.building_textures.items():
                doc["building_textures"][str(bid)] = {k: tex_entry(t) for k, t in overrides.items()}
            for i, st in enumerate(self.stickers):
                fn = f"images/sticker_{i}.png"
                z.writestr(fn, _png_bytes(st.image))
                doc["stickers"].append({"name": st.name, "file": fn, "center": st.center.tolist(),
                                        "normal": st.normal.tolist(), "width": st.width, "height": st.height,
                                        "rotation": st.rotation, "opacity": st.opacity,
                                        "two_sided": st.two_sided})
            z.writestr("project.json", json.dumps(doc, indent=1))

    @classmethod
    def open(cls, path):
        prj = cls()
        with zipfile.ZipFile(path) as z:
            doc = json.loads(z.read("project.json"))
            if doc.get("source") and Path(doc["source"]).exists():
                prj.load(doc["source"], doc.get("up_axis", "auto"), doc.get("bin_layout", "auto"))
            prj.source = doc.get("source")
            prj.offset = np.asarray(doc.get("offset", [0, 0, 0]), float)
            prj.outline_params = OutlineParams(**doc.get("outline_params", {}))
            prj.colors = {NAME_KINDS[k]: tuple(v) for k, v in doc.get("colors", {}).items()} or dict(DEFAULT_COLORS)
            prj.buildings = [Building(polygon=wkt.loads(b["wkt"]), base_z=b["base_z"], roof_z=b["roof_z"], id=b["id"])
                             for b in doc.get("buildings", [])]
            if doc.get("built_3d"):
                prj.building_mesh = extrude_buildings(prj.buildings)

            loaded = {}

            def tex_from(t):
                if t["file"] not in loaded:
                    loaded[t["file"]] = _png_array(z.read(t["file"]))
                return SurfaceTexture(loaded[t["file"]], t["tile_w"], t["tile_h"], t.get("name", ""))

            for k, t in doc.get("textures", {}).items():
                prj.textures[k] = tex_from(t)
            for bid, overrides in doc.get("building_textures", {}).items():
                prj.building_textures[int(bid)] = {k: tex_from(t) for k, t in overrides.items()}
            for s in doc.get("stickers", []):
                st = Sticker(name=s["name"], image=_png_array(z.read(s["file"])), center=np.asarray(s["center"]),
                             normal=np.asarray(s["normal"]), width=s["width"], height=s["height"],
                             rotation=s["rotation"], opacity=s["opacity"], two_sided=s.get("two_sided", False))
                prj.stickers.append(st)
        prj._refresh_stickers()
        return prj
