"""Export outlines (GeoJSON, DXF) and decorated 3D scenes (OBJ+MTL, GLB)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely.geometry import mapping
from shapely.geometry.polygon import orient

from .loaders import z_up_to_y_up


@dataclass
class SceneObject:
    name: str
    vertices: np.ndarray  # (N, 3) local, Z-up
    faces: np.ndarray  # (M, 3)
    uv: np.ndarray | None = None
    image: np.ndarray | None = None  # (H, W, 3|4) uint8
    color: tuple | None = None  # RGB 0..255
    opacity: float = 1.0
    building_ids: np.ndarray | None = None  # per face, for picking buildings in the viewer


# =========================================================================== outlines
def export_geojson(buildings, path, offset=(0, 0, 0)):
    ox, oy = float(offset[0]), float(offset[1])
    feats = []
    for b in buildings:
        geom = mapping(orient(b.polygon, 1.0))
        geom["coordinates"] = [[[x + ox, y + oy] for x, y, *_ in ring] for ring in geom["coordinates"]]
        feats.append({
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "id": int(b.id),
                "base_z": round(float(b.base_z) + float(offset[2]), 3),
                "roof_z": round(float(b.roof_z) + float(offset[2]), 3),
                "height": round(float(b.height), 3),
                "area": round(float(b.area), 2),
            },
        })
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=1))


def export_dxf(buildings, path, offset=(0, 0, 0), layer: str = "BUILDINGS"):
    """Minimal AutoCAD R12 DXF: one closed polyline per ring, at the building's base height."""
    ox, oy, oz = (float(o) for o in offset)
    out = ["0", "SECTION", "2", "ENTITIES"]
    for b in buildings:
        z = float(b.base_z) + oz
        for ring in [b.polygon.exterior, *b.polygon.interiors]:
            out += ["0", "POLYLINE", "8", layer, "66", "1", "10", "0.0", "20", "0.0", "30", f"{z:.3f}", "70", "1"]
            for x, y in np.asarray(ring.coords)[:-1, :2]:
                out += ["0", "VERTEX", "8", layer, "10", f"{x + ox:.3f}", "20", f"{y + oy:.3f}", "30", f"{z:.3f}"]
            out += ["0", "SEQEND", "8", layer]
    out += ["0", "ENDSEC", "0", "EOF"]
    Path(path).write_text("\n".join(out) + "\n")


# =========================================================================== 3D
def _prep_vertices(v, offset, y_up):
    v = np.asarray(v, float)
    if offset is not None:
        v = v + np.asarray(offset, float)
    return z_up_to_y_up(v) if y_up else v


def _has_alpha(img):
    return img is not None and img.ndim == 3 and img.shape[2] == 4 and img[..., 3].min() < 255


def export_obj(objects, path, offset=None, y_up: bool = True):
    """Wavefront OBJ + MTL (+ PNG textures next to it)."""
    from PIL import Image

    path = Path(path)
    stem = path.stem
    mtl_lines, obj_lines = [], [f"# Vynl 3D export", f"mtllib {stem}.mtl"]
    vbase = tbase = 1
    for i, o in enumerate(objects):
        mat = f"mat_{i}_{_safe(o.name)}"
        mtl_lines += [f"newmtl {mat}", "Ka 0 0 0", "Ks 0 0 0", "illum 1"]
        rgb = np.array(o.color if o.color is not None else (255, 255, 255)) / 255.0
        mtl_lines.append("Kd {:.4f} {:.4f} {:.4f}".format(*rgb))
        mtl_lines.append(f"d {o.opacity:.3f}")
        textured = o.uv is not None and o.image is not None
        if textured:
            tex = f"{stem}_tex{i}.png"
            Image.fromarray(np.ascontiguousarray(o.image)).save(path.parent / tex)
            mtl_lines.append(f"map_Kd {tex}")
            if _has_alpha(o.image):
                mtl_lines.append(f"map_d {tex}")
        mtl_lines.append("")

        v = _prep_vertices(o.vertices, offset, y_up)
        obj_lines.append(f"o {_safe(o.name)}_{i}")
        obj_lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
        if textured:
            obj_lines += [f"vt {s:.6f} {t:.6f}" for s, t in o.uv]
        obj_lines.append(f"usemtl {mat}")
        f = np.asarray(o.faces) + vbase
        if textured:
            ft = np.asarray(o.faces) + tbase
            obj_lines += [f"f {a}/{x} {b}/{y} {c}/{z}" for (a, b, c), (x, y, z) in zip(f, ft)]
            tbase += len(o.uv)
        else:
            obj_lines += [f"f {a} {b} {c}" for a, b, c in f]
        vbase += len(v)
    path.write_text("\n".join(obj_lines) + "\n")
    (path.parent / f"{stem}.mtl").write_text("\n".join(mtl_lines) + "\n")


def export_glb(objects, path, offset=None, y_up: bool = True):
    """Binary glTF with embedded textures (good for Blender, web viewers, SketchUp, etc.)."""
    import trimesh
    from PIL import Image
    from trimesh.visual.material import PBRMaterial

    scene = trimesh.Scene()
    for i, o in enumerate(objects):
        v = _prep_vertices(o.vertices, offset, y_up)
        alpha = int(round(255 * o.opacity))
        if o.uv is not None and o.image is not None:
            img = Image.fromarray(np.ascontiguousarray(o.image))
            mat = PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.9,
                              alphaMode="BLEND" if _has_alpha(o.image) or o.opacity < 1 else "OPAQUE",
                              baseColorFactor=[255, 255, 255, alpha])
            visual = trimesh.visual.TextureVisuals(uv=np.asarray(o.uv), material=mat)
        else:
            rgb = list(o.color if o.color is not None else (200, 200, 200))
            mat = PBRMaterial(baseColorFactor=rgb + [alpha], metallicFactor=0.0, roughnessFactor=0.9,
                              alphaMode="BLEND" if o.opacity < 1 else "OPAQUE")
            visual = trimesh.visual.TextureVisuals(material=mat)
        mesh = trimesh.Trimesh(v, np.asarray(o.faces), visual=visual, process=False)
        scene.add_geometry(mesh, geom_name=f"{_safe(o.name)}_{i}")
    scene.export(str(path), file_type="glb")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name)) or "object"
