"""Export outlines (GeoJSON, DXF) and decorated 3D scenes (OBJ+MTL, GLB, glTF, STL, PLY, OFF, 3MF, Collada)."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr
from pathlib import Path

import numpy as np
from shapely.geometry import mapping
from shapely.geometry.polygon import orient

from .loaders import collada_available, z_up_to_y_up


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
    model_id: int | None = None  # the imported model (Project.models) this surface belongs to
    # copies that may draw with one mapper (ui/instancing.py): (key, the copy's 4x4 matrix) and the MeshPart
    instance: tuple | None = None
    source: object = None
    pbr: object = None  # optional pbr_materials.PBRProperties override for viewport rendering
    back: int = 0  # steps behind a surface in the same place the view draws it (depth_order.py): paint over plain
    reach: float = 0.0  # how far from 0,0 the buildings of its design go: how big a step has to be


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
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=1), encoding="utf-8")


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
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def outline_3d_lines(b, offset=(0, 0, 0)) -> dict:
    """A building's 3D outline: closed roof and base rings (one per ring of the footprint, courtyards included)
    and the vertical edge at every corner, from the roof down to the ground. Points are (x, y, z) tuples."""
    ox, oy, oz = (float(o) for o in offset)
    roof_z, base_z = float(b.roof_z) + oz, float(b.base_z) + oz
    s = getattr(b, "solid", None)
    if getattr(b, "roof", None) is not None:  # walls and roof piece as one (roofs.py)
        from .roofs import whole

        s = whole(b)
    if s is not None:  # shaped: every roof face's outline, the footprint, and every other edge above the ground
        V = s.vertices + np.array([ox, oy, oz])
        roof_faces = [int(f) for f in np.flatnonzero(s.roof_faces())]
        roof = [[tuple(map(float, V[i])) for i in s.faces[f][0]] for f in roof_faces]
        on_roof = {(min(a, c), max(a, c)) for f in roof_faces for loop in s.faces[f]
                   for a, c in zip(loop, loop[1:] + loop[:1])}
        zmin = float(V[:, 2].min())
        base = [[(float(x) + ox, float(y) + oy, base_z) for x, y in np.asarray(r.coords)[:-1, :2]]
                for r in [b.polygon.exterior, *b.polygon.interiors]]
        edges = [(tuple(map(float, V[a])), tuple(map(float, V[c]))) for a, c in s.edges()
                 if (a, c) not in on_roof and not (V[a, 2] - zmin < 1e-6 and V[c, 2] - zmin < 1e-6)]
        return {"roof": roof, "base": base, "edges": edges}
    roof, base, edges = [], [], []
    for ring in [b.polygon.exterior, *b.polygon.interiors]:
        xy = [(float(x) + ox, float(y) + oy) for x, y in np.asarray(ring.coords)[:-1, :2]]
        roof.append([(x, y, roof_z) for x, y in xy])
        base.append([(x, y, base_z) for x, y in xy])
        edges += [((x, y, roof_z), (x, y, base_z)) for x, y in xy]
    return {"roof": roof, "base": base, "edges": edges}


def export_dxf_3d(buildings, path, offset=(0, 0, 0)):
    """AutoCAD R12 DXF of 3D outlines: closed 3D polylines for the roof (layer ROOF) and base (BASE) of every
    building, and a LINE from roof to ground at every corner (EDGES)."""
    out = ["0", "SECTION", "2", "ENTITIES"]

    def polyline3d(points, layer):
        rows = ["0", "POLYLINE", "8", layer, "66", "1", "10", "0.0", "20", "0.0", "30", "0.0", "70", "9"]  # 3D, closed
        for x, y, z in points:
            rows += ["0", "VERTEX", "8", layer, "10", f"{x:.3f}", "20", f"{y:.3f}", "30", f"{z:.3f}", "70", "32"]
        return rows + ["0", "SEQEND", "8", layer]

    for b in buildings:
        lines = outline_3d_lines(b, offset)
        for ring in lines["roof"]:
            out += polyline3d(ring, "ROOF")
        for ring in lines["base"]:
            out += polyline3d(ring, "BASE")
        for (x1, y1, z1), (x2, y2, z2) in lines["edges"]:
            out += ["0", "LINE", "8", "EDGES", "10", f"{x1:.3f}", "20", f"{y1:.3f}", "30", f"{z1:.3f}",
                    "11", f"{x2:.3f}", "21", f"{y2:.3f}", "31", f"{z2:.3f}"]
    out += ["0", "ENDSEC", "0", "EOF"]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def export_geojson_3d(buildings, path, offset=(0, 0, 0)):
    """GeoJSON of 3D outlines: one MultiLineString Z per building (roof rings, base rings, corner edges)."""
    feats = []
    for b in buildings:
        lines = outline_3d_lines(b, offset)
        parts = [[*ring, ring[0]] for ring in lines["roof"]] + [[*ring, ring[0]] for ring in lines["base"]]
        parts += [list(edge) for edge in lines["edges"]]
        feats.append({
            "type": "Feature",
            "geometry": {"type": "MultiLineString",
                         "coordinates": [[[round(c, 3) for c in p] for p in part] for part in parts]},
            "properties": {
                "id": int(b.id),
                "name": getattr(b, "name", "") or "",
                "base_z": round(float(b.base_z) + float(offset[2]), 3),
                "roof_z": round(float(b.roof_z) + float(offset[2]), 3),
                "height": round(float(b.height), 3),
                "area": round(float(b.area), 2),
            },
        })
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=1), encoding="utf-8")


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
    mtl_lines, obj_lines = [], [f"# PostTerra SketchMapper export", f"mtllib {stem}.mtl"]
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
    path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    (path.parent / f"{stem}.mtl").write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")


def _gltf_scene(objects, offset=None, y_up: bool = True):
    """A trimesh scene with one PBR-material mesh per object (textures kept)."""
    import trimesh
    from PIL import Image
    from trimesh.visual.material import PBRMaterial

    scene = trimesh.Scene()
    pictures = {}  # id(picture) -> (picture, it for trimesh): one for all the objects that show it
    for i, o in enumerate(objects):
        v = _prep_vertices(o.vertices, offset, y_up)
        alpha = int(round(255 * o.opacity))
        if o.uv is not None and o.image is not None:
            if id(o.image) not in pictures:
                pictures[id(o.image)] = (o.image, Image.fromarray(np.ascontiguousarray(o.image)))
            img = pictures[id(o.image)][1]
            mat = PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.9,
                              alphaMode="BLEND" if _has_alpha(o.image) or o.opacity < 1 else "OPAQUE",
                              baseColorFactor=[255, 255, 255, alpha])
            visual = trimesh.visual.TextureVisuals(uv=np.asarray(o.uv), material=mat)
        else:
            rgb = list(o.color if o.color is not None else (200, 200, 200))[:3]
            mat = PBRMaterial(baseColorFactor=rgb + [alpha], metallicFactor=0.0, roughnessFactor=0.9,
                              alphaMode="BLEND" if o.opacity < 1 else "OPAQUE")
            visual = trimesh.visual.TextureVisuals(material=mat)
        mesh = trimesh.Trimesh(v, np.asarray(o.faces), visual=visual, process=False)
        scene.add_geometry(mesh, geom_name=f"{_safe(o.name)}_{i}")
    return scene


def export_glb(objects, path, offset=None, y_up: bool = True):
    """Binary glTF with embedded textures (good for Blender, web viewers, SketchUp, etc.)."""
    _gltf_scene(objects, offset, y_up).export(str(path), file_type="glb")


def export_gltf(objects, path, offset=None, y_up: bool = True):
    """Text glTF as ONE file: buffers and textures are embedded as data URIs (no .bin / .png beside it)."""
    files = _gltf_scene(objects, offset, y_up).export(file_type="gltf", embed_buffers=True)
    data = next((v for k, v in files.items() if k.endswith(".gltf")), None)
    if data is None:  # pragma: no cover - trimesh always names it model.gltf
        raise ValueError("Could not write the glTF file.")
    Path(path).write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))


# --------------------------------------------------------------------------- other 3D formats
EXPORT_FORMATS = {".obj": "Wavefront OBJ", ".glb": "glTF binary", ".gltf": "glTF", ".stl": "STL", ".ply": "PLY",
                  ".off": "OFF", ".3mf": "3MF"}
if collada_available():
    EXPORT_FORMATS[".dae"] = "Collada"
EXPORT_FORMATS[".skp"] = "SketchUp"  # written built in (skp_save.py); the SketchUp SDK is optional (skp.py)

Y_UP_FORMATS = {".obj", ".glb", ".gltf", ".dae"}  # the rest (STL, PLY, OFF, 3MF) are written Z-up


def base_rgba(o: SceneObject) -> tuple:
    """One RGBA colour for an object, for formats without textures: a textured object gives the
    average colour of its image (opaque pixels count most), tinted by its colour."""
    alpha = int(round(255 * float(o.opacity)))
    if o.uv is not None and o.image is not None and np.asarray(o.image).size:
        img = np.asarray(o.image)
        img = img[..., None] if img.ndim == 2 else img
        step = max(1, max(img.shape[:2]) // 256)
        small = img[::step, ::step].astype(float)
        ch = small.shape[2]
        rgb = (small[..., :3] if ch >= 3 else np.repeat(small[..., :1], 3, axis=2)).reshape(-1, 3)
        w = small[..., 3 if ch == 4 else 1].reshape(-1) if ch in (2, 4) else None
        mean = (rgb * w[:, None]).sum(0) / w.sum() if w is not None and w.sum() > 0 else rgb.mean(0)
        tint = np.asarray((o.color if o.color is not None else (255, 255, 255))[:3], float) / 255.0
        r, g, b = (int(round(c)) for c in np.clip(mean * tint, 0, 255))
        return r, g, b, alpha
    r, g, b = (int(c) for c in (o.color if o.color is not None else (200, 200, 200))[:3])
    return r, g, b, alpha


def _combined(objects, offset):
    """All objects in one (V, F, per-face RGBA), Z-up."""
    V, F, C, base = [], [], [], 0
    for o in objects:
        f = np.asarray(o.faces, np.int64).reshape(-1, 3)
        if not len(f):
            continue
        v = _prep_vertices(o.vertices, offset, False)
        V.append(v)
        F.append(f + base)
        C.append(np.tile(np.array(base_rgba(o), np.uint8), (len(f), 1)))
        base += len(v)
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 4), np.uint8)
    return np.vstack(V), np.vstack(F), np.vstack(C)


def _export_stl(objects, path, offset):
    import trimesh

    v, f, _c = _combined(objects, offset)
    trimesh.Trimesh(v, f, process=False).export(str(path), file_type="stl")


def _export_ply(objects, path, offset):
    import trimesh

    v, f, c = _combined(objects, offset)
    trimesh.Trimesh(v, f, face_colors=c, process=False).export(str(path), file_type="ply")


def _export_off(objects, path, offset):
    """OFF with a colour (0..255 RGBA) on every face, as MeshLab and Geomview read it."""
    v, f, c = _combined(objects, offset)
    lines = ["OFF", f"{len(v)} {len(f)} 0"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    lines += [f"3 {a} {b} {cc} {r} {g} {bl} {al}" for (a, b, cc), (r, g, bl, al) in zip(f, c)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


_3MF_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    "</Types>\n")
_3MF_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    "</Relationships>\n")


def _export_3mf(objects, path, offset):
    """3MF in metres: one object per SceneObject, each with its own colour (a base material)."""
    objs = [o for o in objects if len(np.asarray(o.faces))]
    out = io.StringIO()
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n'
              '<model unit="meter" xml:lang="en-US" '
              'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n<resources>\n'
              '<basematerials id="1">\n')
    for o in objs:
        out.write("<base name=%s displaycolor=\"#%02X%02X%02X%02X\"/>\n" % (quoteattr(str(o.name)), *base_rgba(o)))
    out.write("</basematerials>\n")
    for i, o in enumerate(objs):
        v = _prep_vertices(o.vertices, offset, False)
        f = np.asarray(o.faces, np.int64).reshape(-1, 3)
        out.write(f'<object id="{i + 2}" name={quoteattr(str(o.name))} type="model" pid="1" pindex="{i}">'
                  "<mesh><vertices>\n")
        out.write(('<vertex x="%.6f" y="%.6f" z="%.6f"/>\n' * len(v)) % tuple(v.ravel()))
        out.write("</vertices><triangles>\n")
        out.write(('<triangle v1="%d" v2="%d" v3="%d"/>\n' * len(f)) % tuple(f.ravel()))
        out.write("</triangles></mesh></object>\n")
    out.write("</resources>\n<build>\n")
    out.write("".join(f'<item objectid="{i + 2}"/>\n' for i in range(len(objs))))
    out.write("</build>\n</model>\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _3MF_CONTENT_TYPES)
        z.writestr("_rels/.rels", _3MF_RELS)
        z.writestr("3D/3dmodel.model", out.getvalue())


def _export_dae(objects, path, offset):
    """Collada 1.4 (Y-up, metres): one node per object, with its colour or its texture (PNG files beside it)."""
    import collada
    from collada import asset, geometry, material, scene, source
    from PIL import Image

    path = Path(path)
    c = collada.Collada()
    c.assetInfo.unitmeter, c.assetInfo.unitname, c.assetInfo.upaxis = 1.0, "meter", asset.UP_AXIS.Y_UP
    nodes = []
    for i, o in enumerate(objects):
        f = np.asarray(o.faces, np.int64).reshape(-1, 3)
        if not len(f):
            continue
        v = _prep_vertices(o.vertices, offset, True)
        textured = o.uv is not None and o.image is not None
        look = dict(transparent=(1.0, 1.0, 1.0, float(o.opacity)), transparency=1.0, opaque_mode="A_ONE",
                    double_sided=True)
        if textured:
            tex = f"{path.stem}_tex{i}.png"
            Image.fromarray(np.ascontiguousarray(o.image)).save(path.parent / tex)
            img = material.CImage(f"image{i}", tex)
            surface = material.Surface(f"surface{i}", img)
            sampler = material.Sampler2D(f"sampler{i}", surface)
            effect = material.Effect(f"effect{i}", [surface, sampler], "lambert",
                                     diffuse=material.Map(sampler, "UVSET0"), **look)
            c.images.append(img)
        else:
            r, g, b, _a = base_rgba(o)
            effect = material.Effect(f"effect{i}", [], "lambert", diffuse=(r / 255.0, g / 255.0, b / 255.0, 1.0),
                                     **look)
        mat = material.Material(f"material{i}", _safe(o.name), effect)
        c.effects.append(effect)
        c.materials.append(mat)

        sources = [source.FloatSource(f"verts{i}", v.ravel(), ("X", "Y", "Z"))]
        inputs = source.InputList()
        inputs.addInput(0, "VERTEX", f"#verts{i}")
        indices = f.ravel()
        if textured:
            sources.append(source.FloatSource(f"uv{i}", np.asarray(o.uv, float).ravel(), ("S", "T")))
            inputs.addInput(1, "TEXCOORD", f"#uv{i}", set="0")
            indices = np.column_stack([f.ravel(), f.ravel()]).ravel()
        geom = geometry.Geometry(c, f"geometry{i}", _safe(o.name), sources)
        geom.primitives.append(geom.createTriangleSet(indices, inputs, "materialref"))
        c.geometries.append(geom)
        binding = scene.MaterialNode("materialref", mat, inputs=[("UVSET0", "TEXCOORD", "0")] if textured else [])
        nodes.append(scene.Node(f"node{i}_{_safe(o.name)}", children=[scene.GeometryNode(geom, [binding])]))
    sc = scene.Scene("scene", nodes)
    c.scenes.append(sc)
    c.scene = sc
    c.write(str(path))


def export_mesh(objects, path, offset=None):
    """Write the scene in the format given by *path*'s extension (any key of EXPORT_FORMATS).

    OBJ, glTF/GLB and Collada keep textures and are written Y-up (like most 3D apps expect); STL, PLY, OFF
    and 3MF are Z-up and carry one colour per object (STL: no colour). *offset* is added to every vertex
    (georeferenced export)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in EXPORT_FORMATS:
        names = ", ".join(EXPORT_FORMATS)
        raise ValueError(f"Can't export {ext or 'a file without an extension'}: use one of {names}.")
    objects = list(objects)
    if not any(len(np.asarray(o.faces)) for o in objects):
        raise ValueError("Nothing to export yet.")
    writer = {".obj": export_obj, ".glb": export_glb, ".gltf": export_gltf, ".stl": _export_stl,
              ".ply": _export_ply, ".off": _export_off, ".3mf": _export_3mf, ".dae": _export_dae,
              ".skp": _export_skp}[ext]
    writer(objects, path, offset)


def _export_skp(objects, path, offset):
    from .skp import export_skp

    export_skp(objects, path, offset)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name)) or "object"
