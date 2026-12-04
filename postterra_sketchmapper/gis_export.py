"""Map formats: Google Earth KMZ and Esri File Geodatabase (.gdb). (Scene Layer Packages are in slpk.py.)

* **KMZ**: the whole design as one textured COLLADA model standing on the ground where the Location says, plus
  the building footprints as extruded outlines (a folder, off at first).
* **GDB**: layers ``Footprints`` (polygons at ground level), ``Buildings3D`` (one MultiPatch per building, walls and
  roof), ``Outlines3D`` (roof and base rings and corner edges) and ``Models3D`` (imported models), in the Location's
  projected coordinate system, with name, height, base, roof, area and layer. Written with GDAL (pyogrio), so ArcGIS
  does not need to be installed; MultiPatch surfaces carry no textures.
"""
from __future__ import annotations

import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from . import export as exp
from .geo import GeoFrame


# =========================================================================== KMZ
def export_kmz(objects, buildings, frame: GeoFrame, path, title: str = "Design", ground_z: float = 0.0):
    """*objects*: SceneObjects (local coordinates), *buildings*: for the footprint folder."""
    objects = [o for o in objects if len(np.asarray(o.faces))]
    if not objects:
        raise ValueError("Nothing to export yet.")
    allv = np.vstack([np.asarray(o.vertices, float) for o in objects])
    lo, hi = allv.min(0), allv.max(0)
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, ground_z])
    lon, lat, _h = frame.lonlat([centre])[0]
    heading = frame.north_azimuth(centre[:2])
    size = float(max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 10.0))
    path = Path(path)
    with tempfile.TemporaryDirectory() as tmp:
        models = Path(tmp) / "models"
        models.mkdir()
        # the model in metres around the centre, its base on the ground (Google Earth puts it on the terrain)
        exp._export_dae(objects, models / "model.dae", -centre)
        kml = _kml(title, lon, lat, heading, size, buildings, frame, ground_z)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("doc.kml", kml)  # Google Earth reads the first .kml in the archive
            for f in sorted(models.iterdir()):
                z.write(f, f"models/{f.name}")


def _kml(title, lon, lat, heading, size, buildings, frame, ground_z) -> str:
    t = escape(title)
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<kml xmlns="http://www.opengis.net/kml/2.2">', "<Document>", f"<name>{t}</name>",
           "<open>1</open>",
           f"<LookAt><longitude>{lon:.8f}</longitude><latitude>{lat:.8f}</latitude><altitude>0</altitude>"
           f"<heading>0</heading><tilt>60</tilt><range>{size * 2.5:.1f}</range>"
           "<altitudeMode>relativeToGround</altitudeMode></LookAt>",
           f"<Placemark><name>{t}</name><Model id=\"model\"><altitudeMode>relativeToGround</altitudeMode>",
           f"<Location><longitude>{lon:.9f}</longitude><latitude>{lat:.9f}</latitude><altitude>0</altitude>"
           "</Location>",
           f"<Orientation><heading>{heading:.6f}</heading><tilt>0</tilt><roll>0</roll></Orientation>",
           "<Scale><x>1</x><y>1</y><z>1</z></Scale><Link><href>models/model.dae</href></Link>",
           "</Model></Placemark>"]
    if buildings:
        out += ["<Style id=\"footprint\"><LineStyle><color>ff1c7fd6</color><width>2</width></LineStyle>"
                "<PolyStyle><color>661c7fd6</color></PolyStyle></Style>",
                "<Folder><name>Footprints</name><visibility>0</visibility>"]
        for b in buildings:
            h = float(b.roof_z) - ground_z

            def ring(coords):
                ll = frame.lonlat([[x, y, 0.0] for x, y in np.asarray(coords)[:, :2]])
                return " ".join(f"{p[0]:.9f},{p[1]:.9f},{h:.2f}" for p in ll)

            inner = "".join(f"<innerBoundaryIs><LinearRing><coordinates>{ring(r.coords)}</coordinates>"
                            "</LinearRing></innerBoundaryIs>" for r in b.polygon.interiors)
            name = escape(b.name or f"Building {b.id}")
            out.append(f"<Placemark><name>{name}</name><visibility>0</visibility><styleUrl>#footprint</styleUrl>"
                       f"<description>{float(b.roof_z) - float(b.base_z):.2f} m high</description>"
                       "<Polygon><extrude>1</extrude><altitudeMode>relativeToGround</altitudeMode>"
                       f"<outerBoundaryIs><LinearRing><coordinates>{ring(b.polygon.exterior.coords)}</coordinates>"
                       f"</LinearRing></outerBoundaryIs>{inner}</Polygon></Placemark>")
        out.append("</Folder>")
    out += ["</Document>", "</kml>"]
    return "\n".join(out)


# =========================================================================== File Geodatabase
def _ring_bytes(points) -> bytes:
    pts = np.asarray(points, float)
    if len(pts) and not np.array_equal(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    return struct.pack("<I", len(pts)) + pts.astype("<f8").tobytes()


def multipatch_wkb(triangles) -> bytes:
    """(n, 3, 3) triangles as a GeometryCollection Z holding one PolyhedralSurface Z: GDAL writes this as an Esri
    MultiPatch that ArcGIS reads (a MultiPolygon would not be)."""
    tris = np.asarray(triangles, float).reshape(-1, 3, 3)
    body = b"".join(struct.pack("<BII", 1, 1003, 1) + _ring_bytes(t) for t in tris)
    surface = struct.pack("<BII", 1, 1015, len(tris)) + body
    return struct.pack("<BII", 1, 1007, 1) + surface


def _polygon_z_wkb(rings) -> bytes:
    return struct.pack("<BII", 1, 1003, len(rings)) + b"".join(_ring_bytes(r) for r in rings)


def _multiline_z_wkb(lines) -> bytes:
    parts = b"".join(struct.pack("<BII", 1, 1002, len(ln)) + np.asarray(ln, "<f8").tobytes() for ln in lines)
    return struct.pack("<BII", 1, 1005, len(lines)) + parts


def _looks_like_gdb(path: Path) -> bool:
    return path.is_dir() and (any(path.glob("*.gdbtable")) or (path / "gdb").exists() or not any(path.iterdir()))


def export_gdb(path, frame: GeoFrame, buildings, building_mesh=None, models=(), overwrite: bool = False) -> list:
    """Write the File Geodatabase; returns the names of the layers written."""
    try:
        from pyogrio import raw
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ValueError("File Geodatabase export needs the pyogrio package: run  pip install pyogrio") from e
    path = Path(path)
    if path.suffix.lower() != ".gdb":
        path = path.with_suffix(".gdb")
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path.name} already exists.")
        if not _looks_like_gdb(path):
            raise ValueError(f"{path} is a folder but not a File Geodatabase: choose another name.")
        shutil.rmtree(path)
    buildings = list(buildings)
    models = list(models)
    if not buildings and not models:
        raise ValueError("Nothing to export yet: draw or find some buildings, or import a model.")
    crs = f"EPSG:{frame.epsg}"
    written = []

    def write(layer, geoms, gtype, fields: dict):
        names = list(fields)
        data = [np.asarray(fields[n], dtype=object if isinstance(fields[n][0], str) else float) for n in names]
        raw.write(str(path), np.array(geoms, dtype=object), field_data=data, fields=names, layer=layer,
                  driver="OpenFileGDB", geometry_type=gtype, crs=crs, append=False)
        written.append(layer)

    if buildings:
        names = [b.name or f"Building {b.id}" for b in buildings]
        heights = [float(b.roof_z - b.base_z) for b in buildings]
        bases = [float(frame.projected([[0, 0, b.base_z]])[0, 2]) for b in buildings]
        roofs = [float(frame.projected([[0, 0, b.roof_z]])[0, 2]) for b in buildings]
        common = {"Name": names, "Height": heights, "BaseZ": bases, "RoofZ": roofs,
                  "Area": [float(b.polygon.area) for b in buildings], "Layer": [str(b.layer) for b in buildings]}
        foot = []
        for b, base in zip(buildings, bases):
            rings = [b.polygon.exterior, *b.polygon.interiors]
            foot.append(_polygon_z_wkb([_with_z(frame.projected(_xyz(r, b.base_z)), base) for r in rings]))
        write("Footprints", foot, "Polygon Z", common)
        if building_mesh is not None and len(building_mesh.faces):
            v = frame.projected(building_mesh.vertices)
            solids, keep = [], []
            for i, b in enumerate(buildings):
                f = building_mesh.faces[building_mesh.building_ids == b.id]
                if len(f):
                    solids.append(multipatch_wkb(v[f]))
                    keep.append(i)
            if solids:
                write("Buildings3D", solids, "GeometryCollection Z", {k: [vals[i] for i in keep]
                                                                     for k, vals in common.items()})
        lines = []
        for b in buildings:
            o = exp.outline_3d_lines(b)
            parts = [ring + ring[:1] for ring in o["roof"] + o["base"]] + [list(e) for e in o["edges"]]
            lines.append(_multiline_z_wkb([frame.projected(p) for p in parts]))
        write("Outlines3D", lines, "MultiLineString Z", common)
    if models:
        geoms, names, layers = [], [], []
        for m in models:
            tris = [np.asarray(v, float)[np.asarray(f, np.int64)] for _n, v, f, *_rest in m.world_parts()
                    if len(f)]
            if tris:
                geoms.append(multipatch_wkb(frame.projected(np.vstack(tris).reshape(-1, 3)).reshape(-1, 3, 3)))
                names.append(m.name or f"Model {m.id}")
                layers.append(str(getattr(m, "layer", "0")))
        if geoms:
            write("Models3D", geoms, "GeometryCollection Z", {"Name": names, "Layer": layers})
    return written


def _xyz(ring, z):
    xy = np.asarray(ring.coords)[:, :2]
    return np.column_stack([xy, np.full(len(xy), float(z))])


def _with_z(points, z):
    p = np.asarray(points, float).copy()
    p[:, 2] = z
    return p
