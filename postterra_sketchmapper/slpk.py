"""Esri Scene Layer Package (.slpk): the design as an I3S 1.8 "3D Object" scene layer in WGS84.

ArcGIS Pro, ArcGIS Earth, ArcGIS Online and the ArcGIS Maps SDKs open it. Layout of the package (a zip whose
entries are *stored*, each JSON and geometry entry gzipped on its own):

    metadata.json                      what is in the package
    3dSceneLayer.json.gz               the layer: fields, materials, how geometry is laid out
    nodepages/0.json.gz                the node tree: a root and one node per surface (one material each)
    nodes/<n>/geometries/0.bin.gz      triangles: positions (degrees/metres from the node centre), normals, uv, colour
    nodes/<n>/textures/0.png|0.jpg     the node's picture, if it has one
    nodes/<n>/attributes/f_0/0.bin.gz  OBJECTID, f_1: Name
"""
from __future__ import annotations

import gzip
import io
import json
import math
import struct
import uuid
import zipfile
from pathlib import Path

import numpy as np

from .geo import GeoFrame

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def _ecef(lon, lat, h):
    lo, la = math.radians(lon), math.radians(lat)
    n = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(la) ** 2)
    return np.array([(n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
                     (n * (1 - WGS84_E2) + h) * math.sin(la)])


def _enu_quaternion(lon, lat):
    """Quaternion (x, y, z, w) turning east/north/up at (lon, lat) into the Earth-centred (ECEF) axes."""
    lo, la = math.radians(lon), math.radians(lat)
    e = np.array([-math.sin(lo), math.cos(lo), 0.0])
    n = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    u = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    m = np.column_stack([e, n, u])
    tr = m.trace()
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return [x, y, z, w]


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


def _json_gz(obj) -> bytes:
    return _gz(json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def _rgba(o):
    from .export import base_rgba

    r, g, b, a = base_rgba(o) if o.image is None or o.uv is None else (*(o.color or (255, 255, 255)), 255)
    return [r / 255.0, g / 255.0, b / 255.0, float(o.opacity) * (a / 255.0 if a < 255 else 1.0)]


def _encode_texture(image) -> tuple[bytes, str]:
    from PIL import Image

    img = np.ascontiguousarray(np.asarray(image, np.uint8))
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=2)
    buf = io.BytesIO()
    if img.shape[2] == 4 and img[..., 3].min() < 255:
        Image.fromarray(img, "RGBA").save(buf, "PNG")
        return buf.getvalue(), "png"
    Image.fromarray(img[..., :3], "RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue(), "jpg"


def _geometry_buffer(lonlat, centre, normals, uv, colour, feature_id) -> bytes:
    """Non-indexed triangles: header (vertexCount, featureCount), position, normal, uv0, color, featureId,
    faceRange."""
    n = len(lonlat)
    pos = (lonlat - centre).astype("<f4")
    out = [struct.pack("<II", n, 1), pos.tobytes(), normals.astype("<f4").tobytes(), uv.astype("<f4").tobytes(),
           np.tile(np.asarray(colour, np.uint8), (n, 1)).tobytes(),
           struct.pack("<Q", feature_id), struct.pack("<II", 0, n // 3 - 1)]
    return b"".join(out)


def _flat_normals(tri: np.ndarray) -> np.ndarray:
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(length > 1e-12, nrm / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])
    return np.repeat(nrm, 3, axis=0)


def export_slpk(objects, frame: GeoFrame, path, title: str = "Design"):
    objects = [o for o in objects if len(np.asarray(o.faces))]
    if not objects:
        raise ValueError("Nothing to export yet.")
    allv = np.vstack([np.asarray(o.vertices, float) for o in objects])
    lo, hi = allv.min(0), allv.max(0)
    mid = (lo + hi) / 2
    turn = math.radians(frame.north_azimuth(mid[:2]))  # the drawing's axes against east/north
    rot = np.array([[math.cos(turn), math.sin(turn), 0], [-math.sin(turn), math.cos(turn), 0], [0, 0, 1]])
    corners = frame.lonlat(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                     for z in (lo[2], hi[2])]))
    extent = [float(corners[:, 0].min()), float(corners[:, 1].min()),
              float(corners[:, 0].max()), float(corners[:, 1].max())]

    materials, texture_sets, nodes, entries = [], {}, [], {}

    def obb(points_local):
        p_lo, p_hi = points_local.min(0), points_local.max(0)
        c_local = (p_lo + p_hi) / 2
        c = frame.lonlat([c_local])[0]
        half = np.maximum((p_hi - p_lo) / 2 * 1.02, 0.05)  # metres, along east/north/up (near enough)
        half_enu = np.abs(rot) @ half
        return {"center": [float(c[0]), float(c[1]), float(c[2])], "halfSize": [float(h) for h in half_enu],
                "quaternion": [float(q) for q in _enu_quaternion(c[0], c[1])]}, c

    root_obb, _ = obb(allv)
    nodes.append({"index": 0, "lodThreshold": 0.0, "obb": root_obb, "children": []})
    names = []
    for i, o in enumerate(objects, start=1):
        v = np.asarray(o.vertices, float)
        f = np.asarray(o.faces, np.int64).reshape(-1, 3)
        tri_local = v[f].reshape(-1, 3)
        node_obb, centre = obb(tri_local)
        lonlat = frame.lonlat(tri_local)
        normals = _flat_normals(v[f]) @ rot.T
        textured = o.uv is not None and o.image is not None
        uv = (np.asarray(o.uv, float)[f].reshape(-1, 2) if textured else np.zeros((len(tri_local), 2)))
        uv = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])  # I3S counts v from the top of the picture
        mat = {"doubleSided": True, "cullFace": "none",
               "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
        if textured:
            data, fmt = _encode_texture(o.image)
            if fmt not in texture_sets:
                texture_sets[fmt] = len(texture_sets)
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"textureSetDefinitionId": texture_sets[fmt]}
            mat["alphaMode"] = "mask" if fmt == "png" else "opaque"
            if fmt == "png":
                mat["alphaCutoff"] = 0.1
            entries[f"nodes/{i}/textures/0.{fmt}"] = data
        else:
            rgba = _rgba(o)
            mat["pbrMetallicRoughness"]["baseColorFactor"] = rgba
            mat["alphaMode"] = "blend" if rgba[3] < 1.0 else "opaque"
        if float(o.opacity) < 1.0:
            mat["alphaMode"] = "blend"
        materials.append(mat)
        entries[f"nodes/{i}/geometries/0.bin.gz"] = _gz(_geometry_buffer(lonlat, centre, normals, uv,
                                                                        (255, 255, 255, 255), i))
        name = str(o.name or f"Surface {i}")
        names.append(name)
        entries[f"nodes/{i}/attributes/f_0/0.bin.gz"] = _gz(struct.pack("<II", 1, i))
        text = name.encode("utf-8") + b"\x00"
        entries[f"nodes/{i}/attributes/f_1/0.bin.gz"] = _gz(struct.pack("<III", 1, len(text), len(text)) + text)
        size = float(np.linalg.norm(np.asarray(node_obb["halfSize"])) * 2)
        nodes.append({"index": i, "parentIndex": 0, "lodThreshold": max(size, 1.0) ** 2 * 1000.0,
                      "obb": node_obb, "children": [],
                      "mesh": {"material": {"definition": i - 1, "resource": i,
                                            "texelCountHint": int(np.asarray(o.image).shape[0]
                                                                  * np.asarray(o.image).shape[1]) if textured else 0},
                               "geometry": {"definition": 0, "resource": i, "vertexCount": int(len(tri_local)),
                                            "featureCount": 1},
                               "attribute": {"resource": i}}})
        nodes[0]["children"].append(i)

    layer = _layer_json(title, extent, materials, texture_sets)
    entries["3dSceneLayer.json.gz"] = _json_gz(layer)
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    entries["statistics/f_0/0.json.gz"] = _json_gz({"stats": {"totalValuesCount": len(names), "min": 1,
                                                               "max": len(names), "count": len(names)}})
    entries["statistics/f_1/0.json.gz"] = _json_gz({"stats": {
        "totalValuesCount": len(names),
        "mostFrequentValues": [{"value": k, "count": c} for k, c in sorted(counts.items(), key=lambda kv: -kv[1])]}})
    per_page = 64
    for p in range(0, len(nodes), per_page):
        entries[f"nodepages/{p // per_page}.json.gz"] = _json_gz({"nodes": nodes[p:p + per_page]})
    metadata = {"folderPattern": "basic", "archiveCompressionType": "Store", "resourceCompressionType": "GZIP",
                "I3SVersion": "1.8", "nodeCount": len(nodes)}
    path = Path(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("metadata.json", json.dumps(metadata))
        for name in sorted(entries):
            z.writestr(name, entries[name])
    return len(nodes)


def _layer_json(title, extent, materials, texture_sets) -> dict:
    formats = sorted(texture_sets, key=texture_sets.get)
    return {
        "id": 0,
        "version": "{" + str(uuid.uuid4()).upper() + "}",
        "name": title,
        "alias": title,
        "layerType": "3DObject",
        "description": "Made with PostTerra SketchMapper",
        "capabilities": ["View", "Query"],
        "spatialReference": {"wkid": 4326, "latestWkid": 4326, "vcsWkid": 5773, "latestVcsWkid": 5773},
        "heightModelInfo": {"heightModel": "gravity_related_height", "vertCRS": "EGM96_Geoid",
                            "heightUnit": "meter"},
        "ZFactor": 1.0,
        "disablePopup": False,
        "cachedDrawingInfo": {"color": False},
        "store": {
            "id": "{" + str(uuid.uuid4()).upper() + "}",
            "profile": "meshpyramids",
            "version": "1.8",
            "resourcePattern": ["3dNodeIndexDocument", "Attributes", "SharedResource", "Geometry"],
            "rootNode": "./nodes/root",
            "extent": extent,
            "indexCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "vertexCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "normalReferenceFrame": "east-north-up",
            "nidEncoding": "application/vnd.esri.i3s.json+gzip; version=1.6",
            "featureEncoding": "application/vnd.esri.i3s.json+gzip; version=1.6",
            "geometryEncoding": "application/octet-stream; version=1.6",
            "attributeEncoding": "application/octet-stream; version=1.6",
            "textureEncoding": ["image/" + ("jpeg" if f == "jpg" else f) for f in formats] or ["image/jpeg"],
            "lodType": "MeshPyramid",
            "lodModel": "node-switching",
            "defaultGeometrySchema": {
                "geometryType": "triangles",
                "header": [{"property": "vertexCount", "type": "UInt32"},
                           {"property": "featureCount", "type": "UInt32"}],
                "topology": "PerAttributeArray",
                "ordering": ["position", "normal", "uv0", "color"],
                "vertexAttributes": {"position": {"valueType": "Float32", "valuesPerElement": 3},
                                     "normal": {"valueType": "Float32", "valuesPerElement": 3},
                                     "uv0": {"valueType": "Float32", "valuesPerElement": 2},
                                     "color": {"valueType": "UInt8", "valuesPerElement": 4}},
                "featureAttributeOrder": ["id", "faceRange"],
                "featureAttributes": {"id": {"valueType": "UInt64", "valuesPerElement": 1},
                                      "faceRange": {"valueType": "UInt32", "valuesPerElement": 2}},
            },
        },
        "nodePages": {"nodesPerPage": 64, "lodSelectionMetricType": "maxScreenThresholdSQ"},
        "materialDefinitions": materials,
        "textureSetDefinitions": [{"formats": [{"name": "0", "format": f}]} for f in formats],
        "geometryDefinitions": [{"topology": "triangle", "geometryBuffers": [{
            "offset": 8,
            "position": {"type": "Float32", "component": 3},
            "normal": {"type": "Float32", "component": 3},
            "uv0": {"type": "Float32", "component": 2},
            "color": {"type": "UInt8", "component": 4},
            "featureId": {"type": "UInt64", "component": 1, "binding": "per-feature"},
            "faceRange": {"type": "UInt32", "component": 2, "binding": "per-feature"},
        }]}],
        "fields": [{"name": "OBJECTID", "type": "esriFieldTypeOID", "alias": "OBJECTID"},
                   {"name": "Name", "type": "esriFieldTypeString", "alias": "Name"}],
        "statisticsInfo": [{"key": "f_0", "name": "OBJECTID", "href": "./statistics/f_0/0"},
                           {"key": "f_1", "name": "Name", "href": "./statistics/f_1/0"}],
        "attributeStorageInfo": [
            {"key": "f_0", "name": "OBJECTID", "header": [{"property": "count", "valueType": "UInt32"}],
             "ordering": ["attributeValues"], "attributeValues": {"valueType": "Oid32", "valuesPerElement": 1}},
            {"key": "f_1", "name": "Name",
             "header": [{"property": "count", "valueType": "UInt32"},
                        {"property": "attributeValuesByteCount", "valueType": "UInt32"}],
             "ordering": ["attributeByteCounts", "attributeValues"],
             "attributeByteCounts": {"valueType": "UInt32", "valuesPerElement": 1},
             "attributeValues": {"valueType": "String", "encoding": "UTF-8", "valuesPerElement": 1}},
        ],
    }
