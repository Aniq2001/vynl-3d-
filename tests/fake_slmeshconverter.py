"""A stand-in for Skyline's SLMeshConverter.exe (TerraExplorer Pro) in the 3DML tests.

Same command line (``-cmd convert -in <in> -out <out> -f 3dml | i3s [-m 2]``), the same kind of output lines
(``$$PM__ {json} __$$`` messages, ``[=====] 50.00%`` progress), and for our files the same results as Skyline's:

* 3D Tiles in (tileset.json + b3dm), a "3DML" out. Here that is an SQLite stand-in holding the triangles in
  longitude / latitude and heights above sea level (Skyline's real 3DML codes its meshes; this is NOT that). Like
  Skyline's converter it turns glTF's y-up AFTER a child tile's own transform (so only a root transform places tiles
  right), takes the EGM96 geoid off the heights, and drops vertex colours and plain material colours (only pictures
  are kept).
* A 3DML in, a scene layer package (.slpk) out: EPSG 4326 + 5773 (longitude, latitude, metres above sea level).

The tile sums here are pyproj's (EPSG 4978 -> 4979), apart from the app's own, so a wrong transform shows.
Environment: FAKE_SLMC_SAY=expired (the licence message, then the crash exit code Skyline gives),
FAKE_SLMC_SAY=fail (an error message, exit 1), FAKE_SLMC_SLEEP=<seconds> (wait first: for stopping it).
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

STAND_IN = "PostTerra test stand-in 3DML"
WGS84_EGM96 = ('COMPD_CS["WGS 84 + EGM96 height",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
               '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]],'
               'VERT_CS["EGM96 height",VERT_DATUM["EGM96 geoid",2005],UNIT["metre",1],AUTHORITY["EPSG","5773"]]]')


def say(kind: int, message: str, *params) -> None:
    record = {"MachineName": "TEST", "MsgTime": "2026-12-10T00:00:00Z", "TileName": "", "Type": kind,
              "Message": message, "Params": list(params)}
    print("$$PM__ " + json.dumps(record) + " __$$", flush=True)


def args() -> dict:
    a = sys.argv[1:]
    out = {}
    for i in range(0, len(a) - 1, 2):
        out[a[i].lstrip("-").lower()] = a[i + 1]
    return out


def read_b3dm(data: bytes):
    """(positions (N, 3) glTF y-up, uv (N, 2) or None, picture bytes or None, has_colour_0) of a one-primitive b3dm."""
    assert data[:4] == b"b3dm", "not a b3dm"
    _version, _length, ft_json, ft_bin, bt_json, bt_bin = struct.unpack("<6I", data[4:28])
    glb = data[28 + ft_json + ft_bin + bt_json + bt_bin:]
    assert glb[:4] == b"glTF"
    json_len = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20:20 + json_len])
    bin_at = 20 + json_len
    bin_len = struct.unpack("<I", glb[bin_at:bin_at + 4])[0]
    blob = glb[bin_at + 8:bin_at + 8 + bin_len]

    def view(i):
        v = doc["bufferViews"][i]
        return blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]

    def accessor(i, width):
        a = doc["accessors"][i]
        return np.frombuffer(view(a["bufferView"]), "<f4").reshape(a["count"], width).astype(float)

    prim = doc["meshes"][0]["primitives"][0]
    pos = accessor(prim["attributes"]["POSITION"], 3)
    uv = accessor(prim["attributes"]["TEXCOORD_0"], 2) if "TEXCOORD_0" in prim["attributes"] else None
    picture = None
    tex = doc["materials"][prim["material"]]["pbrMetallicRoughness"].get("baseColorTexture")
    if tex is not None:
        picture = view(doc["images"][doc["textures"][tex["index"]]["source"]]["bufferView"])
    return pos, uv, picture, "COLOR_0" in prim["attributes"]


def tiles_to_3dml(tileset: Path, out: Path) -> None:
    import pyproj

    from postterra_sketchmapper.skyline3dml import geoid_height

    doc = json.loads(tileset.read_text(encoding="utf-8"))
    root = doc["root"]
    R = np.array(root.get("transform", np.eye(4).reshape(-1).tolist()), float).reshape(4, 4).T
    to_geo = pyproj.Transformer.from_crs(4978, 4979, always_xy=True)
    if out.exists():
        out.unlink()
    db = sqlite3.connect(out)
    db.execute("CREATE TABLE ThreeDML_Projects(Id INTEGER PRIMARY KEY, Name TEXT, Description TEXT, WKTFull TEXT)")
    db.execute("CREATE TABLE Fake_Mesh(Id INTEGER PRIMARY KEY, Points BLOB, Uv BLOB, Picture BLOB)")
    db.execute("INSERT INTO ThreeDML_Projects VALUES (1, ?, ?, ?)",
               (out.name, f'"Creator" : "{STAND_IN}"', WGS84_EGM96))
    children = root.get("children", [])
    for k, child in enumerate(children):
        pos, uv, picture, _colours = read_b3dm((tileset.parent / child["content"]["uri"]).read_bytes())
        T = np.array(child.get("transform", np.eye(4).reshape(-1).tolist()), float).reshape(4, 4).T
        p = (T @ np.column_stack([pos, np.ones(len(pos))]).T).T[:, :3]  # the tile's own transform first...
        p = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])  # ...then y-up to z-up (Skyline's order)
        ecef = (R @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]
        lon, lat, h = to_geo.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2])
        H = np.asarray(h) - geoid_height(np.asarray(lat), np.asarray(lon))
        pts = np.column_stack([lon, lat, H]).astype("<f8")
        db.execute("INSERT INTO Fake_Mesh VALUES (?, ?, ?, ?)",
                   (k, pts.tobytes(), None if uv is None else uv.astype("<f8").tobytes(), picture))
        print(f"[{'=' * (k + 1)}] {100.0 * (k + 1) / max(len(children), 1):.2f}%", flush=True)
    db.commit()
    db.close()
    say(1, "Done")


def dml_to_slpk(dml: Path, out: Path) -> None:
    from PIL import Image

    from postterra_sketchmapper import slpk
    from postterra_sketchmapper.export import SceneObject
    from postterra_sketchmapper.geo import GeoFrame, Location

    try:
        db = sqlite3.connect(dml.as_uri() + "?mode=ro", uri=True)
        made = db.execute("SELECT Description FROM ThreeDML_Projects").fetchone()[0]
        rows = db.execute("SELECT Points, Uv, Picture FROM Fake_Mesh ORDER BY Id").fetchall()
    except sqlite3.Error:
        say(4, "Failed to open input file '{0}'", str(dml))
        sys.exit(2)
    if STAND_IN not in made:  # a real Skyline 3DML: this stand-in can't read its coded meshes
        say(4, "The test stand-in reads only its own files")
        sys.exit(3)
    meshes = []
    for points, uv, picture in rows:
        p = np.frombuffer(points, "<f8").reshape(-1, 3)
        t = None if uv is None else np.frombuffer(uv, "<f8").reshape(-1, 2)
        img = None if picture is None else np.asarray(Image.open(io.BytesIO(picture)).convert("RGBA"))
        meshes.append((p, t, img))
    allp = np.vstack([m[0] for m in meshes])
    mid = (allp.min(0) + allp.max(0)) / 2
    frame = GeoFrame(Location(lat=float(mid[1]), lon=float(mid[0]), elevation=0.0), ground_z=0.0)
    objects = []
    for k, (p, t, img) in enumerate(meshes):
        local = frame.to_local(p)
        faces = np.arange(len(p)).reshape(-1, 3)
        uv = None if t is None else np.column_stack([t[:, 0], 1.0 - t[:, 1]])  # glTF counts v from the top
        objects.append(SceneObject(f"tile{k}", local, faces, uv=uv, image=img))
    slpk.export_slpk(objects, frame, out, dml.stem)
    say(1, "Done")


def main() -> int:
    wait = float(os.environ.get("FAKE_SLMC_SLEEP", "0") or 0)
    if wait:
        time.sleep(wait)
    said = os.environ.get("FAKE_SLMC_SAY", "")
    if said == "expired":
        say(4, "License is not valid. error: '{0}'", "License expired\r\nError Code: 8814-400-0-9049")
        return -1073740940  # Skyline's converter crashes after saying it (0xC0000374 as a signed number)
    if said == "fail":
        say(4, "Failed to read tileset '{0}'", "bad tile")
        return 1
    a = args()
    if a.get("cmd") != "convert" or "in" not in a or "out" not in a:
        say(4, "Error: cmd  line")
        return 1
    src, out, kind = Path(a["in"]), Path(a["out"]), a.get("f", "").lower()
    if kind == "3dml":
        tiles_to_3dml(src, out)
    elif kind == "i3s" and a.get("m") == "2":
        dml_to_slpk(src, out)
    else:
        say(4, "Unknown output format '{0}'", kind)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
