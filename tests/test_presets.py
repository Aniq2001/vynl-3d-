"""The community preset file (presets.py): a .ptpreset zip holds data only, and every rule refuses a bad file with a
message naming the rule (a path outside the preset, a file that doesn't belong, a zip bomb, a picture too big, a
pickled array, faces out of range, too many triangles, a long name, a size outside the design's range, an unknown
theme field); a newer file says it needs a newer SketchMapper; each kind goes through write and read unchanged."""
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper import presets as pr

CAT = {
    "designs": {"door_panel": {"category": "Doors",
                               "params": {"width": [0.6, 3.0], "height": [1.8, 3.0], "depth": [0.05, 0.5]},
                               "parts": ["Panel door frame", "Panel door timber", "Panel door handle"]}},
    "categories": ["Buildings", "Doors", "Windows"],
    "theme_fields": {"postterra_theme": "number:1:1", "name": "text", "base": "choice:light|dark",
                     "accent": "colour", "highlight": "colour", "text": "colour", "muted": "colour",
                     "panel": "colour", "backdrop": "colour", "blobs": "colours:4", "builtin": "bool",
                     "preset": "text", "see_through": "number:0:100", "blur": "number:0.5:2",
                     "glass_style": "choice:liquid|frosted|solid", "roundness": "number:0:2",
                     "font_family": "choice:Segoe UI|Arial", "font_size": "number:8:12", "snow": "bool",
                     "lights": "bool", "snow_caps": "bool", "star": "bool"},
}


def _png(w=256, h=256, rgb=(120, 90, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), rgb).save(buf, format="PNG")
    return buf.getvalue()


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


TETRA_V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
TETRA_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)


def _meta(kind, **extra):
    meta = {"format": 1, "id": "", "kind": kind, "name": f"A {kind}", "category": "Doors",
            "description": "Made for the tests.", "author": "Ali", "licence": "CC0-1.0", "app_version": "1.0",
            "created": "2026-12-07", "tags": ["test"]}
    meta.update(extra)
    return meta


def _design():
    meta = _meta("design", design={
        "key": "door_panel", "values": {"width": 0.9, "height": 2.1}, "textured": True,
        "parts": {"Panel door timber": {"mesh": "content/parts/0.npz", "texture": "textures/0.png"},
                  "Panel door frame": {"colour": [235, 235, 230]}}})
    files = {"thumb.png": _png(), "textures/0.png": _png(64, 64),
             "content/parts/0.npz": _npz(v0=TETRA_V, f0=TETRA_F, uv0=TETRA_V[:, :2])}
    return meta, files


def _component(faces=TETRA_F, vertices=TETRA_V):
    model = {"id": 1, "name": "Box", "layer": "0", "source": "", "color": None, "matrix": np.eye(4).tolist(),
             "file": "content/models/model_1.npz",
             "parts": [{"name": "p", "color": None, "image": "content/models/model_1_part0.png"}]}
    building = {"id": 1, "wkt": "POLYGON ((0 0, 4 0, 4 3, 0 3, 0 0))", "base_z": 0.0, "roof_z": 3.0, "top_z": None,
                "name": "", "layer": "0", "solid": None}
    definition = {"name": "Kiosk", "description": "", "glue": "horizontal", "cut_opening": False,
                  "face_camera": False, "shadows_face_sun": True, "attributes": {},
                  "content": {"top_buildings": [1], "top_models": [1], "buildings": [building], "models": [model],
                              "stickers": [], "textures": {}, "groups": []}}
    meta = _meta("component", category="Models", component={
        "definition": "Kiosk", "glue": "horizontal", "cut_opening": False, "size": [4.0, 3.0, 3.0],
        "counts": {"buildings": 1, "models": 1, "triangles": len(faces)}})
    files = {"thumb.png": _png(),
             "content/content.json": json.dumps({"top": "Kiosk", "definitions": [definition]}).encode(),
             "content/models/model_1.npz": _npz(v0=vertices, f0=faces),
             "content/models/model_1_part0.png": _png(32, 32)}
    return meta, files


def _material():
    return (_meta("material", category="Materials", material={"texture": "textures/0.png", "tile": [1.2, 0.8]}),
            {"thumb.png": _png(), "textures/0.png": _png(128, 128)})


THEME = {"postterra_theme": 1, "name": "Mint", "base": "light", "accent": "#11aa88", "highlight": "#22bb99",
         "text": "#102020", "muted": "#506060", "panel": "#f4fffb", "backdrop": "#e0f5ef",
         "blobs": ["#aaffee", "#bbeeff", "#ccffdd", "#ddeeff"], "builtin": False, "preset": "",
         "see_through": 80, "blur": 1.0, "glass_style": "frosted", "roundness": 1.0, "font_family": "Segoe UI",
         "font_size": 9.0, "snow": False, "lights": False, "snow_caps": False, "star": False}


def _theme(**changes):
    data = dict(THEME, **changes)
    return (_meta("theme", category="Themes", theme={"file": "theme.pttheme", "base": "light"}),
            {"thumb.png": _png(), "theme.pttheme": json.dumps(data, indent=2).encode()})


def _raw(meta, files) -> bytes:
    """A zip written without any check (to make bad files)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("preset.json", json.dumps(meta))
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _refused(data, match, unknown_key="error"):
    with pytest.raises(pr.PresetError, match=match) as err:
        pr.read_preset(data, CAT, unknown_key)
    return err.value


@pytest.mark.parametrize("name", ["../x.png", "/abs.png", "C:x.png", "textures/../../x.png"])
def test_rejects_path_outside(name):
    meta, files = _material()
    files[name] = _png(8, 8)
    _refused(_raw(meta, files), "unsafe file name")


def test_rejects_unknown_member():
    meta, files = _material()
    files["run.py"] = b"print('hello')"
    _refused(_raw(meta, files), "not allowed in a preset: run.py")


def test_rejects_zip_bomb():
    meta, files = _material()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("preset.json", json.dumps(meta))
        for name, data in files.items():
            z.writestr(name, data)
        chunk = bytes(1 << 20)
        with z.open("textures/1.png", "w", force_zip64=True) as f:
            for _ in range(pr.MAX_UNPACKED // len(chunk) + 1):
                f.write(chunk)
    data = buf.getvalue()
    assert len(data) < pr.MAX_PACKED  # small to send, huge to unpack
    _refused(data, "unpacks to more than 64 MB")


def test_rejects_too_big_file():
    _refused(b"PK\x03\x04" + bytes(pr.MAX_PACKED), "too big")


def test_rejects_not_a_zip():
    _refused(b"hello", "not a preset file")


def test_rejects_big_picture():
    meta, files = _material()
    files["textures/0.png"] = _png(2049, 10)
    _refused(_raw(meta, files), "larger than 2048 x 2048")


def test_rejects_pickled_npz():
    meta, files = _component()
    buf = io.BytesIO()
    np.savez(buf, v0=TETRA_V, f0=np.array([{"evil": 1}], dtype=object))
    files["content/models/model_1.npz"] = buf.getvalue()
    _refused(_raw(meta, files), "Python objects")


def test_rejects_faces_out_of_range():
    meta, files = _component(faces=np.array([[0, 1, 7]], np.int64))
    _refused(_raw(meta, files), "faces out of range")


def test_rejects_too_many_triangles():
    meta, files = _component(faces=np.zeros((pr.MAX_TRIANGLES + 1, 3), np.int64) + [0, 1, 2])
    _refused(_raw(meta, files), r"too many triangles: 200,001 \(limit 200,000\)")


def test_rejects_long_name():
    meta, files = _material()
    meta["name"] = "x" * 61
    _refused(_raw(meta, files), "name is longer than 60")


def test_rejects_out_of_range_value():
    meta, files = _design()
    meta["design"]["values"]["width"] = 9.0
    _refused(_raw(meta, files), r"width 9.* outside 0.6 \.\. 3")


def test_rejects_theme_unknown_field():
    meta, files = _theme(run_this="rm -rf")
    _refused(_raw(meta, files), "unknown theme field: run_this")


def test_rejects_theme_bad_colour():
    meta, files = _theme(accent="red")
    _refused(_raw(meta, files), "accent")


def test_rejects_missing_file_reference():
    meta, files = _component()
    del files["content/models/model_1_part0.png"]
    _refused(_raw(meta, files), "model_1_part0.png")


def test_rejects_definition_inside_itself():
    meta, files = _component()
    doc = json.loads(files["content/content.json"])
    doc["definitions"][0]["content"]["groups"] = [{"id": 5, "name": "", "definition": "Kiosk", "parent": None,
                                                   "buildings": [], "models": [], "matrix": np.eye(4).tolist(),
                                                   "locked": False, "glue_axis": [0, 0, 1], "ref": True}]
    files["content/content.json"] = json.dumps(doc).encode()
    _refused(_raw(meta, files), "inside itself")


def test_newer_format_is_refused_with_newer_message():
    meta, files = _material()
    meta["format"] = 2
    err = _refused(_raw(meta, files), "Needs a newer SketchMapper")
    assert err.newer


def test_unknown_key_warns_for_jobs_and_errors_for_app():
    meta, files = _design()
    meta["design"]["key"] = "door_from_the_future"
    err = _refused(_raw(meta, files), "Needs a newer SketchMapper")
    assert err.newer
    preset, warnings = pr.read_preset(_raw(meta, files), CAT, unknown_key="warn")
    assert preset.kind == "design" and any("door_from_the_future" in w for w in warnings)


def test_bad_error_is_not_newer():
    meta, files = _material()
    meta["name"] = "x" * 61
    assert not _refused(_raw(meta, files), "longer").newer


@pytest.mark.parametrize("make", [_design, _component, _material, _theme])
def test_round_trip_each_kind(make):
    meta, files = make()
    data = pr.write_preset(meta, files, CAT)
    assert data[:4] == b"PK\x03\x04" and len(data) <= pr.MAX_PACKED
    preset, warnings = pr.read_preset(data, CAT)
    assert warnings == []
    assert preset.meta == meta and preset.kind == meta["kind"] and preset.name == meta["name"]
    assert preset.files == files


def test_write_refuses_a_bad_preset():
    meta, files = _material()
    meta["licence"] = "All rights reserved"
    with pytest.raises(pr.PresetError, match="CC0"):
        pr.write_preset(meta, files, CAT)


def test_rejects_too_many_model_parts_by_name():
    meta, files = _component()
    many = {}
    for i in range(pr.MAX_MODEL_PARTS + 1):
        many[f"v{i}"], many[f"f{i}"] = TETRA_V, TETRA_F[:1]
    files["content/models/model_1.npz"] = _npz(**many)
    _refused(_raw(meta, files), r"too many parts \(limit 2,000\)")


def _layered(fan, layers, width=1):
    """A component preset of *layers* layers of *width* definitions, each holding *fan* copies of every definition
    of the layer below; the bottom one is the Kiosk's model alone (4 triangles, no building)."""
    meta, files = _component()
    doc = json.loads(files["content/content.json"])
    leaf = doc["definitions"][0]
    leaf["content"].update(top_buildings=[], buildings=[])
    defs, below = [leaf], ["Kiosk"]
    for k in range(layers):
        names = [f"L{k}-{j}" for j in range(width)]
        for name in names:
            groups = [{"id": n + 1, "name": "", "definition": inner, "parent": None, "buildings": [], "models": [],
                       "matrix": np.eye(4).tolist(), "locked": False, "glue_axis": [0, 0, 1], "ref": True}
                      for n, inner in enumerate(b for b in below for _ in range(fan))]
            defs.append({"name": name, "description": "", "glue": "none", "cut_opening": False,
                         "face_camera": False, "shadows_face_sun": True, "attributes": {},
                         "content": {"top_buildings": [], "top_models": [], "buildings": [], "models": [],
                                     "stickers": [], "textures": {}, "groups": groups}})
        below = names
    meta["component"]["definition"] = below[0]
    files["content/content.json"] = json.dumps({"top": below[0], "definitions": defs}).encode()
    return meta, files


def test_reference_bomb_is_refused_by_what_it_would_place():
    """30 copies of 30 copies of ... (6 deep) of one small model: a 2 KB file that would place 729 million models
    in 754 million groups.
    Limits count what placing makes, not only what is stored."""
    meta, files = _layered(30, 6)
    data = _raw(meta, files)
    assert len(data) < 10_000
    _refused(data, r"would place too many copies: 1,4\d\d,\d{3},\d{3} \(limit 5,000\)")


def test_many_paths_through_nesting_check_quickly():
    """4 definitions a layer, each holding the 4 of the layer below, 15 layers: 4**15 paths. Checked by each
    definition once, so it is refused at once instead of walking every path."""
    import time

    meta, files = _layered(1, 15, width=4)
    t = time.perf_counter()
    _refused(_raw(meta, files), "would place too many")
    assert time.perf_counter() - t < 1.0


def test_nested_copies_are_counted_as_placed():
    """3 copies of 3 copies of the Kiosk's model: 9 models and 36 triangles placed, and the counts the review job
    shows are those worked out from the file, not the ones it claims."""
    meta, files = _layered(3, 2)
    meta["component"]["counts"] = {"buildings": 0, "models": 1, "triangles": 1}
    preset, _ = pr.read_preset(_raw(meta, files), CAT)
    assert preset.meta["component"]["counts"] == {"buildings": 0, "models": 9, "triangles": 36}


def _damage(how):
    meta, files = _component()
    doc = json.loads(files["content/content.json"])
    c = doc["definitions"][0]["content"]
    ref = {"id": 5, "name": "", "definition": "Kiosk", "parent": None, "buildings": [], "models": [],
           "matrix": np.eye(4).tolist(), "locked": False, "glue_axis": [0, 0, 1], "ref": False}
    if how == "unhashable definition":
        c["groups"] = [dict(ref, ref=True, definition=[])]
    elif how == "group without id":
        c["groups"] = [{k: v for k, v in ref.items() if k != "id"}]
    elif how == "group buildings not a list":
        c["groups"] = [dict(ref, buildings=5)]
    elif how == "group parent not a number":
        c["groups"] = [dict(ref, parent="x")]
    elif how == "group glue axis":
        c["groups"] = [dict(ref, glue_axis=["a"])]
    elif how == "model without id":
        del c["models"][0]["id"]
    elif how == "model name not text":
        c["models"][0]["name"] = 7
    elif how == "broken outline":
        c["buildings"][0]["wkt"] = "POLYGON ((0 0, 4 0, 4"
    elif how == "building name not text":
        c["buildings"][0]["name"] = ["x"]
    files["content/content.json"] = json.dumps(doc).encode()
    return _raw(meta, files)


@pytest.mark.parametrize("how", ["unhashable definition", "group without id", "group buildings not a list",
                                 "group parent not a number", "group glue axis", "model without id",
                                 "model name not text", "broken outline", "building name not text"])
def test_damaged_rows_are_refused_plainly(how):
    """Every field the reader and placing use is checked: a damaged file is a plain refusal (PresetError), never a
    crash later, half-way through placing it."""
    _refused(_damage(how), ".")
