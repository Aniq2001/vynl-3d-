"""The 3D Warehouse's data side (warehouse.py): Poly Haven's list and downloads (checked, kept), searching, model
files (glTF, zip, KMZ), My warehouse, files brought in, the Downloads folder, and placing a model as a component in
ONE undo step. Fake fetchers only: no internet."""
import hashlib
import io
import json
import os
import time
import zipfile

import numpy as np
import pytest
import trimesh
from PIL import Image

from postterra_sketchmapper import preset_use as pu
from postterra_sketchmapper import presets as pr
from postterra_sketchmapper import warehouse as wh
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project

DL = "https://dl.polyhaven.org/file/ph-assets/Models"
THUMB = "https://cdn.polyhaven.com/asset_img/thumbs/{}.png?width=256&height=256&format=webp&v=abc123"


# ---------------------------------------------------------------- fakes shaped like Poly Haven's real answers
def ph_asset(name, cats, tags, polycount=5000, dims=(848.4, 765.8, 1065.1), downloads=100, author="Kirill"):
    return {"name": name, "type": 2, "categories": cats, "tags": tags, "authors": {author: "All"},
            "polycount": polycount, "dimensions": list(dims), "download_count": downloads,
            "category": "Furniture/Seating/Chairs", "description": f"Free (CC0) {name.lower()}.",
            "thumbnail_url": THUMB.format(name.replace(" ", "_")), "files_hash": "x", "max_resolution": [4096, 4096]}


LIST = {
    "ArmChair_01": ph_asset("Arm Chair 01", ["furniture", "seating", "collection: the_shed"], ["chair", "wood"],
                            downloads=33578),
    "potted_plant_02": ph_asset("Potted Plant 02", ["plants", "decorative"], ["plant", "pot", "green"],
                                dims=(400, 400, 900), downloads=9000),
    "huge_tree": ph_asset("Huge Tree", ["nature", "trees"], ["tree"], polycount=wh.MAX_TRIANGLES + 1),
    "../evil": ph_asset("Evil", ["props"], []),
    "lamp_tall": ph_asset("Tall Lamp", ["lighting"], ["lamp", "chairside"], downloads=50),
}


def box_gltf(extents=(1.0, 2.0, 3.0), colour=(200, 40, 40)) -> dict:
    """A textured box as glTF files (name -> bytes), Y up as glTF is."""
    m = trimesh.creation.box(extents=extents)
    uv = np.tile([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], (2, 1))[: len(m.vertices)]
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (8, 8), colour))
    return trimesh.Scene(m).export(file_type="gltf")


def files_answer(pid, files: dict, res=("1k", "2k")) -> dict:
    """Poly Haven's /files/<id> answer for glTF files *files* (main .gltf + includes), as at each resolution."""
    main = next(n for n in files if n.endswith(".gltf"))

    def entry(res_key):
        inc = {n: {"url": f"{DL}/gltf/{res_key}/{pid}/{n}", "size": len(b), "md5": hashlib.md5(b).hexdigest()}
               for n, b in files.items() if n != main}
        data = files[main]
        return {"gltf": {"url": f"{DL}/gltf/{res_key}/{pid}/{pid}_{res_key}.gltf", "size": len(data),
                         "md5": hashlib.md5(data).hexdigest(), "include": inc}}

    return {"gltf": {r: entry(r) for r in res}, "blend": {}}


def pages_for(pid, files, res="1k") -> dict:
    """The fake web: the files answer and each file's bytes."""
    ans = files_answer(pid, files)
    main = next(n for n in files if n.endswith(".gltf"))
    pages = {wh.ph_files_url(pid): json.dumps(ans).encode()}
    g = ans["gltf"][res]["gltf"]
    pages[g["url"]] = files[main]
    for n, f in g["include"].items():
        pages[f["url"]] = files[n]
    return pages


class FakeFetcher:
    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.offline = False
        self.gets = []

    def get(self, url, done):
        self.gets.append(url)
        done(None if self.offline else self.pages.get(url), self.offline)


def png(colour=(10, 120, 200), side=16) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (side, side), colour).save(buf, format="PNG")
    return buf.getvalue()


def warehouse(tmp_path, pages=None, clock=None, library=None):
    f = FakeFetcher(pages)
    clock = clock if clock is not None else [1_000_000.0]
    return wh.Warehouse(tmp_path / "wh", f, library=library, now=lambda: clock[0]), f, clock


def part_box(size=(1.0, 2.0, 3.0)) -> list:
    m = trimesh.creation.box(extents=size)
    m.apply_translation([0, 0, size[2] / 2])
    return [MeshPart(vertices=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64), uv=None,
                     image=None, color=(120, 90, 60), name="box")]


# ---------------------------------------------------------------- Poly Haven's list
def test_poly_haven_list_is_read_with_sizes_pictures_and_credits():
    items = {it.ident: it for it in wh.parse_polyhaven(json.dumps(LIST).encode())}
    assert set(items) == {"ArmChair_01", "potted_plant_02", "lamp_tall"}  # too heavy and odd ids left out
    a = items["ArmChair_01"]
    assert a.key == "polyhaven:ArmChair_01" and a.source == "polyhaven" and a.name == "Arm Chair 01"
    assert a.size_m == pytest.approx((0.848, 0.766, 1.065), abs=1e-3)  # millimetres -> metres
    assert a.author == "Kirill" and a.licence == "CC0" and a.page == "https://polyhaven.com/a/ArmChair_01"
    assert "collection: the_shed" not in a.tags and {"furniture", "seating", "chair"} <= set(a.tags)
    assert a.category == "Furniture › Seating › Chairs" and a.popularity == 33578 and a.triangles == 5000
    assert a.thumb_url.startswith("https://cdn.polyhaven.com/asset_img/thumbs/Arm_Chair_01.png?width=256&height=256")
    assert "format=" not in a.thumb_url and "v=abc123" in a.thumb_url  # PNG, not WebP; the version kept
    assert a.credit == "Poly Haven by Kirill (CC0)"


@pytest.mark.parametrize("data", [b"", b"not json", b"[1, 2]", json.dumps({"x": "y"}).encode()])
def test_an_odd_list_gives_no_models(data):
    assert wh.parse_polyhaven(data) == []


def test_only_poly_havens_own_pictures_are_fetched():
    assert wh.ph_thumb("http://cdn.polyhaven.com/a.png") == ""
    assert wh.ph_thumb("https://cdn.polyhaven.com.evil.example/a.png") == ""
    assert wh.ph_thumb("https://user@cdn.polyhaven.com/a.png") == ""
    assert wh.ph_thumb("https://cdn.polyhaven.com/a.png?format=webp", 64).endswith("a.png?width=64&height=64")


def test_the_list_is_fetched_once_a_day_and_kept_for_offline(tmp_path):
    w, f, clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode()})
    got = []
    w.refresh_polyhaven(lambda items, status: got.append((len(items), status)))
    w.refresh_polyhaven(lambda items, status: got.append((len(items), status)))
    assert got == [(3, "ok"), (3, "cached")] and f.gets == [wh.PH_LIST]
    clock[0] += wh.LIST_AGE + 1
    f.offline = True
    w.refresh_polyhaven(lambda items, status: got.append((len(items), status)))
    assert got[-1] == (3, "offline")  # the kept list still shows
    w2, _f2, _c = warehouse(tmp_path)  # a new start reads the kept list
    assert len(w2.polyhaven_items()) == 3
    f.offline = False
    w.refresh_polyhaven(lambda items, status: got.append((len(items), status)), force=True)
    assert got[-1] == (3, "ok") and len(f.gets) == 3


def test_a_failed_first_fetch_says_so(tmp_path):
    w, f, _clock = warehouse(tmp_path)
    got = []
    w.refresh_polyhaven(lambda items, status: got.append((items, status)))
    assert got == [([], "failed")]


# ---------------------------------------------------------------- downloading a model
def test_the_download_plan_takes_1k_and_checks_every_file():
    files = box_gltf()
    plan = wh.ph_plan(json.dumps(files_answer("Box_01", files)).encode())
    assert plan[0].rel == "Box_01_1k.gltf" and "/1k/" in plan[0].url
    assert {d.rel for d in plan[1:]} == {n for n in files if not n.endswith(".gltf")}
    only_4k = files_answer("Box_01", files, res=("8k", "4k"))
    assert "/4k/" in wh.ph_plan(json.dumps(only_4k).encode())[0].url  # the smallest there is


@pytest.mark.parametrize("change", ["dotdot", "absolute", "http", "host", "md5", "big", "backslash", "none"])
def test_a_bad_file_list_is_refused(change):
    ans = files_answer("Box_01", box_gltf())
    g = ans["gltf"]["1k"]["gltf"]
    inc = g["include"]
    first = next(iter(inc))
    if change == "dotdot":
        inc["../../x.bin"] = inc.pop(first)
    elif change == "absolute":
        inc["/etc/x.bin"] = inc.pop(first)
    elif change == "backslash":
        inc["a\\..\\x.bin"] = inc.pop(first)
    elif change == "http":
        inc[first]["url"] = inc[first]["url"].replace("https://", "http://")
    elif change == "host":
        inc[first]["url"] = "https://example.com/x.bin"
    elif change == "md5":
        inc[first]["md5"] = "nope"
    elif change == "big":
        inc[first]["size"] = wh.MAX_DOWNLOAD
    elif change == "none":
        ans = {"blend": {}}
    with pytest.raises(ValueError):
        wh.ph_plan(json.dumps(ans).encode())


def test_a_model_downloads_once_checked_and_then_works_offline(tmp_path):
    files = box_gltf()
    w, f, _clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode(), **pages_for("ArmChair_01", files)})
    w.refresh_polyhaven(lambda *_: None)
    item = next(it for it in w.polyhaven_items() if it.ident == "ArmChair_01")
    assert w.downloaded(item) is None
    got = []
    w.fetch(item, lambda path, status: got.append((path, status)))
    path, status = got[0]
    assert status == "ok" and path.name == "ArmChair_01_1k.gltf" and path.is_file()
    assert json.loads((path.parent / "done.json").read_text())["licence"] == "CC0"
    asked = len(f.gets)
    f.offline = True
    w.fetch(item, lambda p, s: got.append((p, s)))
    assert got[-1] == (path, "ok") and len(f.gets) == asked  # no internet needed now
    parts, size = wh.model_parts(path)
    assert size == pytest.approx((1.0, 3.0, 2.0), abs=1e-6)  # glTF's Y up became Z up
    assert parts[0].image is not None  # its picture came along
    assert w.remove(item) and w.downloaded(item) is None


def test_a_file_that_changed_on_the_way_is_not_kept(tmp_path):
    files = box_gltf()
    pages = pages_for("ArmChair_01", files)
    bad = next(u for u in pages if u.endswith(".bin"))
    pages[bad] = b"tampered"
    w, _f, _clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode(), **pages})
    w.refresh_polyhaven(lambda *_: None)
    item = next(it for it in w.polyhaven_items() if it.ident == "ArmChair_01")
    got = []
    w.fetch(item, lambda path, status: got.append((path, status)))
    assert got[0][0] is None and "check sum" in got[0][1]
    assert w.downloaded(item) is None and not (tmp_path / "wh" / "polyhaven" / "ArmChair_01").exists()


def test_no_internet_while_downloading_says_offline(tmp_path):
    w, f, _clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode()})
    w.refresh_polyhaven(lambda *_: None)
    f.offline = True
    got = []
    w.fetch(w.polyhaven_items()[0], lambda path, status: got.append((path, status)))
    assert got == [(None, "offline")]


def test_pictures_are_fetched_once_and_kept(tmp_path):
    w, f, _clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode()})
    w.refresh_polyhaven(lambda *_: None)
    item = w.polyhaven_items()[0]
    f.pages[item.thumb_url] = png()
    got = []
    w.thumb(item, got.append)
    w.thumb(item, got.append)
    assert got == [png(), png()] and f.gets.count(item.thumb_url) == 1


# ---------------------------------------------------------------- searching
def test_search_matches_every_word_name_first():
    items = wh.parse_polyhaven(json.dumps(LIST).encode())
    names = [it.name for it in wh.search(items, "chairs")]  # plural finds the singular
    assert names[0] == "Arm Chair 01" and "Tall Lamp" in names  # name match before a tag match ("chairside")
    assert [it.name for it in wh.search(items, "green pot")] == ["Potted Plant 02"]
    assert wh.search(items, "chair sofa") == []  # every word must match
    assert [it.name for it in wh.search(items, "")][:2] == ["Arm Chair 01", "Potted Plant 02"]  # popular first
    assert wh.search(items, "chair", sources=("mine",)) == []


# ---------------------------------------------------------------- model files
def dae_box(size=(1.0, 1.0, 1.0), unit=1.0) -> str:
    sx, sy, sz = size
    v = [(x, y, z) for z in (0, sz) for y in (0, sy) for x in (0, sx)]
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
         (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    pos = " ".join(f"{c:g}" for p in v for c in p)
    tri = " ".join(str(i) for t in f for i in t)
    return ('<?xml version="1.0" encoding="utf-8"?>\n'
            '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
            f'<asset><unit name="u" meter="{unit}"/><up_axis>Z_UP</up_axis></asset>'
            '<library_geometries><geometry id="g"><mesh>'
            f'<source id="p"><float_array id="pa" count="24">{pos}</float_array><technique_common>'
            '<accessor source="#pa" count="8" stride="3"><param name="X" type="float"/>'
            '<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>'
            '<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>'
            f'<triangles count="12"><input semantic="VERTEX" source="#v" offset="0"/><p>{tri}</p></triangles>'
            '</mesh></geometry></library_geometries>'
            '<library_visual_scenes><visual_scene id="s"><node id="n"><instance_geometry url="#g"/></node>'
            '</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>')


def glb_bytes(extents=(1.0, 2.0, 3.0)) -> bytes:
    return trimesh.Scene(trimesh.creation.box(extents=extents)).export(file_type="glb")


def test_a_zip_with_a_glb_inside_is_read(tmp_path):
    p = tmp_path / "bench.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("readme.txt", "hi")
        z.writestr("model/bench.glb", glb_bytes())
    parts, size = wh.model_parts(p)
    assert size == pytest.approx((1.0, 3.0, 2.0), abs=1e-6)
    allv = np.vstack([q.vertices for q in parts])
    assert allv[:, 2].min() == pytest.approx(0.0) and abs(allv[:, 0].mean()) < 1e-6  # base middle at the origin


def test_a_zip_that_leaves_its_folder_or_has_no_model_is_refused(tmp_path):
    p = tmp_path / "evil.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("../../outside.glb", glb_bytes())
    with pytest.raises(ValueError, match="outside"):
        wh.model_parts(p)
    q = tmp_path / "notes.zip"
    with zipfile.ZipFile(q, "w") as z:
        z.writestr("a.txt", "x")
    with pytest.raises(ValueError, match="no 3D model"):
        wh.model_parts(q)


def test_a_3d_warehouse_kmz_gives_its_model_in_metres(tmp_path):
    pytest.importorskip("collada")
    doc = ('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           "<Placemark><name>Kiosk</name><Model><altitudeMode>relativeToGround</altitudeMode>"
           "<Location><longitude>110.34</longitude><latitude>1.55</latitude><altitude>0</altitude></Location>"
           "<Link><href>models/kiosk.dae</href></Link></Model></Placemark></Document></kml>")
    p = tmp_path / "kiosk.kmz"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("doc.kml", doc)
        z.writestr("models/kiosk.dae", dae_box((100.0, 50.0, 120.0), unit=0.0254))  # SketchUp writes inches
    parts, size = wh.model_parts(p)
    assert size == pytest.approx((2.54, 1.27, 3.048), abs=1e-3)


def test_a_point_cloud_or_missing_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        wh.model_parts(tmp_path / "gone.glb")
    cloud = tmp_path / "cloud.ply"
    trimesh.PointCloud(np.random.rand(50, 3)).export(cloud)
    with pytest.raises(ValueError, match="point cloud"):
        wh.model_parts(cloud)


# ---------------------------------------------------------------- placing: a component, one undo step
def item_for(name="Bench", key="file:bench.glb", source="files"):
    return wh.Item(key=key, source=source, name=name, page="https://example.org/bench", licence="CC0")


def counts(prj):
    return len(prj.models), len(prj.groups), len(prj.definitions)


def test_placing_is_one_undo_step_and_copies_share_one_component():
    prj = Project()
    it = item_for()
    g = wh.place(prj, it, part_box(), (5.0, 2.0, 0.0))
    assert counts(prj) == (1, 1, 1)
    d = prj.definition(g.definition)
    assert d.name == "Bench" and d.attributes["warehouse"] == it.key and d.attributes["url"] == it.page
    assert d.attributes["licence"] == "CC0" and d.glue == "none"
    lo, hi = prj.models[0].bounds()
    assert lo == pytest.approx([4.5, 1.0, 0.0]) and hi == pytest.approx([5.5, 3.0, 3.0])  # base middle at the click
    g2 = wh.place(prj, it, part_box(), (9.0, 0.0, 0.0))
    assert counts(prj) == (2, 2, 1) and g2.definition == g.definition  # the same component
    assert prj.undo() and counts(prj) == (1, 1, 1)  # the second copy only
    assert prj.undo() and counts(prj) == (0, 0, 0)  # the first copy AND its new component: one step
    assert not prj.can_undo
    assert prj.redo() and counts(prj) == (1, 1, 1) and prj.definitions[0].attributes["warehouse"] == it.key


def test_a_name_the_model_already_has_gets_a_free_one():
    prj = Project()
    wh.place(prj, item_for(key="file:a.glb"), part_box(), (0, 0, 0))
    g = wh.place(prj, item_for(key="file:b.glb"), part_box(), (3, 0, 0))
    assert g.definition == "Bench#1" and len(prj.definitions) == 2


def test_a_failed_placing_leaves_the_project_as_it_was():
    prj = Project()
    wh.place(prj, item_for(), part_box(), (0, 0, 0))
    before = counts(prj), len(prj._undo)
    with pytest.raises(ValueError):
        wh.place(prj, item_for(key="file:other.glb", name="Other"), part_box(), (0, 0, 0), parent=999)
    assert (counts(prj), len(prj._undo)) == before and prj.definition("Other") is None


def test_a_placed_model_saves_and_opens_with_its_component(tmp_path):
    prj = Project()
    wh.place(prj, item_for(), part_box(), (1.0, 1.0, 0.0))
    path = tmp_path / "design.ptsm"
    prj.save(path)
    back = Project.open(path)
    assert len(back.models) == 1 and back.definitions[0].attributes["warehouse"] == "file:bench.glb"


# ---------------------------------------------------------------- My warehouse, files, the Downloads folder
def test_my_warehouse_keeps_saved_presets_with_their_pictures(tmp_path):
    prj = Project()
    wh.place(prj, item_for(), part_box(), (0, 0, 0))
    mids = [prj.models[0].id]
    info = {"name": "My bench", "category": "Models", "description": "Teak", "tags": ["seat"], "author": "Ali"}
    data = pu.make_preset(prj, [], mids, info, png(side=pr.THUMB))
    w, _f, _clock = warehouse(tmp_path)
    p1 = w.save_mine("My bench", data)
    p2 = w.save_mine("My bench", data)
    assert p1.name == "My bench.ptpreset" and p2.name == "My bench (2).ptpreset"
    mine = w.mine()
    assert {it.name for it in mine} == {"My bench"} and len(mine) == 2
    it = mine[0]
    assert it.source == "mine" and it.author == "Ali" and it.tags == ["seat"] and it.triangles == 12
    assert w.mine_thumb(it) == png(side=pr.THUMB)
    assert w.remove(it) and len(w.mine()) == 1


def test_a_file_brought_in_is_kept_once(tmp_path):
    src = tmp_path / "Park_Bench.glb"
    src.write_bytes(glb_bytes())
    w, _f, _clock = warehouse(tmp_path)
    a = w.add_file(src, wh.SKETCHUP)
    b = w.add_file(src, wh.SKETCHUP)
    assert a.key == b.key == "file:Park_Bench.glb" and a.name == "Park Bench" and a.origin == wh.SKETCHUP
    assert a.page == wh.SKETCHUP_SITE and a.credit == wh.SKETCHUP and [x.key for x in w.files()] == [a.key]
    other = tmp_path / "x" / "Park_Bench.glb"
    other.parent.mkdir()
    other.write_bytes(glb_bytes((2.0, 2.0, 2.0)))
    c = w.add_file(other)
    assert c.key == "file:Park_Bench (2).glb" and len(w.files()) == 2
    assert w.downloaded(a) == tmp_path / "wh" / "files" / "Park_Bench.glb"
    with pytest.raises(ValueError, match="needs the files beside it"):
        w.add_file(tmp_path / "scene.gltf")
    note = tmp_path / "notes.txt"
    note.write_text("x")
    with pytest.raises(ValueError, match="not 3D models"):
        w.add_file(note)
    assert w.remove(a) and [x.key for x in w.files()] == [c.key]


def test_model_library_folder_files_are_listed(tmp_path):
    lib = tmp_path / "models"
    (lib / "street").mkdir(parents=True)
    (lib / "street" / "lamp_post.glb").write_bytes(glb_bytes())
    (lib / "readme.txt").write_text("x")
    w, _f, _clock = warehouse(tmp_path, library=lib)
    assert [(it.key, it.name) for it in w.library_files()] == [("folder:street/lamp_post.glb", "lamp post")]


def test_every_place_is_searched_together(tmp_path):
    w, _f, _clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode()})
    w.refresh_polyhaven(lambda *_: None)
    src = tmp_path / "garden_chair.glb"
    src.write_bytes(glb_bytes())
    w.add_file(src)
    found = wh.search(w.items(), "chair")
    assert {it.source for it in found} >= {"polyhaven", "files"}
    doors = wh.search(w.items(), "door")
    assert any(it.source == "designs" for it in doors)
    assert w.find("polyhaven:ArmChair_01").name == "Arm Chair 01"


def test_new_downloads_are_finished_model_files_only(tmp_path):
    since = time.time() - 5
    (tmp_path / "chair.skp").write_bytes(b"x" * 10)
    (tmp_path / "car.zip").write_bytes(b"x" * 10)
    (tmp_path / "half.skp.crdownload").write_bytes(b"x")
    (tmp_path / "empty.dae").write_bytes(b"")
    (tmp_path / "photo.jpg").write_bytes(b"x")
    old = tmp_path / "old.kmz"
    old.write_bytes(b"x")
    os.utime(old, (since - 100, since - 100))
    found = [p.name for p in wh.new_downloads(tmp_path, since)]
    assert sorted(found) == ["car.zip", "chair.skp"]
    assert [p.name for p in wh.new_downloads(tmp_path, since, seen={str(tmp_path / "car.zip")})] == ["chair.skp"]
    assert wh.accept_download("Bench.SKP") and not wh.accept_download("setup.exe")


def test_the_downloads_folder_is_a_folder():
    assert wh.downloads_folder().name  # Windows' known folder, or ~/Downloads


def test_safe_names():
    assert wh.safe_name('a/b:c*?"<>|') == "a_b_c______"
    assert wh.safe_name("CON") == "_CON" and wh.safe_name("  ") == "model"


# ---------------------------------------------------------------- speed: read once, split once
def test_the_kept_list_is_read_from_disk_once(tmp_path, monkeypatch):
    w, _f, _clock = warehouse(tmp_path, {wh.PH_LIST: json.dumps(LIST).encode()})
    w.refresh_polyhaven(lambda *_: None)
    w2, f2, _c2 = warehouse(tmp_path)  # the app started again
    reads, got = [], []
    real = w2._ph_cached
    monkeypatch.setattr(w2, "_ph_cached", lambda: reads.append(1) or real())
    for _ in range(3):
        w2.refresh_polyhaven(lambda items, status: got.append((len(items), status)))
        assert len(w2.polyhaven_items()) == 3
    assert reads == [1] and got == [(3, "cached")] * 3 and f2.gets == []


def test_search_splits_each_model_into_words_once(monkeypatch):
    items = wh.parse_polyhaven(json.dumps(LIST).encode())
    calls = []
    real = wh._words
    monkeypatch.setattr(wh, "_words", lambda text: calls.append(text) or real(text))
    first = wh.search(items, "chair")
    before = len(calls)
    assert wh.search(items, "chair") == first and len(calls) - before == 1  # only the query this time


def test_saved_and_brought_in_models_are_read_once_until_they_change(tmp_path, monkeypatch):
    prj = Project()
    wh.place(prj, item_for(), part_box(), (0, 0, 0))
    data = pu.make_preset(prj, [], [prj.models[0].id], {"name": "Bench", "category": "Models"}, png(side=pr.THUMB))
    w, _f, _clock = warehouse(tmp_path)
    opened = []
    real_mine, real_file = w._mine_item, w._file_item
    monkeypatch.setattr(w, "_mine_item", lambda p: opened.append(p.name) or real_mine(p))
    monkeypatch.setattr(w, "_file_item", lambda p: opened.append(p.name) or real_file(p))
    w.save_mine("Bench", data)
    assert len(w.mine()) == 1 and len(w.mine()) == 1 and opened == ["Bench.ptpreset"]
    w.save_mine("Bench", data)
    assert len(w.mine()) == 2 and opened == ["Bench.ptpreset", "Bench (2).ptpreset"]  # only the new one
    src = tmp_path / "Kiosk.glb"
    src.write_bytes(glb_bytes())
    w.add_file(src)
    opened.clear()
    assert [it.name for it in w.files()] == ["Kiosk"] and [it.name for it in w.files()] == ["Kiosk"]
    assert opened == ["Kiosk.glb"]


def test_the_model_library_is_looked_at_every_few_seconds(tmp_path):
    lib = tmp_path / "models"
    lib.mkdir()
    (lib / "a.glb").write_bytes(glb_bytes())
    w, _f, clock = warehouse(tmp_path, library=lib)
    assert len(w.library_files()) == 1
    (lib / "b.glb").write_bytes(glb_bytes())
    assert len(w.library_files()) == 1  # looked at a moment ago
    clock[0] += wh.LIBRARY_AGE + 0.1
    assert len(w.library_files()) == 2
    (lib / "c.glb").write_bytes(glb_bytes())
    w.forget()  # Refresh: looked at now
    assert len(w.library_files()) == 3
