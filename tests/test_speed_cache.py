"""The disk cache of the "speed" switch (meshcache.py): a cached geodatabase import or project picture is the same as a
fresh one, and a changed, damaged or unwritable cache never stops anything from opening."""
import io
import os
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pyproj")
pytest.importorskip("pyogrio")

from postterra_sketchmapper import features, gdb_import, gdb_textures, meshcache, projectzip  # noqa: E402
from postterra_sketchmapper.loaders import MeshPart  # noqa: E402
from postterra_sketchmapper.project import ModelObject, Project  # noqa: E402
from test_gdb_import import _design, _lonlat_square, _wkb_polygon, _write  # noqa: E402

TEXTURED = Path(__file__).parent / "data" / "arcgis_textured_gdb.zip"


@pytest.fixture
def speed(monkeypatch):
    monkeypatch.setenv("POSTTERRA_FEATURES", "speed")


def _switch(monkeypatch, on):
    """The "speed" switch, whatever its default."""
    monkeypatch.setitem(features.DEFAULTS, "speed", False)
    monkeypatch.setenv("POSTTERRA_FEATURES", "speed" if on else "")


def _fresh():
    prj = Project()
    prj.new_scene()
    return prj


def _array(a):
    return None if a is None else (a.dtype.str, a.shape, np.ascontiguousarray(a).tobytes())


def _state(prj, res):
    """Everything an import leaves behind."""
    return {
        "notes": res.notes,
        "models": [(m.id, m.name, m.layer, m.source, m.color, _array(m.matrix),
                    [(p.name, p.color, _array(p.vertices), _array(p.faces), _array(p.uv), _array(p.image))
                     for p in m.parts]) for m in prj.models],
        "buildings": [(b.id, b.name, b.layer, b.base_z, b.roof_z, b.polygon.wkb) for b in prj.buildings],
        "layers": [(x.name, tuple(x.color)) for x in prj.layers],
        "location": (prj.location.to_dict(), prj.location_note, prj.location_guess),
        "offset": _array(np.asarray(prj.offset, float)),
    }


def _imported(path, **kw):
    prj = _fresh()
    return prj, _state(prj, prj.import_gdb(path, **kw))


def _no_reading(monkeypatch):
    def fail(folder):
        raise AssertionError(f"{folder} was read again")

    monkeypatch.setattr(gdb_import, "read_layers", fail)


def _reads(monkeypatch):
    seen, real = [], gdb_import.read_layers
    monkeypatch.setattr(gdb_import, "read_layers", lambda folder: seen.append(1) or real(folder))
    return seen


def _files():
    root = meshcache.folder()
    return sorted(root.glob("*/*.np[yz]")) if root.is_dir() else []


def _town(tmp_path):
    """Outlines in degrees with heights, floors, a date and a line: notes of every kind."""
    gdb = tmp_path / "town.gdb"
    lon, lat = 110.3440, 1.5580
    squares = [_lonlat_square(lon + k * 0.0003, lat, 15.0) for k in range(3)]
    _write(gdb, "Bldgs", [_wkb_polygon([s]) for s in squares], "Polygon",
           {"BLDG_NAME": ["Shop A", "Shop B", "Shop C"], "HEIGHT": [12.5, float("nan"), float("nan")],
            "NUM_FLOORS": [float("nan"), 4.0, float("nan")],
            "MADE": np.array(["2020-01-01", "NaT", "2021-05-05"], "datetime64[ms]")}, "EPSG:4326")
    line = struct.pack("<BII", 1, 2, 2) + np.array([[lon, lat], [lon + 0.001, lat]], "<f8").tobytes()
    _write(gdb, "Roads", [line], "LineString", {"NAME": ["Jalan"]}, "EPSG:4326")
    return gdb


# ---------------------------------------------------------------- geodatabases
def test_a_cached_textured_geodatabase_imports_the_same_from_folder_and_zip(tmp_path, speed, monkeypatch):
    folder = tmp_path / "unzipped"
    with zipfile.ZipFile(TEXTURED) as z:
        z.extractall(folder)
    gdb = next(p.parent for p in folder.rglob("*.gdbtable"))
    for path in (gdb, TEXTURED):
        _switch(monkeypatch, False)
        _prj, plain = _imported(path)
        _switch(monkeypatch, True)
        _prj, first = _imported(path)
        with monkeypatch.context() as m:
            _no_reading(m)
            _prj, cached = _imported(path)
        assert plain == first == cached
        assert any(p[5] is not None for model in cached["models"] for p in model[6]), "no picture was tested"
    assert len(_files()) == 2


def test_cached_pictures_shared_by_shapes_stay_one_picture(tmp_path, speed, monkeypatch):
    first = meshcache.gdb_layers(TEXTURED)
    _no_reading(monkeypatch)
    again = meshcache.gdb_layers(TEXTURED)

    def pictures(layers):
        return [id(lk.image) for lay in layers for f in lay.features if f.painted
                for lk in f.painted.looks if lk.image is not None]

    a, b = pictures(first), pictures(again)
    assert a and [a.index(x) for x in a] == [b.index(x) for x in b]


def test_outlines_notes_place_and_the_height_asked_for_are_as_fresh(tmp_path, speed, monkeypatch):
    gdb = _town(tmp_path)
    _switch(monkeypatch, False)
    plain7, plain3 = _imported(gdb, height=7.0)[1], _imported(gdb, height=3.0)[1]
    assert not _files()
    _switch(monkeypatch, True)
    assert _imported(gdb, height=7.0)[1] == plain7
    _no_reading(monkeypatch)
    assert _imported(gdb, height=7.0)[1] == plain7
    assert _imported(gdb, height=3.0)[1] == plain3 != plain7  # the height is applied after the cache


def test_into_a_design_with_a_place_and_buildings_the_cache_gives_the_same(tmp_path, monkeypatch):
    gdb = _town(tmp_path)
    _switch(monkeypatch, False)
    prj = _design(tmp_path)
    want = _state(prj, prj.import_gdb(gdb))
    _switch(monkeypatch, True)
    _imported(gdb)  # fills the cache from an empty design
    _no_reading(monkeypatch)
    prj = _design(tmp_path)
    assert _state(prj, prj.import_gdb(gdb)) == want


@pytest.mark.parametrize("change", ["time", "size", "new file"])
def test_a_changed_geodatabase_is_read_again(tmp_path, speed, monkeypatch, change):
    gdb = _town(tmp_path)
    reads = _reads(monkeypatch)
    meshcache.gdb_layers(gdb)
    meshcache.gdb_layers(gdb)
    assert len(reads) == 1
    table = max(gdb.glob("*.gdbtable"), key=lambda p: p.stat().st_size)
    st = table.stat()
    if change == "time":
        os.utime(table, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    elif change == "size":
        with open(table, "ab") as f:
            f.write(b"\0")
        os.utime(table, ns=(st.st_atime_ns, st.st_mtime_ns))
    else:
        (gdb / "extra.bin").write_bytes(b"x")
    meshcache.gdb_layers(gdb)
    assert len(reads) == 2
    (gdb / "x.lock").write_bytes(b"")  # ArcGIS having it open changes nothing
    meshcache.gdb_layers(gdb)
    assert len(reads) == 2


def test_a_new_build_misses(tmp_path, speed, monkeypatch):
    gdb = _town(tmp_path)
    before = meshcache.key(gdb)
    monkeypatch.setattr(meshcache, "_build", "another build")
    assert meshcache.key(gdb) != before


def test_the_build_is_the_preparing_code_not_the_app_build(tmp_path, monkeypatch):
    for name in meshcache._SOURCES:  # an installed copy has .pyc files and a BUILD.txt
        (tmp_path / name).with_suffix(".pyc").write_bytes(name.encode())
    monkeypatch.setattr(meshcache, "__file__", str(tmp_path / "meshcache.py"))

    def built(stamp):
        (tmp_path / "BUILD.txt").write_text(stamp)
        monkeypatch.setattr(meshcache, "_build", None)
        return meshcache.build()

    first = built("build=1")
    assert built("build=2") == first
    (tmp_path / "gdb_textures.pyc").write_bytes(b"changed")
    assert built("build=2") != first


@pytest.mark.parametrize("failing", ["list of tables", "a table", "a picture", "a row"])
def test_an_import_with_something_unread_is_not_kept(speed, monkeypatch, failing):
    def fail(*a, **k):
        raise OSError("in use by another program")

    with monkeypatch.context() as m:
        if failing == "list of tables":
            real = Path.read_bytes
            m.setattr(Path, "read_bytes", lambda p: fail() if p.name == "a00000001.gdbtable" else real(p))
        elif failing == "a table":
            m.setattr(gdb_textures, "Table", type("Locked", (gdb_textures.Table,), {
                "__init__": lambda self, path: fail()}))
        elif failing == "a picture":
            m.setattr(Image, "open", fail)
        else:
            m.setattr(gdb_textures.Table, "shape", fail)
        assert any(lay.partial for lay in meshcache.gdb_layers(TEXTURED))
    assert not _files()
    assert not any(lay.partial for lay in meshcache.gdb_layers(TEXTURED)) and len(_files()) == 1


@pytest.mark.parametrize("damage", ["cut short", "rubbish", "empty", "another shape"])
def test_a_damaged_cache_file_is_read_again_and_rewritten(tmp_path, speed, monkeypatch, damage):
    want = _imported(TEXTURED)[1]
    (file,) = _files()
    good = file.read_bytes()
    if damage == "another shape":  # readable, but the arrays do not add up
        with np.load(file) as npz:
            arrays = {k: npz[k] for k in npz.files}
        arrays["uv"] = arrays["uv"][:-1]
        np.savez(file, **arrays)
    else:
        file.write_bytes({"cut short": good[:len(good) // 2], "rubbish": b"not a cache" * 100, "empty": b""}[damage])
    reads = _reads(monkeypatch)
    assert _imported(TEXTURED)[1] == want and len(reads) == 1
    assert _imported(TEXTURED)[1] == want and len(reads) == 1  # rewritten


@pytest.mark.parametrize("failure", ["folder is a file", "writing fails", "no data folder"])
def test_a_cache_that_cannot_be_written_does_not_stop_the_import(tmp_path, speed, monkeypatch, failure):
    if failure == "folder is a file":
        meshcache.folder().write_bytes(b"in the way")
    elif failure == "writing fails":
        def full(*a, **k):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(np, "savez", full)
    else:
        def locked():
            raise PermissionError("read-only")

        monkeypatch.setattr(meshcache, "folder", locked)
    prj, state = _imported(TEXTURED)
    assert prj.models and state == _imported(TEXTURED)[1]
    if failure == "writing fails":
        assert not list(meshcache.folder().rglob("*.tmp")) and not _files()


def test_the_cap_removes_the_least_recently_used(speed, monkeypatch):
    block = {"a": np.zeros(1000, np.uint8)}
    for k in ("old", "used", "newer"):
        meshcache.store(k, "n", block)
    size = _files()[0].stat().st_size
    for k, when in (("old", 1000), ("used", 2000), ("newer", 3000)):
        os.utime(meshcache.folder() / k, (when, when))
    assert meshcache.load("old", "n") is not None  # now the most recently used
    monkeypatch.setattr(meshcache, "CAP", size * 3)
    meshcache.store("last", "n", block)
    assert sorted(p.parent.name for p in _files()) == ["last", "newer", "old"]
    meshcache.store("huge", "n", {"a": np.zeros(size * 4, np.uint8)})  # would not fit at all: not kept
    assert "huge" not in {p.parent.name for p in _files()}


def test_switched_off_nothing_is_written_or_read(tmp_path, monkeypatch):
    _switch(monkeypatch, False)
    reads = _reads(monkeypatch)
    _imported(TEXTURED), _imported(TEXTURED)
    path = _project(tmp_path)
    Project.open(path), Project.open(path)
    meshcache.store("k", "n", {"a": np.zeros(3)})
    assert len(reads) == 2 and meshcache.load("k", "n") is None
    assert not meshcache.folder().exists()


# ---------------------------------------------------------------- a project's pictures
def _picture(seed):
    return np.random.default_rng(seed).integers(0, 255, (300, 300, 4), np.uint8)  # noise: a large picture file


def _project(tmp_path, seed=1, name="p.ptsm"):
    prj = _fresh()
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    part = MeshPart(vertices=v, faces=np.array([[0, 1, 2]]), uv=v[:, :2].copy(), image=_picture(seed), name="p")
    prj.models.append(ModelObject(id=1, name="m", parts=[part], matrix=np.eye(4)))
    prj.save(tmp_path / name)
    return tmp_path / name


def _decodes(monkeypatch):
    seen, real = [], projectzip._png_array
    monkeypatch.setattr(projectzip, "_png_array", lambda data: seen.append(1) or real(data))
    return seen


def test_a_reopened_project_takes_its_pictures_from_the_cache(tmp_path, speed, monkeypatch):
    path = _project(tmp_path)
    seen = _decodes(monkeypatch)
    first = Project.open(path).models[0].parts[0].image
    again = Project.open(path).models[0].parts[0].image
    assert len(seen) == 1 and len(_files()) == 1
    assert _array(again) == _array(first) == _array(_picture(1)) and again.flags.writeable
    Project.open(_project(tmp_path, seed=2))  # saved again with another picture: never the old one
    assert len(seen) == 2
    assert _array(Project.open(path).models[0].parts[0].image) == _array(_picture(2)) and len(seen) == 2


@pytest.mark.parametrize("damage", ["cut short", "rubbish", "a changed byte"])
def test_a_damaged_picture_cache_file_is_decoded_again_and_rewritten(tmp_path, speed, monkeypatch, damage):
    path = _project(tmp_path)
    Project.open(path)
    (file,) = _files()
    good = file.read_bytes()
    middle = len(good) // 2
    file.write_bytes({"cut short": good[:middle], "rubbish": b"not a cache" * 100,
                      "a changed byte": good[:middle] + bytes([good[middle] ^ 255]) + good[middle + 1:]}[damage])
    seen = _decodes(monkeypatch)
    for _ in range(2):  # decoded once, then from the rewritten file
        assert _array(Project.open(path).models[0].parts[0].image) == _array(_picture(1)) and len(seen) == 1


def test_an_unwritable_picture_cache_opens_the_project(tmp_path, speed, monkeypatch):
    path = _project(tmp_path)

    def locked():
        raise PermissionError("read-only")

    monkeypatch.setattr(meshcache, "folder", locked)
    seen = _decodes(monkeypatch)
    for _ in range(2):
        assert _array(Project.open(path).models[0].parts[0].image) == _array(_picture(1))
    assert len(seen) == 2


def test_small_pictures_are_just_decoded(speed):
    buf = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(buf, format="PNG")
    assert meshcache.picture(buf.getvalue(), lambda data: "decoded") == "decoded"
    assert not _files()
