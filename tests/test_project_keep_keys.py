import json
import zipfile

from shapely.geometry import box

from postterra_sketchmapper.project import KNOWN_KEYS, PROJECT_VERSION, Project


def _json(path) -> dict:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("project.json"))


def _rewrite(path, fn):
    with zipfile.ZipFile(path) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if info.filename == "project.json":
                doc = json.loads(data)
                fn(doc)
                data = json.dumps(doc).encode()
            z.writestr(info.filename, data)


def _saved(tmp_path, name="a.ptsm"):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.save(tmp_path / name)
    return tmp_path / name


def test_unknown_top_level_keys_survive_open_and_save(tmp_path):
    a = _saved(tmp_path)
    _rewrite(a, lambda d: d.update(survey_points=[{"id": "P1", "xyz": [1, 2, 3]}], storeys={"x": 1}, future_flag=True))
    Project.open(a).save(tmp_path / "b.ptsm")
    doc = _json(tmp_path / "b.ptsm")
    assert doc["survey_points"] == [{"id": "P1", "xyz": [1, 2, 3]}] and doc["storeys"] == {"x": 1}
    assert doc["future_flag"] is True


def test_a_kept_key_never_overrides_what_this_copy_writes(tmp_path):
    a = _saved(tmp_path)
    _rewrite(a, lambda d: d.update(title="old", extra=1))
    prj = Project.open(a)
    assert prj.title == "old" and prj.extra_doc == {"extra": 1}
    prj.title = "new"
    prj.save(tmp_path / "b.ptsm")
    assert _json(tmp_path / "b.ptsm")["title"] == "new"


def test_every_key_this_copy_writes_is_known(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.map_size = 500.0
    prj.axes = {"angle": 10.0, "origin": [1.0, 2.0]}
    prj.compact = {"lock_textures": True, "texture_size": 1024}
    prj.sheets = [{"name": "Sheet 1"}]
    prj.save(tmp_path / "a.ptsm")
    assert set(_json(tmp_path / "a.ptsm")) <= KNOWN_KEYS
    assert Project.open(tmp_path / "a.ptsm").extra_doc == {}


def test_sheets_round_trip_and_are_left_out_when_empty(tmp_path):
    prj = Project()
    prj.sheets = [{"name": "Sheet 1", "paper": "A3", "views": []}]
    prj.save(tmp_path / "a.ptsm")
    assert Project.open(tmp_path / "a.ptsm").sheets == [{"name": "Sheet 1", "paper": "A3", "views": []}]
    plain = _saved(tmp_path, "p.ptsm")
    assert "sheets" not in _json(plain)
    assert Project.open(plain).sheets == []


def test_sheets_are_part_of_undo():
    prj = Project()
    prj.checkpoint()
    prj.sheets = [{"name": "Sheet 1"}]
    prj.undo()
    assert prj.sheets == []


def test_new_scene_clears_sheets_and_kept_keys(tmp_path):
    a = _saved(tmp_path)
    _rewrite(a, lambda d: d.update(extra=1, sheets=[{"name": "S"}]))
    prj = Project.open(a)
    assert prj.sheets and prj.extra_doc
    prj.new_scene()
    assert prj.sheets == [] and prj.extra_doc == {}


def test_project_version_is_still_3():
    assert PROJECT_VERSION == 3


def test_sheets_that_are_not_a_list_never_stop_a_project_opening(tmp_path):
    for bad in (None, 5, "Sheet 1", {"name": "S"}):
        a = _saved(tmp_path, "bad.ptsm")
        _rewrite(a, lambda d: d.update(sheets=bad))
        prj = Project.open(a)
        assert prj.sheets == [] and len(prj.buildings) == 1, bad
