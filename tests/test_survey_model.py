import json
import zipfile

import numpy as np
from shapely.geometry import box

from postterra_sketchmapper.project import KNOWN_KEYS, Project
from postterra_sketchmapper.survey.model import (
    Contours, Profile, SurveyPoints, contours_from_dicts, profiles_from_dicts, survey_layer,
    survey_points_from_dicts,
)


def _json(path) -> dict:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("project.json"))


def _points():
    return SurveyPoints(1, "Site survey", ["P1", "P2", "P3"],
                        np.array([[0, 0, 10.5], [5, 0, 11.0], [0, 5, 9.75]], float),
                        ["TREE", "", "KERB"], show_codes=True)


def _contours():
    return Contours(2, "Contours", 7, interval=0.5, index_every=4,
                    lines=[(10.0, np.array([[0, 0, 10], [1, 1, 10]], float)),
                           (10.5, np.array([[0, 2, 10.5], [2, 2, 10.5], [3, 1, 10.5]], float))])


def _profile():
    return Profile(3, "Long section", np.array([[0, 0], [10, 0], [10, 5]], float), 7, exaggeration=5)


def test_keys_are_known():
    assert {"survey_points", "contours", "profiles"} <= KNOWN_KEYS


def test_dataclass_round_trip():
    p = SurveyPoints.from_dict(_points().to_dict())
    assert p.ids == ["P1", "P2", "P3"] and p.codes == ["TREE", "", "KERB"] and p.show_codes
    assert p.layer == "Survey" and p.xyz.shape == (3, 3) and np.allclose(p.xyz, _points().xyz)
    c = Contours.from_dict(_contours().to_dict())
    assert c.terrain_id == 7 and c.interval == 0.5 and c.index_every == 4
    assert [lv for lv, _ in c.lines] == [10.0, 10.5] and c.lines[1][1].shape == (3, 3)
    pr = Profile.from_dict(_profile().to_dict())
    assert pr.path.shape == (3, 2) and pr.terrain_id == 7 and pr.exaggeration == 5
    assert Profile.from_dict(dict(_profile().to_dict(), terrain_id=None)).terrain_id is None
    json.dumps([_points().to_dict(), _contours().to_dict(), _profile().to_dict()])  # JSON-ready


def test_round_trip_through_save_and_open(tmp_path):
    prj = Project()
    prj.survey_points = [_points().to_dict()]
    prj.contours = [_contours().to_dict()]
    prj.profiles = [_profile().to_dict()]
    prj.save(tmp_path / "a.ptsm")
    doc = _json(tmp_path / "a.ptsm")
    assert {"survey_points", "contours", "profiles"} <= set(doc)
    back = Project.open(tmp_path / "a.ptsm")
    assert back.extra_doc == {}
    assert back.survey_points == prj.survey_points
    assert back.contours == prj.contours and back.profiles == prj.profiles
    assert np.allclose(survey_points_from_dicts(back.survey_points)[0].xyz, _points().xyz)
    assert contours_from_dicts(back.contours)[0].lines[0][0] == 10.0
    assert profiles_from_dicts(back.profiles)[0].exaggeration == 5


def test_empty_lists_are_left_out_and_missing_keys_open(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.save(tmp_path / "p.ptsm")
    doc = _json(tmp_path / "p.ptsm")
    assert not {"survey_points", "contours", "profiles"} & set(doc)
    back = Project.open(tmp_path / "p.ptsm")
    assert back.survey_points == [] and back.contours == [] and back.profiles == []


def test_undo_restores():
    prj = Project()
    prj.checkpoint()
    prj.survey_points = [_points().to_dict()]
    prj.contours = [_contours().to_dict()]
    prj.profiles = [_profile().to_dict()]
    prj.undo()
    assert prj.survey_points == [] and prj.contours == [] and prj.profiles == []
    prj.redo()
    assert len(prj.survey_points) == 1 and len(prj.contours) == 1 and len(prj.profiles) == 1


def test_new_scene_clears():
    prj = Project()
    prj.survey_points = [_points().to_dict()]
    prj.contours = [_contours().to_dict()]
    prj.profiles = [_profile().to_dict()]
    prj.new_scene()
    assert prj.survey_points == [] and prj.contours == [] and prj.profiles == []


def test_unknown_key_inside_item_survives(tmp_path):
    d = dict(_points().to_dict(), future_key={"a": 1})
    p = SurveyPoints.from_dict(d)
    assert p.extra == {"future_key": {"a": 1}}
    assert p.to_dict()["future_key"] == {"a": 1}
    prj = Project()
    prj.survey_points = [d]
    prj.contours = [dict(_contours().to_dict(), later=[1, 2])]
    prj.save(tmp_path / "a.ptsm")
    back = Project.open(tmp_path / "a.ptsm")
    assert survey_points_from_dicts(back.survey_points)[0].to_dict()["future_key"] == {"a": 1}
    assert contours_from_dicts(back.contours)[0].to_dict()["later"] == [1, 2]


def test_bad_entries_are_skipped():
    good = _points().to_dict()
    assert len(survey_points_from_dicts([good, "junk", {"id": "x"}, None, {}])) == 1
    c = dict(_contours().to_dict(), lines=[[10.0, [[0, 0, 10], [1, 1, 10]]], "bad", [None, [[1, 2]]], [5.0]])
    assert len(Contours.from_dict(c).lines) == 1
    assert profiles_from_dicts([{"id": 1, "name": "x", "path": "nope"}, _profile().to_dict()])[0].id == 3
    # mismatched ids / codes lengths are mended to the number of points
    p = SurveyPoints.from_dict(dict(good, ids=["A"], codes=None))
    assert p.ids == ["A", "2", "3"] and p.codes == ["", "", ""]
    assert SurveyPoints.from_dict(dict(good, xyz=[[1, 2, 3], ["a", 2, 3], [4, 5]])).xyz.shape == (1, 3)


def test_survey_layer_created_once():
    prj = Project()
    lay = survey_layer(prj)
    assert lay.name == "Survey" and prj.layer("Survey") is lay
    assert survey_layer(prj) is lay
    assert sum(1 for x in prj.layers if x.name == "Survey") == 1


def test_non_list_values_are_tolerated(tmp_path):
    bad = dict(_contours().to_dict(), lines=5)
    assert Contours.from_dict(bad).lines == []
    assert len(contours_from_dicts([bad, _contours().to_dict()])) == 2
    p = SurveyPoints.from_dict(dict(_points().to_dict(), name=None, show_codes="false"))
    assert p.name == "Survey points" and p.show_codes is False
    prj = Project()
    prj.save(tmp_path / "a.ptsm")
    with zipfile.ZipFile(tmp_path / "a.ptsm") as z:
        items = [(i.filename, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(tmp_path / "a.ptsm", "w") as z:
        for name, data in items:
            if name == "project.json":
                doc = json.loads(data)
                doc.update(contours={}, survey_points=5, profiles="x")
                data = json.dumps(doc).encode()
            z.writestr(name, data)
    back = Project.open(tmp_path / "a.ptsm")
    assert back.contours == [] and back.survey_points == [] and back.profiles == []
