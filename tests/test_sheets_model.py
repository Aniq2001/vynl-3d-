import json

from postterra_sketchmapper.sheets.model import (
    Sheet, ViewSpec, next_sheet_name, paper_size, sheet_from_dict, sheet_to_dict,
    suggest_scale, nearest_scale, view_from_dict, view_to_dict,
)


def test_paper_sizes():
    assert paper_size("A3", True) == (420.0, 297.0) and paper_size("A0", False) == (841.0, 1189.0)


def test_round_trip():
    s = Sheet(name="Ground", paper="A1", landscape=False, title="GROUND FLOOR PLAN", drawn_by="AL",
              views=[ViewSpec("plan", 50, items={"buildings": [3], "models": []}, options={"cut_above": 1.5}, x=120.0, y=90.0)])
    assert sheet_from_dict(json.loads(json.dumps(sheet_to_dict(s)))) == s


def test_odd_values_are_mended():
    s = sheet_from_dict({"paper": "B5", "landscape": "yes", "views": [{"kind": "plan", "scale": 75}, 7]})
    assert s.paper == "A3" and s.revision == "A" and len(s.views) == 1 and s.views[0].scale == 100
    assert s.landscape is True


def test_unknown_view_kind_and_keys_are_kept():
    d = {"name": "P", "views": [{"kind": "profile", "scale": 500, "options": {"path": 3}, "future": 1}], "stamp": "x"}
    back = sheet_to_dict(sheet_from_dict(d))
    assert back["stamp"] == "x" and back["views"][0]["kind"] == "profile"
    assert back["views"][0]["options"] == {"path": 3} and back["views"][0]["future"] == 1


def test_suggest_scale():
    assert suggest_scale(95, 45, 574, 354) == 200
    assert suggest_scale(10, 6, 190, 231) == 100
    assert suggest_scale(2000, 1500, 400, 250) == 1000


def test_next_sheet_name():
    assert next_sheet_name([Sheet("Sheet 1"), Sheet("Sheet 3")]) == "Sheet 2"


def test_nearest_scale_and_junk():
    assert nearest_scale(75) == 100 and nearest_scale(150) == 200 and nearest_scale(1) == 20
    v = view_from_dict({"kind": "plan", "scale": "x", "x": "a", "y": 5, "items": {"buildings": 3}})
    assert v.scale == 100 and v.x is None and v.y == 5.0 and v.items is None
    assert view_to_dict(v)["kind"] == "plan"
    assert view_from_dict("nope") is None
