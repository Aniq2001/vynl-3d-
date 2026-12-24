"""What stands or lies on the ground stays there while it is moved: a house chosen with its door, its terrace or other
models, and a flat face drawn on the ground (ui/freemove_tools.py, opening_fit.py; tester report 2026-12-24)."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

import postterra_sketchmapper
from postterra_sketchmapper import designs as ds, face_make, lines3d, mapphoto, opening_fit
from postterra_sketchmapper.loaders import MeshPart
from test_face_editing import box_model, event, win  # noqa: F401 (win is a fixture)
from test_more_drawing import look, made, px, said, select  # noqa: F401 (made is a fixture)

UP = (0.0, 0.0, 1.0)
FROM = {"in front": ((6, -26, 10), (6, 3, 1.5)), "above": ((6, -8, 30), (6, 0, 0)), "low": ((6, -30, 3), (6, 2, 0)),
        "the side": ((40, -9, 7), (6, 0, 0))}


@pytest.fixture
def scene(win, monkeypatch):  # noqa: F811
    """A house 10 x 6 x 3 m with its front at y = 0, and what the tests put beside it."""
    prj, held = win.project, {"alt": False}
    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers",
                        staticmethod(lambda: Qt.AltModifier if held["alt"] else Qt.NoModifier))
    house = prj.add_building(box(0, 0, 10, 6), 3, base_z=0.0).id

    def shown(thing):
        win._after_model_change()
        win.plotter.camera.is_set = True  # (else the first drawing turns to a view of its own, in the middle of a drag)
        return thing

    def door(x=2.0):
        return sorted(prj.group_items(ds.place_in_wall(prj, "door_panel", house, (x, 0, 1), (0, -1, 0))[1].id)[1])

    def face(x0=0, y0=-3, x1=10, y1=-0.5, z=0.0, up=UP):
        return shown(face_make.add_face(prj, face_make.Plane.of((0, 0, z), up), box(x0, y0, x1, y1)).id)

    def where():
        """{name: its lowest corner} of everything."""
        at = {f"house {b.id}": (*b.polygon.bounds[:2], b.base_z) for b in prj.buildings}
        at.update({f"model {m.id}": m.bounds()[0] for m in prj.models})
        return {k: np.array(v, float) for k, v in at.items()}

    def drag(bids, mids, at, *to, tool="movebld", eye="in front", before=None, end=True):
        """*bids* and *mids* chosen, pressed at *at*, the mouse taken to each *to*; how far each thing went."""
        win.set_mode("select")
        look(win, *FROM[eye])
        select(win, mids=mids, bids=bids)
        win.set_mode(tool)
        was = where()
        x, y = px(win, at)
        event(win, x, y)
        assert win._begin_select_move(x, y) if tool == "select" else win._begin_drag(x, y)
        for p in to:
            x, y = px(win, p)
            event(win, x, y)
            win._drag_update(x, y)
            if before is not None:
                before()
                win._drag_update(x, y)
        assert win._drag["kind"] == "move"
        if end:
            win._end_drag()
        return {k: v - was[k] for k, v in where().items() if k in was}

    shown(None)
    return SimpleNamespace(win=win, prj=prj, house=house, door=door, face=face, drag=drag, where=where, shown=shown,
                           held=held)


def went(moves, way, of=None, near=2e-3):
    """Did all things (or just *of*) go *way*?"""
    assert moves
    for name, d in moves.items():
        want = way if of is None or name in of else (0, 0, 0)
        assert np.allclose(d, want, atol=near), (name, d.round(3).tolist(), want)
    return True


# ------------------------------------------------------------------------------------------------ a house and more
@pytest.mark.parametrize("tool", ["movebld", "select"])
@pytest.mark.parametrize("more", ["door", "terrace", "crate"])
def test_a_house_chosen_with_more_slides_along_the_ground(scene, more, tool):
    mids = {"door": scene.door, "terrace": lambda: [scene.face()],
            "crate": lambda: [box_model(scene.prj, box(4, -3, 6, -1), 0, 1).id]}[more]()
    scene.shown(None)
    for eye in FROM:
        assert went(scene.drag([scene.house], mids, (8, 0, 2), (8, -2, 2), (8, -4, 2), tool=tool, eye=eye), (0, -4, 0))
        assert said(scene.win).startswith("Moved 4.00 m") and "wall" not in said(scene.win)
        scene.prj.undo()
        scene.shown(None)


def test_a_house_with_a_model_goes_under_a_roof_as_a_house_alone_does(scene):
    other = scene.prj.add_building(box(20, -20, 26, -14), 3, base_z=5.0).id
    crate = box_model(scene.prj, box(4, -3, 6, -1), 0, 1).id
    scene.shown(None)
    moves = scene.drag([scene.house], [crate], (8, 0, 2), (23, -17, 8))
    assert abs(moves[f"house {scene.house}"][2]) < 1e-9 and abs(moves[f"model {crate}"][2]) < 1e-9
    assert not moves[f"house {other}"].any() and "Snapped 3D" not in said(scene.win)


def test_arrow_keys_move_a_house_with_its_door(scene):
    win, mids = scene.win, scene.door()
    scene.shown(None)
    look(win, *FROM["in front"])
    select(win, bids=[scene.house], mids=mids)
    was = scene.where()
    for key, way in ((Qt.Key_Down, (0, -0.1, 0)), (Qt.Key_Up, (0, 0.1, 0)), (Qt.Key_Right, (0.1, 0, 0))):
        assert win.nudge_selection(key)
        assert went({k: v - was[k] for k, v in scene.where().items()}, way)
        was = scene.where()
    assert win.nudge_selection(Qt.Key_Up, vertical=True)
    assert went({k: v - was[k] for k, v in scene.where().items()}, (0, 0, 0.1))


def test_a_door_alone_still_sticks_to_its_wall(scene):
    prj, one, two = scene.prj, scene.door(), scene.door(6.0)
    scene.shown(None)
    assert np.allclose(opening_fit.glued_normal(prj, [], one), (0, -1, 0))
    assert np.allclose(opening_fit.glued_normal(prj, [], one + two), (0, -1, 0))
    crate = box_model(prj, box(4, -3, 6, -1), 0, 1).id
    for bids, mids in (([scene.house], one), ([scene.house], one + two), ([], one + [crate])):
        assert opening_fit.glued_normal(prj, bids, mids) is None
        assert np.allclose(opening_fit.on_its_wall(prj, bids, mids, (3.0, 2.0, 1.0)), (3, 2, 1))  # scaled about there


def test_a_door_chosen_with_its_house_is_unglued_and_glued(scene):
    prj, mids = scene.prj, scene.door()
    assert opening_fit.unglue(prj, [scene.house], mids) == 1
    assert opening_fit.glued_normal(prj, [], mids) is None
    assert opening_fit.glue(prj, [scene.house], mids) == 1
    assert opening_fit.glued_normal(prj, [], mids) is not None


# ------------------------------------------------------------------------------------------------ flat faces
@pytest.mark.parametrize("tool", ["movebld", "select"])
@pytest.mark.parametrize("what", ["face", "two faces", "group", "face and line", "face and photo"])
def test_flat_things_stay_on_the_ground(scene, tmp_path, what, tool):
    prj, mids = scene.prj, [scene.face(4, -8, 8, -5, z=0.006)]
    if what in ("two faces", "group"):
        mids.append(scene.face(9, -8, 11, -5, z=0.2))
    if what == "group":
        prj.make_group([], mids)
    if what == "face and line":  # what is left of a line drawn into it
        mids.append(lines3d.add_lines(prj, [([(5, -8, 0), (5, -7, 0)], False)]).id)
    if what == "face and photo":
        mids.append(photo(prj, tmp_path).id)
    scene.shown(None)
    for eye in FROM:
        moves = scene.drag([], mids, (6, -6, 0.006), (6, -8, 0.006), (6, -10, 0.006), tool=tool, eye=eye)
        assert went(moves, (0, -4, 0), of={f"model {i}" for i in mids})
        assert said(scene.win).startswith("Moved 4.00 m")
        prj.undo()
        scene.shown(None)


def photo(prj, folder, at=((-30, 20), (30, 20), (30, -20), (-30, -20))):
    from PIL import Image

    Image.new("RGB", (40, 30), (90, 120, 160)).save(folder / "map.png")
    return prj.add_photo_ground(folder / "map.png", local_corners=[tuple(p) for p in at])


def test_an_imported_plan_and_a_satellite_map_stay_on_the_ground(scene):
    prj = scene.prj
    flat = MeshPart(np.array([[4, -8, 0], [8, -8, 0], [8, -5, 0], [4, -5, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
    filled = prj._add_geo_model("Faces", [flat], "").id  # as a filled area of a DXF plan comes in
    line = lines3d.add_lines(prj, [([(4, -8, 0), (8, -8, 0), (8, -5, 0)], False)]).id
    picture = mapphoto.MapPhoto(np.full((50, 80, 3), 140, np.uint8), (-40, -60, 40, -10), "satellite")
    sat = mapphoto.apply_map_photo(prj, {}, "Satellite photo", (picture, 0.0))["plate"]
    scene.shown(None)
    for mids, at in (([filled, line], (6, -6, 0)), ([sat], (-9, -20, 0)), ([sat, filled], (6, -6, 0))):
        moves = scene.drag([], mids, at, np.add(at, (0, -2, 0)), np.add(at, (0, -4, 0)))
        assert went(moves, (0, -4, 0), of={f"model {i}" for i in mids})
        prj.undo()
        scene.shown(None)


def test_a_cutting_plane_still_goes_up_and_down_with_the_mouse(scene):
    scene.win._set_selection({scene.house}, set())
    assert scene.win.split_plane_tool()
    plane = scene.prj.models[-1].id
    moves = scene.drag([], [plane], (10.2, -0.1, 1.5), (10.2, -0.1, 2.5), eye="low")
    assert 0.8 < moves[f"model {plane}"][2] < 1.2


@pytest.mark.parametrize("z", [0.0, 0.006])
def test_a_face_meets_the_edge_of_another_one_on_the_ground(scene, z):
    """(One drawn on a map photo lies 6 mm higher than one beside the photo.)"""
    f, other = scene.face(12, -8, 16, -5), scene.face(18, -9, 24, -4, z=z)
    moves = scene.drag([], [f], (16, -5, 0), (17, -5, 0), (18.05, -4.05, 0))  # the mouse just inside the other's corner
    assert went(moves, (2, 1, 0), of={f"model {f}"}) and "Endpoint" in said(scene.win)
    assert not moves[f"model {other}"].any()


@pytest.mark.parametrize("z", [0.006, 2.0])
def test_a_map_photo_is_open_ground(scene, tmp_path, z):
    m = photo(scene.prj, tmp_path)
    scene.prj.set_model_locked([m.id], True)
    f = scene.face(4, -8, 8, -5, z=z)  # (0.006: as one drawn on the photo is)
    moves = scene.drag([], [f], (6, -6, z), (6, -10, z))
    assert went(moves, (0, -4, 0), of={f"model {f}"}) and "Snapped 3D" not in said(scene.win)


def test_a_face_still_goes_onto_a_roof(scene):
    f = scene.face(4, -8, 8, -5)
    moves = scene.drag([], [f], (6, -6, 0), (6, -4, 0), (5, 3, 3))
    assert np.allclose(moves[f"model {f}"], (-1, 9, 3), atol=0.02) and "Snapped 3D to" in said(scene.win)
    scene.prj.undo()
    scene.shown(None)
    moves = scene.drag([], [f], (6, -6, 0), (5, 3, 3), (6, -8, 0))  # and off it again: on the ground
    assert went(moves, (0, -2, 0), of={f"model {f}"})


def test_a_face_snaps_to_corners_and_axes_as_a_house_does(scene):
    win, f = scene.win, scene.face(12, -8, 16, -5)
    name = f"model {f}"
    moves = scene.drag([], [f], (12.001, -5.001, 0), (10.1, -0.08, 0))  # near the house's corner
    assert went(moves, (-2, 5, 0), of={name}) and "Endpoint" in said(win)
    scene.prj.undo()
    scene.shown(None)
    moves = scene.drag([], [f], (14, -6, 0), (14.05, -10, 0))  # hardly off its axis
    assert abs(moves[name][0]) < 1e-9 and moves[name][1] < -3.9 and "Green Axis" in said(win)
    scene.prj.undo()
    scene.shown(None)
    win.ortho_on = True
    try:
        assert went(scene.drag([], [f], (14, -6, 0), (14.6, -10, 0)), (0, -4, 0), of={f"model {f}"})
    finally:
        win.ortho_on = False


def test_real_models_and_leaning_faces_still_move_in_3d(scene):
    upright = scene.face(4, 0, 8, 2, up=(0, -1, 0))
    scene.prj.move_items([], [upright], 0, -6, 0)
    flat, crate = scene.face(12, -8, 16, -5), box_model(scene.prj, box(14, -4, 16, -2), 0, 1).id
    scene.shown(None)
    middle = np.asarray(scene.prj.model(upright).bounds()).mean(axis=0)
    for mids, at in (([crate], (15, -4, 0.5)), ([crate, flat], (15, -4, 0.5)), ([upright], middle)):
        moves = scene.drag([], mids, at, np.add(at, (0, 0, 2)), eye="low")
        assert all(1.8 < moves[f"model {i}"][2] < 2.2 for i in mids) and said(scene.win).startswith("Free 3D move")
        scene.prj.undo()
        scene.shown(None)


def test_a_locked_house_does_not_hold_a_model_down(scene):
    from postterra_sketchmapper.ui.freemove_tools import follows_mouse

    prj, crate, f = scene.prj, box_model(scene.prj, box(14, -4, 16, -2), 0, 1).id, scene.face(12, -8, 16, -5)
    assert follows_mouse(prj, [scene.house], [crate]) == follows_mouse(prj, [scene.house], [f]) == "ground"
    prj.set_group_locked(prj.make_group([scene.house], []).id, True)
    assert follows_mouse(prj, [scene.house], [crate]) == "3d" and follows_mouse(prj, [scene.house], [f]) == "level"


# ------------------------------------------------------------------------------------------------ up on purpose
def test_alt_and_the_up_arrow_lift_what_lies_on_the_ground(scene):
    win, f, mids = scene.win, scene.face(12, -8, 16, -5), scene.door()
    scene.shown(None)
    for bids, items, at in (([], [f], (14, -6, 0)), ([scene.house], mids, (8, 0, 2))):
        things = {f"model {i}" for i in items} | {f"house {i}" for i in bids}
        scene.held["alt"] = True
        moves = scene.drag(bids, items, at, np.add(at, (0, 0, 2)))
        scene.held["alt"] = False
        assert went(moves, (0, 0, 2), of=things, near=0.02) and "(Alt)" in said(win)
        scene.prj.undo()
        scene.shown(None)
        moves = scene.drag(bids, items, at, np.add(at, (0, 0, 2)),
                           before=lambda: win._drag["lock"] == "z" or win.arrow_lock(Qt.Key_Up))
        assert went(moves, (0, 0, 2), of=things, near=0.02)
        scene.prj.undo()
        scene.shown(None)


def test_typed_values_and_copies_work_on_the_ground(scene, monkeypatch):
    win, prj, f = scene.win, scene.prj, scene.face(12, -8, 16, -5)
    name = f"model {f}"
    was = scene.where()[name]
    scene.drag([], [f], (14, -6, 0), (14, -9, 0))
    win._cmd_submit("5")
    assert np.allclose(scene.where()[name] - was, (0, -5, 0), atol=1e-6)
    win._cmd_submit("1,-2,0.5")
    assert np.allclose(scene.where()[name] - was, (1, -2, 0.5), atol=1e-6)
    win._cmd_submit("z=3")
    assert np.allclose(scene.where()[name][2], 3.0)
    assert went(scene.drag([], [f], (15, -8, 3), (15, -10, 3)), (0, -2, 0), of={name})  # level up there too
    n = len(prj.models)
    monkeypatch.setattr(win, "_copy_force", True)  # Ctrl
    scene.drag([], [f], (15, -10, 3), (15, -16, 3))
    copy = prj.models[-1]
    assert len(prj.models) == n + 1 and np.allclose(copy.bounds()[0] - scene.where()[name], (0, -6, 0), atol=2e-3)


def test_in_the_plan_a_face_moves_flat(scene, monkeypatch):
    f, seen = scene.face(4, -8, 8, -5, z=4.0), []

    def plan():
        seen.append(scene.win._drag["last"][2])
        monkeypatch.setattr(scene.win, "_in_plan", lambda x, y: True)

    moves = scene.drag([], [f], (6, -6, 4), (5, 1, 4), before=plan)
    assert seen[0] == pytest.approx(-1, abs=0.01)  # in the 3D view the mouse is on the roof there
    assert went(moves, (-1, 7, 0), of={f"model {f}"})


def test_a_house_with_its_terrace_stops_at_another_house(scene):
    scene.prj.add_building(box(0, -12, 10, -8), 3, base_z=0.0)
    f = scene.face()
    moves = scene.drag([scene.house], [f], (8, 0, 2), (8, -9, 2))
    assert went(moves, (0, -5, 0), of={f"house {scene.house}", f"model {f}"}, near=0.02)
    assert "Stopped at" in said(scene.win)


# ------------------------------------------------------------------------------------------------ the code itself
def test_nothing_is_defined_twice_in_one_place():
    """The later definition silently replaces the earlier one: so the doors' own rule was lost (opening_fit._copies).
    Setters, overloads and the branches of an if or a try are fine."""
    known = {("ui/tray.py", "_fill_display")}  # its first one (the Lighting panel fills itself) never runs
    root, twice = Path(postterra_sketchmapper.__file__).parent, set()
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8-sig")
        names = re.findall(r"^( *)(?:async def|def|class) (\w+)", text, re.M)
        if "third_party" in path.parts or len(names) == len(set(names)):  # (reading all of the code takes 10 s)
            continue
        for node in ast.walk(ast.parse(text)):
            for part in ("body", "orelse", "finalbody"):
                seen, block = set(), getattr(node, part, None)
                for d in block if isinstance(block, list) else ():
                    if not isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or any(
                            ast.unparse(k).endswith((".setter", ".getter", ".deleter", "overload"))
                            for k in d.decorator_list):
                        continue
                    if d.name in seen:
                        twice.add((path.relative_to(root).as_posix(), d.name))
                    seen.add(d.name)
    assert twice <= known, sorted(twice - known)
