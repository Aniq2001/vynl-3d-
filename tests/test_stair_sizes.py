"""Stair and ladder sizes (design_sizes.py, designs.py, ui/sizes_editor.py): the climb, steps and riser, the step
and overall width, a spiral's tread and turn stay consistent; the ladder and the open stairs are built from them;
a placed copy takes new sizes in Entity Info (one undo step, saved, paint and textures kept, faces outwards)."""
import math
import random
from collections import Counter

import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import box

from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import design_sizes as dz
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project

STAIRS = sorted(ds.LINKED)


def _prj():
    prj = Project()
    prj.new_scene()
    return prj


def _V(parts):
    return np.vstack([p.vertices for p in parts])


def _closed_and_outwards(parts):
    for p in parts:
        V, F = np.asarray(p.vertices, float), np.asarray(p.faces)
        uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
        F = inv.ravel()[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
        assert all(edges[(b, a)] == k for (a, b), k in edges.items()), p.name
        t = uniq[F]
        assert np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() > 0, p.name


# --------------------------------------------------------------------------- sizes that hang together
def test_the_stairs_and_the_ladder_have_their_sizes():
    keys = {d.key for d in ds.in_category("Stairs")}
    assert {"stairs_straight", "stairs_open", "ladder", "stairs_spiral"} <= keys
    assert {"stairs_straight", "stairs_open", "stairs_l", "stairs_u", "stairs_spiral", "stairs_entrance",
            "ladder"} == ds.LINKED
    for key in ds.LINKED:
        names = {p.key for p in ds.design(key).params}
        assert {"height", "steps", "riser"} <= names, key
    assert {"width", "side", "overall", "going", "tread", "string_d", "rail_h", "rail"} <= {
        p.key for p in ds.design("stairs_open").params}
    assert {"width", "side", "overall", "going", "tread", "angle", "rail_h"} <= {
        p.key for p in ds.design("ladder").params}
    assert {"radius", "width", "overall", "post", "turn", "going", "tread"} <= {
        p.key for p in ds.design("stairs_spiral").params}


def test_typing_the_riser_keeps_the_climb_and_gives_the_steps():
    d = ds.design("stairs_straight")
    v = dz.settle(d, dict(d.values(), height=3.0, riser=0.18), "riser")
    assert v["steps"] == 17 and v["height"] == 3.0 and v["riser"] == pytest.approx(3.0 / 17)
    v = dz.settle(d, dict(v, height=3.5), "height")  # the climb typed: the riser stays near, the steps follow
    assert v["steps"] == round(3.5 / (3.0 / 17)) and v["riser"] * v["steps"] == pytest.approx(3.5)
    v = dz.settle(d, dict(v, steps=22), "steps")  # the steps typed: the climb stays
    assert v["height"] == 3.5 and v["riser"] == pytest.approx(3.5 / 22)
    v = dz.settle(d, dict(v, steps=60), "steps")  # 60 steps would make the riser too low: as many as can be
    assert v["riser"] >= ds.design("stairs_straight").params[3].lo - 1e-9 and v["steps"] == 35


def test_the_overall_width_is_the_steps_and_both_sides():
    d = ds.design("ladder")
    v = dz.settle(d, dict(d.values(), overall=0.8), "overall")
    assert v["width"] == pytest.approx(0.8 - 2 * 0.06) and v["overall"] == pytest.approx(0.8)
    v = dz.settle(d, dict(v, side=0.1), "side")
    assert v["overall"] == pytest.approx(v["width"] + 0.2)
    sp = ds.design("stairs_spiral")
    v = dz.settle(sp, dict(sp.values(), overall=3.0), "overall")
    assert v["radius"] == pytest.approx(1.5) and v["width"] == pytest.approx(1.5 - 0.09)
    v = dz.settle(sp, dict(v, width=1.0), "width")
    assert v["radius"] == pytest.approx(1.09) and v["overall"] == pytest.approx(2.18)
    turn = v["turn"]
    v2 = dz.settle(sp, dict(v, going=0.3), "going")  # the tread on the walk line typed: the turn follows
    assert v2["turn"] > turn and v2["going"] == pytest.approx(math.radians(v2["turn"]) * dz.walk_radius(v2) / 16)
    v3 = dz.settle(sp, dict(v2, steps=20), "steps")  # the turn stays, the tread follows
    assert v3["turn"] == v2["turn"] and v3["going"] < v2["going"]


def test_settled_sizes_are_consistent_and_in_range_whatever_is_typed():
    rnd = random.Random(7)
    for key in STAIRS:
        d = ds.design(key)
        for _ in range(60):
            p = rnd.choice(d.params)
            v = dz.settle(d, dict(d.values(), **{p.key: rnd.uniform(p.lo - 1, p.hi + 1)}), p.key)
            for q in d.params:
                assert q.lo - 1e-9 <= v[q.key] <= q.hi + 1e-9, (key, p.key, q.key, v[q.key])
            assert v["steps"] == int(v["steps"]) and v["riser"] * v["steps"] == pytest.approx(v["height"])
            if "overall" in v and "side" in v:
                assert v["overall"] == pytest.approx(v["width"] + 2 * v["side"])
            if "radius" in v:
                assert v["overall"] == pytest.approx(2 * v["radius"])
            assert d.values(v) == pytest.approx(v)  # what was settled stays as it is


def test_sizes_saved_before_keep_their_stairs():
    """Components saved before these sizes existed: the same steps as the old code drew."""
    old_l = ds.design("stairs_l").values(ds.values_from("width=1.1;height=3;going=0.28"))
    assert old_l["steps"] == 18  # max(4, round(3 / 0.17))
    old_e = ds.design("stairs_entrance").values(ds.values_from("width=3;steps=5;going=0.35;riser=0.17;landing=1.5"))
    assert old_e["steps"] == 5 and old_e["riser"] == pytest.approx(0.17) and old_e["height"] == pytest.approx(0.85)
    old_s = ds.design("stairs_spiral").values(ds.values_from("radius=1.4;height=3;steps=16"))
    assert old_s["steps"] == 16 and old_s["turn"] == 360 and old_s["post"] == pytest.approx(0.18)


# --------------------------------------------------------------------------- the models from the sizes
def test_the_ladder_is_built_from_its_sizes():
    v = ds.design("ladder").values({"height": 2.4, "riser": 0.3, "angle": 90, "rail_h": 0.0})
    parts = {p.name: p for p in ds.build("ladder", v)}
    assert set(parts) == {"Ladder stiles", "Ladder rungs"}
    rungs = parts["Ladder rungs"].vertices
    tops = sorted({round(z, 4) for z in rungs[:, 2]})
    assert len(tops) == 2 * 8  # 8 rungs (2.4 / 0.3), each with a bottom and a top
    assert np.allclose(tops[1::2], np.arange(1, 9) * 0.3)
    assert _V(parts.values())[:, 2].max() == pytest.approx(2.4, abs=1e-6)  # stiles stop at the top rung
    assert np.ptp(_V(parts.values())[:, 0]) == pytest.approx(v["overall"])
    lean = ds.build("ladder", dict(v, angle=75, rail_h=0.9))
    V = _V(lean)
    assert V[:, 1].max() == pytest.approx(3.3 / math.tan(math.radians(75)), abs=0.05) and V[:, 2].max() > 3.2


def test_open_stairs_have_treads_and_stringers_of_their_sizes():
    v = ds.design("stairs_open").values({"height": 2.8, "steps": 16, "tread": 0.05, "side": 0.08, "width": 1.0})
    parts = {p.name: p for p in ds.build("stairs_open", v)}
    treads = parts["Open stairs treads"].vertices
    assert len({round(z, 4) for z in treads[:, 2]}) == 2 * 16
    assert np.ptp(treads[:, 0]) == pytest.approx(1.0)
    strings = parts["Open stairs stringers"].vertices
    assert np.ptp(strings[:, 0]) == pytest.approx(1.0 + 2 * 0.08)  # outside the treads: the overall width
    thin = [z for z in sorted({round(z, 4) for z in treads[:, 2]})]
    assert thin[1] - thin[0] == pytest.approx(0.05)


def test_rails_follow_their_sizes_or_go():
    high = _V(ds.build("stairs_straight", {"height": 3.0, "rail_h": 1.1}))[:, 2].max()
    assert high == pytest.approx(3.0 + 1.1 + 0.05)
    none = ds.build("stairs_straight", {"height": 3.0, "rail_h": 0.0})
    assert [p.name for p in none] == ["Straight stairs concrete"]
    thick = ds.build("stairs_straight", {"rail": 0.1})
    rail = next(p for p in thick if p.name.endswith("railing")).vertices
    assert _V(thick)[:, 2].max() == pytest.approx(3.0 + 0.9 + 0.1)
    assert rail[:, 0].max() <= 1.2 / 2 + 1e-9  # still over the steps


@pytest.mark.parametrize("key", STAIRS + ["ramp"])
def test_every_size_at_its_ends_is_closed_and_outwards(key):
    d = ds.design(key)
    for vals in ({p.key: p.lo for p in d.params}, {p.key: p.hi for p in d.params}, None):
        _closed_and_outwards(ds.build(key, vals))


def test_the_summary_says_what_the_sizes_come_to():
    text = dz.summary("stairs_straight")
    assert text.startswith("18 steps of 167 mm") and "pitch 31°" in text and "comfortable" in text
    assert "footprint 1.20 × 5.04 m" in text
    assert "long stride" in dz.summary("stairs_straight", {"riser": 0.22, "going": 0.4, "height": 2.2})
    assert dz.summary("ladder").startswith("10 rungs 300 mm apart") and "leans 0.80 m" in dz.summary("ladder")
    assert "upright" in dz.summary("ladder", {"angle": 90})
    assert "360° turn" in dz.summary("stairs_spiral")
    assert dz.summary("ramp") == "" and dz.summary("tree_round") == ""
    assert dz.summary("stairs_straight", None, 2.0).startswith("18 steps of 333 mm")


# --------------------------------------------------------------------------- new sizes for a placed copy
def test_a_placed_copy_takes_new_sizes_in_one_undo_step_and_saves(tmp_path):
    prj = _prj()
    g, m = ds.place_model(prj, "stairs_straight", (5.0, 2.0, 0.0), turn_deg=30)
    info = dz.sized_copy(prj, g.id)
    assert info.design.key == "stairs_straight" and info.copies == 1 and info.scale == pytest.approx(1.0)
    n = len(prj._undo)
    axes = g.matrix.copy()
    dz.resize(prj, g.id, {"riser": 0.18})
    assert len(prj._undo) == n + 1 and np.allclose(g.matrix, axes)  # one undo step, in the same place
    cd = prj.definition(g.definition)
    v = ds.values_from(cd.attributes["values"])
    assert v["steps"] == 17 and v["height"] == 3.0 and v["riser"] == pytest.approx(3 / 17, abs=1e-5)
    assert cd.description.endswith(cd.attributes["size"])
    model = prj.model(g.models[0])
    assert model.bounds()[1][2] == pytest.approx(3.0 + 0.95, abs=1e-6)
    _closed_and_outwards(model.parts)
    assert dz.sized_copy(prj, g.id).values["steps"] == 17
    path = tmp_path / "stairs.ptsm"
    prj.save(str(path))
    back = Project.open(str(path))
    gb = next(x for x in back.groups if x.definition)
    assert dz.sized_copy(back, gb.id).values["steps"] == 17  # the sizes come back with the file
    assert prj.undo() and dz.sized_copy(prj, g.id).values["steps"] == 18
    assert prj.redo() and dz.sized_copy(prj, g.id).values["steps"] == 17
    same = dz.resize(prj, g.id, {"riser": 3 / 17})
    assert same.id == g.id and len(prj._undo) == n + 1  # nothing changed: no undo step


def test_one_copy_or_every_copy():
    prj = _prj()
    g1, _ = ds.place_model(prj, "ladder", (0.0, 0.0, 0.0))
    g2, _ = ds.place_model(prj, "ladder", (3.0, 0.0, 0.0))
    g3, _ = ds.place_model(prj, "ladder", (6.0, 0.0, 0.0))
    assert g1.definition == g2.definition == g3.definition and dz.sized_copy(prj, g1.id).copies == 3
    dz.resize(prj, g1.id, {"height": 4.5})  # only this one: a component of its own
    assert g1.definition != g2.definition == g3.definition
    assert dz.sized_copy(prj, g1.id).values["steps"] == 15 and dz.sized_copy(prj, g2.id).values["steps"] == 10
    dz.resize(prj, g2.id, {"overall": 0.7}, every=True)
    for g in (g2, g3):
        v = dz.sized_copy(prj, g.id).values
        assert v["overall"] == pytest.approx(0.7) and v["width"] == pytest.approx(0.58)
    assert dz.sized_copy(prj, g1.id).values["overall"] == pytest.approx(0.57)


def test_a_scaled_copy_shows_and_takes_its_sizes_as_drawn():
    prj = _prj()
    g, _ = ds.place_model(prj, "stairs_straight", (0.0, 0.0, 0.0), scale=1.5)
    info = dz.sized_copy(prj, g.id)
    assert info.scale == pytest.approx(1.5) and info.values["height"] == pytest.approx(4.5)
    dz.resize(prj, g.id, {"height": 6.0})
    info = dz.sized_copy(prj, g.id)
    assert info.values["height"] == pytest.approx(6.0) and info.own["height"] == pytest.approx(4.0)
    assert prj.model(g.models[0]).bounds()[1][2] == pytest.approx((4.0 + 0.95) * 1.5, abs=1e-6)


def test_paint_and_textures_are_kept():
    prj = _prj()
    g, m = ds.place_model(prj, "stairs_open", (0.0, 0.0, 0.0))  # real textures
    other, _ = ds.place_model(prj, "stairs_open", (4.0, 0.0, 0.0))
    names = [p.name for p in m.parts]
    i = names.index("Open stairs treads")
    dm.paint_part(prj, m.id, i, colour=(180, 40, 40))  # this copy's treads painted red
    picture = np.full((8, 8, 3), 90, np.uint8)
    picture[::2] = 200
    j = names.index("Open stairs stringers")
    dm.paint_part(prj, m.id, j, image=picture, tile=(0.5, 0.25))
    dz.resize(prj, g.id, {"steps": 20})
    new = prj.model(g.models[0])
    parts = {p.name: p for p in new.parts}
    assert parts["Open stairs treads"].image is None and tuple(parts["Open stairs treads"].color) == (180, 40, 40)
    st = parts["Open stairs stringers"]
    assert st.image is picture and dz.tile_of(st) == pytest.approx((0.5, 0.25))
    rail = parts["Open stairs railing"]
    assert rail.image is not None and dm.made_here(rail.image) is not None  # its real texture, unpainted
    assert len({round(z, 4) for z in parts["Open stairs treads"].vertices[:, 2]}) == 2 * 20
    _closed_and_outwards(new.parts)
    o = prj.model(other.models[0])  # the other copy: its own sizes and look
    assert len({round(z, 4) for z in next(p for p in o.parts if p.name.endswith("treads")).vertices[:, 2]}) == 34
    plain, pm = ds.place_model(prj, "ladder", (9.0, 0.0, 0.0), textured=False)
    dz.resize(prj, plain.id, {"angle": 90})
    assert all(p.image is None for p in prj.model(plain.models[0]).parts)  # plain colours stay plain


def test_only_placed_designs_drawn_from_sizes_take_new_sizes():
    prj = _prj()
    b = prj.add_building(box(0, 0, 10, 8), 6.0)
    door = ds.place_in_wall(prj, "door_panel", b.id, (5.0, 0.0, 1.0), (0.0, -1.0, 0.0))[1]
    assert dz.sized_copy(prj, door.id) is None  # cut into a wall: not here
    tree, _ = ds.place_model(prj, "tree_round", (20.0, 0.0, 0.0))
    assert dz.sized_copy(prj, tree.id) is not None  # any model design can
    g, _ = ds.place_model(prj, "stairs_l", (30.0, 0.0, 0.0))
    prj.set_group_locked(g.id, True)
    with pytest.raises(ValueError):
        dz.resize(prj, g.id, {"height": 4.0})
    with pytest.raises(ValueError):
        dz.resize(prj, 9999, {"height": 4.0})


# --------------------------------------------------------------------------- the panels
def _settle(n=6):
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


def test_the_designs_panel_keeps_the_stair_sizes_together(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    panel.pick("stairs_straight")
    b = panel.boxes
    assert b["steps"].value() == 18 and b["riser"].value() == pytest.approx(0.167)
    assert not b["riser"].keyboardTracking() and b["width"].keyboardTracking()
    assert panel.size_note is not None and panel.size_note.text().startswith("18 steps of 167 mm")
    b["riser"].setValue(0.18)  # the riser typed: 17 steps of 176 mm
    assert b["steps"].value() == 17 and b["riser"].value() == pytest.approx(0.176)
    assert panel.size_note.text().startswith("17 steps of 176 mm")
    b["height"].setValue(4.0)
    assert b["steps"].value() == 23 and b["riser"].value() == pytest.approx(4.0 / 23, abs=5e-4)
    assert panel.values_for("stairs_straight")["steps"] == 23
    panel.pick("ladder")
    panel.boxes["overall"].setValue(0.8)
    assert panel.boxes["width"].value() == pytest.approx(0.68)
    panel.pick("stairs_straight")  # the sizes set are kept
    assert panel.boxes["steps"].value() == 23
    panel.pick("door_panel")
    assert panel.size_note is None
    panel.deleteLater()


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1800, 1000)
    w.show()
    _settle()
    yield w
    card = getattr(w, "_design_preview", None)
    if card is not None:
        card.release()
    w._may_close = lambda: True
    w.close()


def test_enter_in_a_size_box_takes_the_size_not_the_selected_group(win):
    """The window's Enter (Finish polygon, which opens the selected group) took Enter from the size boxes: what was
    typed was dropped and the stairs just placed opened for editing."""
    g, _ = ds.place_model(win.project, "stairs_straight", (0.0, 0.0, 0.0))
    win._after_model_change()
    win.select_group(g.id)
    win.open_panel("designs")
    _settle()
    win.refresh()  # (the tray's own timer does this in the app: the panel shows the selected stairs' sizes)
    panel = win.designs_panel
    panel.select("stairs_straight")
    box_ = panel.boxes["riser"]
    box_.selectAll()
    QTest.keyClicks(box_, "0.18")
    QTest.keyClick(box_, Qt.Key_Return)
    _settle()
    win.refresh()
    _settle()
    assert panel.boxes["riser"].value() == pytest.approx(0.176) and panel.boxes["steps"].value() == 17
    assert win.edit_path == []
    assert dz.sized_copy(win.project, g.id).own["steps"] == 17  # (the selected stairs took it: design_edit)


def _edit_bar(win):
    win.refresh()
    _settle()
    return getattr(win.designs_panel, "edit_bar", None)


def test_the_designs_panel_edits_the_selected_stairs(win):
    """Select placed stairs with the Designs panel open: the panel shows its sizes and Scale; Step height, then
    Apply to the selected, draws it again in one undo step, its Scale and its foot kept."""
    prj = win.project
    g, _ = ds.place_model(prj, "stairs_straight", (4.0, 2.0, 0.0), scale=1.75)
    win._after_model_change()
    win.open_panel("designs")
    win.select_group(g.id)
    bar = _edit_bar(win)
    panel = win.designs_panel
    assert bar is not None and bar.isVisibleTo(panel) and bar.info.gid == g.id
    assert panel.key == "stairs_straight" and panel.scale() == pytest.approx(1.75)
    assert panel.boxes["steps"].value() == 18 and panel.boxes["riser"].value() == pytest.approx(3 / 18, abs=1e-3)
    assert "editing the selected straight stairs" in bar.label.text().lower()
    assert not bar.apply_btn.isEnabled()  # nothing changed yet
    foot = np.array(g.matrix)[:3, 3].copy()
    n = len(prj._undo)
    panel.set_step_height(130)  # taller steps: the climb stays, fewer steps
    steps = int(panel.boxes["steps"].value())
    assert steps < 18 and bar.apply_btn.isEnabled()
    bar.apply_btn.click()
    _settle()
    info = dz.sized_copy(prj, g.id)
    assert info.own["steps"] == steps and info.own["height"] == pytest.approx(3.0)
    assert info.scale == pytest.approx(1.75) and len(prj._undo) == n + 1
    assert np.allclose(np.array(prj.group(g.id).matrix)[:3, 3], foot)
    assert set(win.selected_models) == set(prj.group(g.id).models)  # still selected
    bar = _edit_bar(win)
    assert bar.info.own["steps"] == steps and not bar.apply_btn.isEnabled()
    assert prj.undo() and dz.sized_copy(prj, g.id).own["steps"] == 18


def test_the_designs_panel_scale_redraws_only_the_selected_copy(win):
    prj = win.project
    g1, _ = ds.place_model(prj, "tree_round", (0.0, 0.0, 0.0), scale=1.5)
    g2, _ = ds.place_model(prj, "tree_round", (9.0, 0.0, 0.0), scale=1.5)
    win._after_model_change()
    win.open_panel("designs")
    win.select_group(g1.id)
    bar = _edit_bar(win)
    panel = win.designs_panel
    assert panel.key == "tree_round" and panel.scale() == pytest.approx(1.5)
    assert bar.every.isVisibleTo(panel) and bar.every.text() == "All 2 copies"
    before = [m.color for m in (prj.model(i) for i in g1.models)]
    n = len(prj._undo)
    panel.set_scale(2.0)
    assert bar.apply_btn.isEnabled()
    bar.apply_btn.click()
    _settle()
    assert dz.sized_copy(prj, g1.id).scale == pytest.approx(2.0)
    assert dz.sized_copy(prj, g2.id).scale == pytest.approx(1.5)  # the other copy keeps its own
    assert g1.definition == g2.definition and len(prj._undo) == n + 1  # same sizes: still one component
    assert [m.color for m in (prj.model(i) for i in prj.group(g1.id).models)] == before
    assert prj.undo() and dz.sized_copy(prj, g1.id).scale == pytest.approx(1.5)


def test_the_designs_panel_changes_every_ladder(win):
    prj = win.project
    g1, _ = ds.place_model(prj, "ladder", (0.0, 0.0, 0.0))
    g2, _ = ds.place_model(prj, "ladder", (3.0, 0.0, 0.0), scale=1.2)
    win._after_model_change()
    win.open_panel("designs")
    win.select_group(g1.id)
    bar = _edit_bar(win)
    panel = win.designs_panel
    panel.boxes["angle"].setValue(90.0)
    bar.every.setChecked(True)
    bar.apply_btn.click()
    _settle()
    for g in (g1, g2):
        assert dz.sized_copy(prj, g.id).own["angle"] == 90.0
    assert dz.sized_copy(prj, g2.id).scale == pytest.approx(1.2)


def test_placing_a_new_design_is_not_editing_the_selected_one(win):
    prj = win.project
    g, _ = ds.place_model(prj, "stairs_spiral", (0.0, 0.0, 0.0))
    b = prj.add_building(box(20, 0, 30, 8), 6.0)
    win._after_model_change()
    win.open_panel("designs")
    win.select_group(g.id)
    bar = _edit_bar(win)
    assert bar.isVisibleTo(win.designs_panel)
    win.designs_panel.pick("stairs_straight")  # a tile: the panel is for the next one
    assert bar.isHidden()
    assert _edit_bar(win).isHidden() and win.click_mode == "design"
    win.set_mode("select")
    win.select_none()  # nothing selected: nothing to edit
    assert _edit_bar(win).isHidden()
    win._after_model_change(select=[b.id])  # a building: nothing to edit
    assert _edit_bar(win).isHidden()
    win.select_group(g.id)
    assert _edit_bar(win).isVisibleTo(win.designs_panel) and win.designs_panel.key == "stairs_spiral"
    win.designs_panel.show_kind("Doors")  # another design on show: not the selected copy's sizes
    assert win.designs_panel.edit_bar.isHidden()


def _editor(win):
    win._fill_entity()
    return win.findChild(QtWidgets.QFrame, "DesignSizes")


def test_entity_info_shows_the_sizes_and_applies_them(win):
    from postterra_sketchmapper.ui.sizes_editor import SizesEditor

    prj = win.project
    g, _ = ds.place_model(prj, "stairs_spiral", (0.0, 0.0, 0.0))
    win._after_model_change()
    win.open_panel("entity")
    win.select_group(g.id)
    _settle()
    ed = _editor(win)
    assert isinstance(ed, SizesEditor) and ed.boxes["steps"].value() == 16
    assert not ed.apply_btn.isEnabled() and "360° turn" in ed.note.text()
    ed.boxes["overall"].setValue(2.6)  # the diameter typed: the radius and step width follow
    assert ed.boxes["radius"].value() == pytest.approx(1.3) and ed.boxes["width"].value() == pytest.approx(1.21)
    ed.boxes["riser"].setValue(0.2)
    assert ed.boxes["steps"].value() == 15 and ed.apply_btn.isEnabled()
    n = len(prj._undo)
    ed.apply()
    _settle()
    assert len(prj._undo) == n + 1
    info = dz.sized_copy(prj, g.id)
    assert info.values["steps"] == 15 and info.values["radius"] == pytest.approx(1.3)
    assert set(win.selected_models) == set(g.models)  # still selected
    ed2 = _editor(win)
    assert ed2 is not None and ed2.boxes["steps"].value() == 15 and not ed2.apply_btn.isEnabled()
    win.undo_act.trigger()
    _settle()
    assert dz.sized_copy(prj, g.id).values["steps"] == 16


def test_entity_info_offers_all_copies(win):
    prj = win.project
    g1, _ = ds.place_model(prj, "stairs_entrance", (0.0, 0.0, 0.0))
    g2, _ = ds.place_model(prj, "stairs_entrance", (6.0, 0.0, 0.0))
    win._after_model_change()
    win.open_panel("entity")
    win.select_group(g1.id)
    _settle()
    ed = _editor(win)
    assert ed.every is not None and ed.every.text() == "All 2 copies"
    ed.every.setChecked(True)
    ed.boxes["height"].setValue(0.9)  # climb typed: 6 steps of 150 mm
    assert ed.boxes["steps"].value() == 6
    ed.boxes["side"].setValue(0.0)  # no side walls
    assert ed.boxes["overall"].value() == pytest.approx(ed.boxes["width"].value())
    QTest.keyClick(ed.boxes["height"], Qt.Key_Return)  # Enter applies (and is not the window's Enter)
    _settle()
    assert win.edit_path == []
    for g in (g1, g2):
        v = dz.sized_copy(prj, g.id).values
        assert v["steps"] == 6 and v["side"] == 0.0
    assert g1.definition == g2.definition
    assert not any(p.name.endswith("concrete") for p in prj.model(g2.models[0]).parts)  # (side walls gone)
