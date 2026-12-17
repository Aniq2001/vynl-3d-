"""Components with options: formulas, rules, copies with their own values, undo, saving."""
import numpy as np
import pytest
from shapely import box

from postterra_sketchmapper import component_options as co
from postterra_sketchmapper.formulas import Formula, FormulaError, is_name
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project


def block(prj, name, size, at, colour=(200, 180, 160)):
    """A model: a box of *size* with its low corner at *at*."""
    x, y, z = size
    V = np.array([(a, b, c) for c in (0, z) for a, b in ((-x / 2, -y / 2), (x / 2, -y / 2), (x / 2, y / 2), (-x / 2, y / 2))])
    F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    F += [t for i in range(4) for t in ((i, (i + 1) % 4, (i + 1) % 4 + 4), (i, (i + 1) % 4 + 4, i + 4))]
    m = np.eye(4)
    m[:3, 3] = np.add(at, (x / 2, y / 2, 0))
    prj.models.append(ModelObject(prj._next_model_id(), name, [MeshPart(V, np.array(F), color=colour)], m))
    return prj.models[-1].id


FENCE = {"options": [{"name": "width", "kind": "length", "value": "2 m"},
                     {"name": "spacing", "kind": "length", "value": 0.95, "label": "Space between posts"},
                     {"name": "high", "kind": "choice", "value": "900 mm", "choices": ["900 mm", "1200 mm"]},
                     {"name": "rail", "kind": "yesno", "value": 1},
                     {"name": "paint", "kind": "material", "value": ""},
                     {"name": "n", "kind": "number", "value": "floor((width - post.size_x) / spacing) + 1", "ask": False}],
         "parts": {"m1": {"size_z": "high", "copies": "n", "gap_x": "(width - size_x) / max(1, copies - 1)"},
                   "m2": {"size_x": "width", "z": "high - 5 cm", "hidden": "not(rail)", "material": "paint"}}}


@pytest.fixture
def fence():
    prj = Project()
    prj.new_scene()
    ids = {block(prj, "Post", (0.1, 0.1, 0.9), (0, 0, 0)), block(prj, "Rail", (2, 0.1, 0.05), (0, 0, 0.85))}
    _d, g = prj.make_component(set(), ids, "Fence")
    keys = co.part_keys(prj.definition("Fence").content)
    spec = {"options": FENCE["options"], "parts": dict(zip(sorted(keys), FENCE["parts"].values()))}
    return prj, g, spec


def items(prj, g, name):
    return [m for m in prj.models if m.id in prj.group_items(g.id)[1] and m.name.split(" ")[0] == name]


# =========================================================================== formulas
@pytest.mark.parametrize("text, want", [
    ("1 + 2 * 3", 7), ("-(2 + 3) ^ 2", -25), ("2 ^ 3 ^ 2", 512), ("900 mm + 10cm", 1.0), ("10 % 4", 2), ("7 / 2", 3.5),
    ("if(width > 2, 3, 2)", 3), ("if(width = 3 , \"a\", \"b\")", "a"), ("min(4, width, 9) + max(1,2)", 5),
    ("round(2.5) + round(1.234, 2)", 4.23), ("floor(2.9) + ceil(2.1)", 5), ("sin(30) + cos(60)", 1.0),
    ("nearest(1.13, 0.25)", 1.25), ("and(1, width > 1, not(0))", 1), ("kind = \"OAK\"", 1), ("kind & \" \" & width", "oak 3"),
    ("=Width*2", 6), ("sqrt(16) - abs(-1)", 3), ("1e3 m", 1000), ("3 <> 3", 0), ("pi > 3", 1), ("--2", 2)])
def test_formulas(text, want):
    got = Formula(text).value({"width": 3.0, "kind": "oak"}.__getitem__)
    assert got == want if isinstance(want, str) else got == pytest.approx(want)


@pytest.mark.parametrize("text", [
    "", "1 +", "(1", "1)", "2 3", "foo(1)", "nothing + 1", "1/0", "sqrt(0-1)", "if(1,2)", "\"a\" + 1", "9^9^9^9", "a.b.c",
    "__import__('os')", "().__class__", "x[0]", "lambda: 1", "(" * 500 + "1" + ")" * 500, "1;2", "min()", "1" + "+1" * 5000,
    "(0-8)^0.5", "10^400"])
def test_wrong_and_nasty_formulas_are_refused_in_words(text):
    with pytest.raises(FormulaError) as e:
        Formula(text).value({"a": 1.0}.__getitem__)
    assert str(e.value) and "Traceback" not in str(e.value)


def test_names():
    assert is_name("width") and is_name("post_2")
    assert not any(map(is_name, ("", "2x", "a b", "min", "mm", "pi", "if", "copy", "a.b", "a" * 50)))


# =========================================================================== the fence
def test_a_fence_gets_its_posts_rail_height_and_colour(fence):
    prj, g, spec = fence
    assert co.set_spec(prj, "Fence", spec) == 1
    assert prj.group(g.id).definition.startswith("Fence (") and len(items(prj, g, "Post")) == 3
    before = len(prj.models)
    name = co.set_values(prj, [g.id], {"width": "5 m", "high": "1200 mm", "paint": "RAL 3000"})
    g = prj.group(g.id)
    posts, rail = items(prj, g, "Post"), items(prj, g, "Rail")
    assert len(posts) == int((5 - 0.1) // 0.95) + 1 == 6 and len(rail) == 1 and len(prj.models) == before + 3
    lo, hi = prj.group_bounds(g.id)
    assert np.allclose(np.subtract(hi, lo), (5, 0.1, 1.2))
    assert sorted(round(m.bounds()[0][0] - lo[0], 4) for m in posts) == pytest.approx(np.arange(6) * 4.9 / 5, abs=1e-3)
    assert rail[0].parts[0].color == (175, 43, 30) or rail[0].parts[0].color[0] > 130
    assert all(p.parts[0] is posts[0].parts[0] for p in posts)  # one shape, drawn six times
    assert co.values_of(prj.definition(name)) == {"width": "5 m", "high": "1200 mm", "paint": "RAL 3000"}
    co.set_values(prj, [g.id], {"width": "5 m", "rail": 0})
    assert not items(prj, g, "Rail") and len(prj.definitions) == 2  # the one nothing uses any more is gone
    prj.undo()
    assert items(prj, prj.group(g.id), "Rail") and prj.group(g.id).definition == name
    prj.undo(), prj.undo()
    assert prj.group(g.id).definition == "Fence" and not co.has_options(prj, prj.definition("Fence"))


def test_other_copies_keep_their_values_and_the_same_values_share(fence):
    prj, g, spec = fence
    co.set_spec(prj, "Fence", spec)
    m = np.eye(4)
    m[0, 3] = 20
    h, k = prj.place_component("Fence", m), prj.place_component("Fence", m @ m)
    co.set_values(prj, [h.id, k.id], {"width": 3})
    assert prj.group(h.id).definition == prj.group(k.id).definition != prj.group(g.id).definition
    assert len(items(prj, prj.group(g.id), "Post")) == 3 and len(items(prj, prj.group(h.id), "Post")) == 4
    assert "Fence" not in prj.purge_definitions() and prj.definition("Fence")
    # taking the options away puts every copy back as it was drawn
    co.set_spec(prj, "Fence", {})
    assert {x.definition for x in prj.groups} == {"Fence"} and len(prj.models) == 6


def test_an_edit_of_the_original_reaches_the_copies_made_from_it(fence):
    prj, g, spec = fence
    co.set_spec(prj, "Fence", spec)
    m = np.eye(4)
    m[1, 3] = 5
    raw = prj.place_component("Fence", m)
    co.follow(prj)
    n = len(prj._undo) if hasattr(prj, "_undo") else 0
    rail = items(prj, raw, "Rail")[0]
    prj.delete_models([rail.id]) if hasattr(prj, "delete_models") else prj.models.remove(rail)
    prj._tidy_groups()
    assert prj.sync_definition(raw.id)
    assert co.follow(prj) == 1 and co.follow(prj) == 0
    assert not items(prj, prj.group(g.id), "Rail") and len(items(prj, prj.group(g.id), "Post")) == 3
    assert n >= 0


def test_wrong_rules_change_nothing(fence):
    prj, g, spec = fence
    co.set_spec(prj, "Fence", spec)
    state = (prj.group(g.id).definition, len(prj.models), len(prj.definitions))
    part = next(iter(spec["parts"]))
    for rule, words in (({"size_x": "0 - 1"}, "more than 0"), ({"copies": "100000"}, "copies"), ({"size_x": "wdth"}, "wdth"),
                        ({"hidden": "1/0"}, "divides by 0"), ({"material": "no such thing"}, "no material"),
                        ({"x": "post.x"}, "depends on itself")):
        bad = {"options": spec["options"], "parts": {part: rule}}
        with pytest.raises(ValueError, match=words):
            co.set_spec(prj, "Fence", bad)
    with pytest.raises(ValueError, match="left to see"):
        co.set_spec(prj, "Fence", {"parts": {k: {"hidden": "1"} for k in spec["parts"]}})
    with pytest.raises(ValueError, match="width"):
        co.set_spec(prj, "Fence", {"options": [{"name": "width", "value": "high"}, {"name": "high", "value": "width"}]})
    for name in ("min", "2x", "copies"):
        with pytest.raises(ValueError):
            co.set_spec(prj, "Fence", {"options": [{"name": name}]})
    with pytest.raises(ValueError):
        co.set_values(prj, [g.id], {"width": "-3"})
    assert state == (prj.group(g.id).definition, len(prj.models), len(prj.definitions))


def test_buildings_groups_and_components_inside_stretch_and_repeat():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 4, 3), 3.0)
    m = block(prj, "Lamp", (0.5, 0.5, 2), (5, 0, 0))
    inner, _g = prj.make_component(set(), {m}, "Lamp")
    _d, g = prj.make_component({b.id}, {m}, "Booth")
    parts = co.parts_of(prj, prj.definition("Booth"))
    assert [p.key[0] for p in parts] == ["a", "b", "g"] and parts[0].size == pytest.approx([5.5, 3, 3])
    spec = {"options": [{"name": "long", "kind": "length", "value": 4}],
            "parts": {parts[1].key: {"size_x": "long", "size_z": "long / 2", "material": "#336699"},
                      parts[2].key: {"x": "long + 1", "copies": "2", "gap_y": "2", "size_z": "size_z * (1 + copy)"}}}
    co.set_spec(prj, "Booth", spec)
    co.set_values(prj, [g.id], {"long": 8})
    g = prj.group(g.id)
    bids, mids = prj.group_items(g.id)
    made = next(x for x in prj.buildings if x.id in bids)
    assert made.polygon.area == pytest.approx(24) and made.roof_z - made.base_z == pytest.approx(4)
    assert prj.building_textures[made.id]["walls"].name == "#336699"
    lamps = sorted((x for x in prj.models if x.id in mids), key=lambda x: x.bounds()[0][1])
    assert [round(x.bounds()[1][2], 3) for x in lamps] == [2, 4]
    assert lamps[1].bounds()[0][:2] == pytest.approx([9, 2], abs=1e-6)
    assert len([x for x in prj.groups if x.definition == "Lamp"]) == 2 and inner.name == "Lamp"


def test_everything_together_and_a_turned_copy():
    prj = Project()
    prj.new_scene()
    m = block(prj, "Box", (1, 2, 3), (0, 0, 0))
    _d, g = prj.make_component(set(), {m}, "Box")
    co.set_spec(prj, "Box", {"options": [{"name": "w", "kind": "length", "value": 1}], "parts": {"all": {"size_x": "w"}}})
    a = np.array([[0, -1, 0, 10], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    h = prj.place_component("Box", a)
    assert prj.group(g.id).definition == "Box"  # as it was drawn: no definition of its own
    co.set_values(prj, [h.id], {"w": 5})
    lo, hi = prj.group_bounds(h.id)
    assert np.allclose(np.subtract(hi, lo), (2, 5, 3))


def test_saved_and_opened_again(fence, tmp_path):
    prj, g, spec = fence
    co.set_spec(prj, "Fence", spec)
    name = co.set_values(prj, [g.id], {"width": 4})
    prj.save(tmp_path / "f.ptsm")
    again = Project.open(tmp_path / "f.ptsm")
    h = next(x for x in again.groups if x.definition)
    assert h.definition == name and co.values_of(again.definition(name)) == {"width": 4}
    assert co.follow(again) == 0
    ids = {m.id for m in again.models}
    assert co.follow(again) == 0 and ids == {m.id for m in again.models}
    co.set_values(again, [h.id], {"width": 2.0})
    assert len(items(again, again.group(h.id), "Post")) == 3
    d = again.definition("Fence")
    d.attributes["options"] = "{nonsense"  # a damaged file: just a plain component
    assert co.spec_of(d) is None and not co.has_options(again, d)


def test_make_unique_parts_ways(fence):
    prj, g, spec = fence
    co.set_spec(prj, "Fence", spec)
    a, b = prj.place_component("Fence"), prj.place_component("Fence")
    nd = prj.make_unique(b.id)
    co.set_spec(prj, nd.name, {"options": [{"name": "w", "value": 1}]})
    assert [o["name"] for o in co.spec_of(prj.definition("Fence"))["options"]][0] == "width"
    co.set_values(prj, [a.id], {"width": 3})
    assert co.original_of(prj, prj.definition(prj.group(a.id).definition)).name == "Fence"


# =========================================================================== in the window
def test_boxes_menu_and_commands(qapp, fence):
    from PySide6 import QtWidgets

    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui.option_boxes import OptionSetupBox, OptionValuesBox

    prj, g, spec = fence
    win = gui.MainWindow()
    win.synchronous = True
    win._may_close = lambda *a: True
    try:
        win.project = prj
        win._after_model_change()
        assert not win.co_options()  # nothing selected: only a hint
        win.select_group(g.id)
        assert not win.co_options() and "no options" in win.statusBar().currentMessage()
        box_ = OptionSetupBox(win, prj, prj.definition("Fence"))
        box_.add()
        assert box_.ok.isEnabled() and box_.spec()["options"][0]["name"] == "width"
        post = next(r for r, p in enumerate(box_.parts) if p.name == "Post")
        box_.rules.item(post, 6).setText("widht / 1")
        assert not box_.ok.isEnabled() and "widht" in box_.said.text()
        box_.rules.item(post, 6).setText("floor(width / 1) + 1")
        box_.rules.item(post, 7).setText("1")
        assert box_.ok.isEnabled() and "width = 2" in box_.said.text()
        assert win.co_setup(box_.spec()) and len(items(prj, prj.group(g.id), "Post")) == 3
        assert win.co_setup(spec)
        original = prj.definition("Fence")
        used = []
        vals = OptionValuesBox(win, prj, original, {"width": "3 m", "rail": 0.0}, 1, used.append)
        assert vals.values() == {"width": "3 m", "rail": 0.0}
        vals.fields["width"].setText("-1")
        assert not vals.ok.isEnabled() and "left to see" in vals.said.text()
        vals.reset()
        assert vals.values() == {} and vals.ok.isEnabled()
        vals.fields["width"].setText("4 m")
        vals.fields["paint"].setEditText("RAL 7016")
        vals._accept()
        assert used == [{"width": "4 m", "paint": "RAL 7016"}]
        win._co_typed("width=5 m, rail=no")
        assert len(items(prj, prj.group(g.id), "Post")) == 6 and not items(prj, prj.group(g.id), "Rail")
        with pytest.raises(RuntimeError, match="no option"):
            win._co_typed("depth=5")
        # an edit of the original reaches this copy, as part of that edit
        raw = prj.place_component("Fence", np.diag([1.0, 1, 1, 1]) + np.eye(4, k=3) * 30)
        win._after_model_change()
        win.open_group(raw.id)
        prj.checkpoint()
        block(prj, "Cap", (0.2, 0.2, 0.1), (30, 0, 0.9))
        win._after_model_change()
        assert items(prj, prj.group(g.id), "Cap")
        edit = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.text().replace("&", "") == "Edit")
        names = [a.text() for a in edit.actions()]
        assert names.index("Component options…") == names.index("Make Unique") + 1
        assert isinstance(box_, QtWidgets.QDialog)
    finally:
        win.close()
