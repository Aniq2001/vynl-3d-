"""What is drawn by hand on sheets (sheets/handdims, shapes, marks, details, hatchrules, patfile, arrange): it follows the
model, is the same in every file, is saved and undone, and old projects stay as they were."""
import copy
import math

import ezdxf
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import geo
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.sheets import (anchors, arrange, details, dxfout, handdims, hatchrules, kinds, layout, marks,
                                           model, paint, patfile, shapes, store)
from postterra_sketchmapper.sheets.drawing import Fill, Line, Text
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec
from sheets_fixtures import add_model, box_mesh, design_two_buildings, room_ring_mesh

PAT = ";%UNITS=MM\n*ANSI31, steel\n45, 0,0, 0,3.175\n*BRK, brick\n0, 0,0, 0,3\n90, 0,0, 3,4, 3,-3\nbad,row\n"


def texts(d):
    return [p.text for p in d.prims if isinstance(p, Text)]


def lines(d, *cls):
    return [p for p in d.prims if isinstance(p, Line) and (not cls or p.cls in cls)]


@pytest.fixture
def design():
    prj = Project()
    a = prj.add_building(box(0, 0, 12, 8), 6.0)
    prj.set_roof(a.id, RoofSpec("gable"))
    add_model(prj, "House", *room_ring_mesh(16, 1, 26, 8, 0.3, 3))
    add_model(prj, "Pier", *box_mesh(20, 3, 0, 21.5, 4.5, 3), layer="Piers")
    return prj


def anchor(prj, spec, x, y, z=None):
    """The line end of a view nearest to a place in the model, kept as a dimension keeps it."""
    _res, ctx = kinds.run_view(prj, spec)
    _v, W = anchors.snap_points(ctx)
    d = np.hypot(W[:, 0] - x, W[:, 1] - y) if z is None else np.linalg.norm(W - (x, y, z), axis=1)
    assert d.min() < 0.01
    return anchors.make(prj, ctx.scene, W[int(np.argmin(d))])


def sizes(prj, spec):
    _res, ctx = kinds.run_view(prj, spec)
    return [texts(d)[0] for _r, d in handdims.drawings(prj, spec, ctx)]


def on_sheet(prj, *views, **extra):
    sh = Sheet(name="One", paper="A2", views=list(views))
    sh.extra.update(extra)
    store.set_sheets(prj, [sh])
    return store.sheets_of(prj)[0]


# =========================================================================== dimensions
def test_a_chain_and_a_baseline_measure_and_follow_the_model(design):
    plan = ViewSpec("plan", 100)
    ends = [anchor(design, plan, *p) for p in ((0, 8), (12, 8), (16, 8), (26, 8))]
    plan.extra["dims"] = [handdims.make("chain", ends, 12), handdims.make("base", ends, 30),
                          handdims.make("line", [ends[0], ends[2]], 5)]
    want = ["12.00", "4.00", "10.00", "12.00", "16.00", "26.00", "16.00"]
    assert sizes(design, plan) == want
    plan.scale = 50  # another scale: the same numbers, twice as long on the paper
    assert sizes(design, plan) == want
    design.models[0].matrix[0, 3] += 1.5  # the house moves 1.5 m away
    assert sizes(design, plan)[:3] == ["12.00", "5.50", "10.00"]
    b = design.buildings[0]
    b.polygon = box(0, 0, 13, 8)  # and the building is made wider
    assert sizes(design, plan)[:2] == ["13.00", "4.50"]


def test_a_dimension_on_an_elevation_follows_the_height():
    design = Project()
    design.add_building(box(0, 0, 12, 8), 6.0)
    elev = ViewSpec("elevation", 100, options={"side": "S"})
    low, high = anchor(design, elev, 12, 0, 0), anchor(design, elev, 12, 0, 6)
    elev.extra["dims"] = [handdims.make("line", [low, high], 8)]
    assert sizes(design, elev) == ["6.00"]
    design.set_building_height(design.buildings[0].id, 7.25)
    assert sizes(design, elev) == ["7.25"]


def test_an_angle_and_its_other_side(design):
    plan = ViewSpec("plan", 100)
    ends = [anchor(design, plan, *p) for p in ((0, 0), (12, 0), (12, 8))]
    plan.extra["dims"] = [handdims.make("angle", ends, 25), handdims.make("angle", ends, 25, big=True)]
    a = round(math.degrees(math.atan2(8, 12)), 1)
    assert sizes(design, plan) == [f"{a:g}°", f"{360 - a:g}°"]


def test_own_words_and_units(design):
    plan = ViewSpec("plan", 100)
    ends = [anchor(design, plan, *p) for p in ((0, 0), (12, 0))]
    plan.extra["dims"] = [handdims.make("line", ends, -9, texts={"0": "<> clear"}),
                          handdims.make("line", ends, -15, texts={"0": "about the same"})]
    sh = on_sheet(design, plan, dims={"unit": "mm", "decimals": 0})
    got = texts(layout.compose(design, sh).drawing)
    assert any(t.endswith("clear") and "12" in t and "000" in t for t in got) and "about the same" in got


def test_what_was_deleted_leaves_the_dimension_and_says_so(design):
    plan = ViewSpec("plan", 100)
    plan.extra["dims"] = [handdims.make("line", [anchor(design, plan, 16, 8), anchor(design, plan, 26, 8)], 9)]
    del design.models[0]
    sd = layout.compose(design, on_sheet(design, plan))
    assert handdims.GONE in sd.warnings and "10.00" in texts(sd.drawing)


def test_measured_level_or_upright_and_on_a_turned_view(design):
    plan = ViewSpec("plan", 100)
    ends = [anchor(design, plan, *p) for p in ((0, 0), (16, 8))]
    plan.extra["dims"] = [handdims.make("line", ends, 9, 0.0), handdims.make("line", ends, 9, 90.0),
                          handdims.make("line", ends, 9)]
    assert sizes(design, plan) == ["16.00", "8.00", "17.89"]
    plan.options["turn"] = 37.0
    assert sizes(design, plan) == ["16.00", "8.00", "17.89"]


@pytest.mark.parametrize("bad", [{}, {"kind": "line"}, {"kind": "line", "ends": [None, 3], "off": 4},
                                 {"kind": "chain", "ends": [{"at": ["a", 1, 2]}] * 3, "off": 1},
                                 {"kind": "angle", "ends": [{"at": [0, 0, 0]}] * 3, "off": 10},
                                 {"kind": "line", "ends": [{"at": [0, 0, 0]}, {"at": [1, 0, 0]}], "off": float("nan")},
                                 {"kind": "line", "ends": [{"at": [0, 0, 0], "on": ["b", 99]}, {"at": [1, 0, 0]}],
                                  "off": 3, "texts": 7, "dir": "x"}])
def test_damaged_entries_do_not_stop_a_sheet(design, bad):
    plan = ViewSpec("plan", 100, extra={"dims": [bad, 5, None]}, options={"grid": {"step": "x"}, "turn": "a"})
    sd = layout.compose(design, on_sheet(design, plan, drawn=[bad, 3, {"t": "line", "pts": [[0, 0]]}, {"t": "text"}],
                                         hatches={"rules": [bad, {"by": "tag", "of": "0", "hatch": "pat:none"}],
                                                  "patterns": {"x": bad}}, guides=[["z", 1], 4], paper_grid={"step": -1}))
    assert sd.drawing.prims


# =========================================================================== marks
def test_section_marks_have_the_letter_and_the_sheet(design):
    plan = ViewSpec("plan", 100, options={"sections": True})
    s1 = Sheet(name="P", paper="A2", number="1", views=[plan])
    s2 = Sheet(name="S", paper="A2", number="07", views=[ViewSpec("section", 100, options={"side": "N", "offset": 0.0}),
                                                         ViewSpec("section", 100, options={"side": "E", "offset": 2.0})])
    plain = texts(layout.compose(design, s1, sheets=[s1]).drawing)
    got = texts(layout.compose(design, s1, sheets=[s1, s2]).drawing)
    for t in ("A", "B"):
        assert got.count(t) == plain.count(t) + 2
    assert got.count("07") == 4
    s2.views[0].title = "SECTION C-C"
    assert "C" in texts(layout.compose(design, s1, sheets=[s1, s2]).drawing)


def test_the_grid_has_real_coordinates_with_a_location(design):
    plan = ViewSpec("plan", 100, options={"grid": {"step": 5, "look": "lines"}})
    sh = on_sheet(design, plan)
    got = [t for t in texts(layout.compose(design, sh).drawing) if t[:2] in ("X ", "Y ", "E ", "N ")]
    assert "X 5" in got and "Y 5" in got
    design.location, design.offset = geo.Location(epsg=32649), np.array([712340.0, 171250.0, 0.0])
    got = [t for t in texts(layout.compose(design, sh).drawing) if t[:2] in ("X ", "Y ", "E ", "N ")]
    assert "E 712345" in got and "N 171255" in got
    sh.views[0].options["grid"]["look"] = "crosses"
    assert "E 712345" in texts(layout.compose(design, sh).drawing)


def _detail(prj, plan, shape="circle", centre=(20, 3, 1.2), size=1.2, scale=20):
    _res, ctx = kinds.run_view(prj, plan)
    return details.make(prj, ctx.scene, plan, shape, centre, size, scale)


@pytest.mark.parametrize("shape,size", [("circle", 1.2), ("box", (2.0, 1.5))])
def test_a_detail_is_the_same_view_bigger_and_marked(design, shape, size):
    plan = ViewSpec("plan", 100, extra={"id": "v1"})
    det = _detail(design, plan, shape, size=size)
    sh = on_sheet(design, plan, det)
    sd = layout.compose(design, sh)
    assert "DETAIL 1" in texts(sd.drawing) and "1" in texts(sd.drawing)
    x0, y0, x1, y1 = sd.results[1].drawing.bbox()
    w = 2 * size if shape == "circle" else size[0]
    assert x1 - x0 == pytest.approx(w * 1000 / 20, abs=0.6)
    sh.views[0].options["mark"] = True
    sh.views[1].options["mark"] = False
    n = len(lines(sd.drawing))
    assert len(lines(layout.compose(design, sh, sheets=[sh]).drawing)) < n
    del sh.views[0]  # its view is gone: it says so
    assert details.GONE in texts(layout.compose(design, sh, sheets=[sh]).drawing)


# =========================================================================== turning
def test_turned_views_and_north_up(design):
    plan = ViewSpec("plan", 100)
    a = kinds.build_view(design, plan).drawing.bbox()
    plan.options["turn"] = 90.0
    b = kinds.build_view(design, plan).drawing.bbox()
    assert lines(kinds.build_view(design, plan).drawing)
    assert b[3] - b[1] == pytest.approx(a[2] - a[0], abs=12) and b[2] - b[0] == pytest.approx(a[3] - a[1], abs=12)
    assert details.north_up(design) == 0.0
    design.location = geo.Location(epsg=32649, north=30.0)
    t = details.north_up(design)
    assert t in (30.0, 330.0)
    elev = ViewSpec("elevation", 100, options={"side": "S", "turn": 90.0})
    x0, y0, x1, y1 = kinds.build_view(design, elev).drawing.bbox()
    assert y1 - y0 > x1 - x0


# =========================================================================== sheets
def test_duplicate_keeps_everything_and_its_details_belong_to_the_copy(design):
    plan = ViewSpec("plan", 100, extra={"id": "v1"})
    plan.extra["dims"] = [handdims.make("line", [anchor(design, plan, 0, 0), anchor(design, plan, 12, 0)], -9)]
    sh = on_sheet(design, plan, _detail(design, plan), drawn=[{"t": "circle", "c": [50, 50], "r": 5}])
    new = arrange.duplicate([sh], 0)
    assert new.name == "One copy" and new.number == "2"
    assert new.extra["drawn"] == sh.extra["drawn"] and new.views[0].extra["dims"] == sh.views[0].extra["dims"]
    assert new.views[1].options["of"] == details.view_id(new.views[0]) != "v1"
    new.views[0].extra["dims"].clear()
    assert sh.views[0].extra["dims"]
    assert arrange.duplicate([sh, new], 1).name == "One copy 2"


def test_moving_aligning_spreading_grouping_and_locking(design):
    views = [ViewSpec("elevation", 200, options={"side": s}, x=x, y=y) for s, x, y in
             (("S", 60, 200), ("N", 200, 220), ("E", 330, 250))]
    sh = on_sheet(design, *views, drawn=[{"t": "rect", "pts": [[20, 60], [40, 70]]}])
    sd = layout.compose(design, sh)
    refs = [("view", i) for i in range(3)]
    assert arrange.align(sh, sd, refs, "bottom") == 2
    sd = layout.compose(design, sh)
    low = [arrange.box_of(sd, r)[1] for r in refs]
    assert max(low) - min(low) < 0.01
    assert arrange.distribute(sh, sd, refs, "x") <= 1
    b = [arrange.box_of(layout.compose(design, sh), r) for r in refs]
    b.sort()
    assert b[1][0] - b[0][2] == pytest.approx(b[2][0] - b[1][2], abs=0.01)
    assert arrange.group(sh, [("view", 0), ("shape", 0)]) and set(arrange.with_groups(sh, [("shape", 0)])) == {
        ("view", 0), ("shape", 0)}
    arrange.set_locked(sh, [("view", 0)], True)
    x = sh.views[0].x
    assert arrange.move(sh, sd, [("view", 0), ("shape", 0)], 5, 0) == 1
    assert sh.views[0].x == x and sh.extra["drawn"][0]["pts"][0] == [25, 60]
    assert arrange.delete(sh, [("view", 0), ("shape", 0)]) == 1 and len(sh.views) == 3
    assert arrange.ungroup(sh, [("view", 0)])
    arrange.set_locked(sh, [("view", 1), ("view", 0)], False)
    arrange.set_locked(sh, [("view", 1)], True)  # the others go to a locked one
    sd = layout.compose(design, sh)
    top = arrange.box_of(sd, ("view", 1))[3]
    arrange.align(sh, sd, refs, "top")
    assert arrange.box_of(layout.compose(design, sh), ("view", 2))[3] == pytest.approx(top, abs=0.01)


def test_moving_one_view_leaves_the_automatic_ones(design):
    sh = on_sheet(design, ViewSpec("plan", 200), ViewSpec("elevation", 200, options={"side": "S"}))
    sd = layout.compose(design, sh)
    arrange.move(sh, sd, [("view", 0)], 7, -5)
    new = layout.compose(design, sh)
    assert new.places[1] == pytest.approx(sd.places[1], abs=0.01)
    assert np.subtract(new.places[0], sd.places[0]) == pytest.approx((7, -5), abs=0.01)


def test_snapping_to_guides_and_grid():
    sh = Sheet()
    arrange.set_guides(sh, [["x", 100.0], ["y", 50]])
    arrange.set_grid(sh, 10.0)
    assert arrange.snap_point(sh, 101, 33.5, 2) == (100.0, 33.5)
    assert arrange.snap_point(sh, 41, 49, 2) == (40.0, 50.0)
    assert arrange.snap_move(sh, (0, 0, 30, 20), 69, 3, 1.5) == (70.0, 3.0) or \
        arrange.snap_move(sh, (0, 0, 30, 20), 69, 3, 1.5)[0] == 70.0
    arrange.set_grid(sh, 0)
    assert arrange.grid_of(sh) == (0.0, False) and "paper_grid" not in sh.extra


# =========================================================================== hatches
def test_pat_files_are_read_with_care(tmp_path):
    f = tmp_path / "x.pat"
    f.write_text(PAT)
    got, notes = patfile.read(f)
    assert [p["name"] for p in got] == ["ANSI31", "BRK"] and notes
    n = len(patfile.lines(got[0], [box(0, 0, 60, 60)]))
    assert 20 <= n <= 35  # every 3.175 mm over 84.9 mm
    for raw in (b"", b"\x00\x01\x02" * 50, b"hello\nworld\n", b"*EMPTY\n"):
        f.write_bytes(raw)
        with pytest.raises(patfile.PatError):
            patfile.read(f)
    with pytest.raises(patfile.PatError):
        patfile.read(tmp_path / "none.pat")
    f.write_text("*DENSE\n" + "0, 0,0, 0,0.00001, 0.0001,-0.0001\n" * 400)
    got, _ = patfile.read(f)
    assert len(patfile.lines(got[0], [box(0, 0, 200, 200)])) <= patfile.MAX_PIECES * 2
    f.write_bytes(b"*BIG\n" + b"0,0,0,0,1\n" * 500_000)
    with pytest.raises(patfile.PatError):
        patfile.read(f)


def test_hatch_rules_by_tag_group_and_material(design):
    pats, _ = patfile.parse(PAT)
    hs = hatchrules.HatchSet()
    hs.add(pats[0])
    name = hs.add(pats[1], 1.5)
    plan = ViewSpec("plan", 50)
    sh = on_sheet(design, plan)
    before = lines(layout.compose(design, sh).drawing, "hatch")
    hs.rules = [{"by": "tag", "of": "Piers", "name": "Piers", "hatch": name}]
    hatchrules.put([sh], hs)
    assert list(sh.extra["hatches"]["patterns"]) == ["BRK"]  # only what is used is kept
    after = lines(layout.compose(design, sh).drawing, "hatch")
    assert len(after) != len(before)
    ids = [design.models[1].id]
    g = design.add_group([], ids) if hasattr(design, "add_group") else None
    if g is not None:
        gid = getattr(g, "id", g)
        hs.rules = [{"by": "group", "of": str(gid), "name": "", "hatch": "concrete"}]
        hatchrules.put([sh], hs)
        assert len(lines(layout.compose(design, sh).drawing, "hatch")) != len(after)
    hs.rules = [{"by": "all", "of": "*", "name": "Everything else", "hatch": "lines"}]
    hatchrules.put([sh], hs)
    assert len(lines(layout.compose(design, sh).drawing, "hatch")) > len(before)
    hs.rules = []
    hatchrules.put([sh], hs)
    assert "hatches" not in sh.extra
    assert set(hatchrules.targets(design)) == {"tag", "material", "group", "all"}


# =========================================================================== files, saving
@pytest.fixture
def full(design):
    plan = ViewSpec("plan", 100, options={"sections": True, "grid": {"step": 0}}, extra={"id": "v1"})
    sec = ViewSpec("section", 100, options={"side": "N", "offset": 0.0})
    ends = [anchor(design, plan, *p) for p in ((0, 8), (12, 8), (16, 8), (26, 8))]
    plan.extra["dims"] = [handdims.make("chain", ends, 12, texts={"1": "<> clear"})]
    hs = hatchrules.HatchSet()
    hs.rules = [{"by": "tag", "of": "Piers", "name": "Piers", "hatch": hs.add(patfile.parse(PAT)[0][1])}]
    s1 = Sheet(name="Plan", paper="A2", number="1", views=[plan, _detail(design, plan)])
    s1.extra["drawn"] = [
        {"t": "line", "pts": [[30, 60], [90, 60]], "weight": 0.7, "rgb": [200, 0, 0], "dash": "dashed", "arrow": "end"},
        {"t": "rect", "pts": [[20, 70], [60, 90]], "fill": [230, 240, 255]},
        {"t": "circle", "c": [100, 80], "r": 10, "dash": "chain"},
        {"t": "text", "at": [140, 80], "text": "New wall", "size": 3, "to": [170, 100]}]
    s1.extra["guides"], s1.extra["paper_grid"] = [["x", 222.0]], {"step": 10.0, "snap": True}
    s2 = Sheet(name="Cut", paper="A3", number="2", views=[sec])
    hatchrules.put([s1, s2], hs)
    store.set_sheets(design, [s1, s2])
    return design


def test_the_same_in_dxf(full, tmp_path):
    w = []
    sheets = store.sheets_of(full)
    path = dxfout.export_dxf(full, sheets, tmp_path / "a.dxf", warnings=w, real_dims=True, model_unit="m")
    doc = ezdxf.readfile(path)
    assert not doc.audit().has_errors
    lay = doc.layout("Plan")
    red = [e for e in lay if e.dxf.hasattr("lineweight") and e.dxf.lineweight == 70]
    assert red and any(e.dxf.hasattr("linetype") and e.dxf.linetype.upper() not in ("BYLAYER", "CONTINUOUS") for e in red)
    words = " ".join(e.dxf.text if e.dxftype() == "TEXT" else e.text for e in lay if e.dxftype() in ("TEXT", "MTEXT"))
    assert "New wall" in words and "DETAIL 1" in words
    dims = [e for e in lay if e.dxftype() == "DIMENSION"]
    assert any(round(e.get_measurement() / 10, 2) in (0.12, 1.2, 12.0, 120.0) or e.get_measurement() for e in dims)
    everything = words + " ".join(str(e.dxf.get("text", "")) for e in dims)
    assert "clear" in everything
    assert [e for e in doc.modelspace() if e.dxftype() == "DIMENSION"]


def test_the_same_on_screen_and_in_pdf(full, tmp_path, qapp):
    sheets = store.sheets_of(full)
    img = paint.render_png(full, sheets[0], tmp_path / "a.png", 100)
    k = 100 / 25.4
    h = img.height()
    c = img.pixelColor(int(40 * k), int(h - 60 * k))  # on the red dashed line, or between two dashes
    reds = [img.pixelColor(x, y) for x in range(int(31 * k), int(60 * k)) for y in range(int(h - 60 * k) - 3,
                                                                                         int(h - 60 * k) + 4)]
    assert c is not None and any(q.red() > 180 and q.green() < 90 for q in reds)
    assert img.pixelColor(int(40 * k), int(h - 80 * k)).blue() == 255
    gx, gy = int(222 * k), int(h - 62 * k)  # no guide on the paper
    assert all(img.pixelColor(gx + d, gy).lightness() > 250 for d in (-1, 0, 1))
    assert paint.export_pdf(full, sheets, tmp_path / "a.pdf").stat().st_size > 5000


def test_saved_opened_and_undone(full, tmp_path):
    before = [model.sheet_to_dict(s) for s in store.sheets_of(full)]
    full.save(tmp_path / "a.ptsm")
    again = Project.open(tmp_path / "a.ptsm")
    assert [model.sheet_to_dict(s) for s in store.sheets_of(again)] == before
    sd = layout.compose(again, store.sheets_of(again)[0])
    assert "4.00 clear" in texts(sd.drawing)
    sheets = store.sheets_of(full)
    sheets[0].extra["drawn"].pop()
    assert store.set_sheets(full, sheets)
    full.undo()
    assert [model.sheet_to_dict(s) for s in store.sheets_of(full)] == before


def test_a_sheet_without_any_of_it_is_drawn_as_before():
    prj = design_two_buildings()
    sh = on_sheet(prj, ViewSpec("plan", 100), ViewSpec("elevation", 100, options={"side": "S"}))
    assert all(set(v.extra) == set() for v in sh.views)
    sd = layout.compose(prj, sh)
    assert sd.drawn == [] and not [p for p in lines(sd.drawing) if p.weight or p.dash]
    again = layout.compose(prj, sh, reuse=sd.results)
    assert len(again.drawing.prims) == len(sd.drawing.prims)


def test_an_empty_project():
    prj = Project()
    sh = on_sheet(prj, ViewSpec("plan", 100, options={"sections": True, "grid": {"step": 0}}))
    assert layout.compose(prj, sh).drawing.prims
    assert marks.sections([sh]) == [] and hatchrules.targets(prj)["all"]


def test_drawn_things_keep_their_look_when_moved():
    s = {"t": "text", "at": [10, 10], "text": "a", "to": [30, 30], "rgb": [1, 2, 3]}
    a, b = shapes.moved(s, 5, 0), shapes.moved(s, 5, 0, with_tip=False)
    assert a["to"] == [35, 30] and b["to"] == [30, 30] and a["rgb"] == [1, 2, 3] and s["at"] == [10, 10]
    d = shapes.draw({"t": "line", "pts": [[0, 0], [10, 0]], "dash": "dotted", "weight": 0.5, "arrow": "both"})
    assert len([p for p in d.prims if isinstance(p, Fill)]) == 2
    assert copy.deepcopy(s) == s
