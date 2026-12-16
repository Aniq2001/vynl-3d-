"""postterra_sketchmapper/cad.py: typed input, drawing locks, object snaps, measuring, arrays and commands."""
import math
import random
import time

import pytest
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from postterra_sketchmapper import cad
from postterra_sketchmapper.cad import CadInputError


# ---------------------------------------------------------------- lengths and angles

@pytest.mark.parametrize("text, expected", [
    ("12", 12), ("12.5", 12.5), ("-3", -3), (" 7 ", 7), (".5", 0.5),
    ("12m", 12), ("12 m", 12), ("1200mm", 1.2), ("35cm", 0.35), ("0.5km", 500), ("2M", 2),
    ("3+4.5", 7.5), ("10/4", 2.5), ("2*3m", 6), ("3m+50cm", 3.5), ("-(2+3)*2", -10), ("10/4mm", 2500),
])
def test_parse_length(text, expected):
    assert cad.parse_length(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "   ", None, "abc", "5x", "3 4", "2**3", "__import__('os')",
                                  "1e3m", "True", "5mmm", "(", "3j", "[1]", "abs(-1)"])
def test_parse_length_rejects(text):
    with pytest.raises(CadInputError, match="Type a distance like 5 or 2.5m"):
        cad.parse_length(text)


def test_parse_length_messages():
    with pytest.raises(CadInputError) as empty:
        cad.parse_length("")
    assert str(empty.value) == "Type a distance like 5 or 2.5m"
    with pytest.raises(CadInputError, match='Can\'t read "abc"'):
        cad.parse_length("abc")
    with pytest.raises(CadInputError, match="divide by zero"):
        cad.parse_length("5/0")
    with pytest.raises(CadInputError, match="too large"):
        cad.parse_length("1e308*10")
    assert issubclass(CadInputError, ValueError)


@pytest.mark.parametrize("text, expected", [
    ("30", 30), ("-45", -45), ("30d", 30), ("30deg", 30), ("30°", 30), ("1.5708rad", 90.0002),
    ("90/2", 45), ("180-30d", 150),
])
def test_parse_angle(text, expected):
    assert cad.parse_angle(text) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("text", ["", "north", "30m", "30 degrees"])
def test_parse_angle_rejects(text):
    with pytest.raises(CadInputError, match="Type an angle in degrees"):
        cad.parse_angle(text)


# ---------------------------------------------------------------- points

def test_parse_point_absolute():
    assert cad.parse_point("10,5") == (10, 5, None)
    assert cad.parse_point(" 10 , 5 , 3 ") == (10, 5, 3)
    assert cad.parse_point("1200mm,35cm,2*1.5") == pytest.approx((1.2, 0.35, 3))
    assert cad.parse_point("-2,3+1", last=(100, 100)) == (-2, 4, None)  # last is ignored


def test_parse_point_relative():
    assert cad.parse_point("@3,4", last=(1, 2)) == (4, 6, None)
    assert cad.parse_point("@ -1 , 50cm", last=(1, 2)) == pytest.approx((0, 2.5, None))
    assert cad.parse_point("@3,4", last=(1, 2, 7)) == (4, 6, 7)       # keeps last z
    assert cad.parse_point("@3,4,1", last=(1, 2, 7)) == (4, 6, 8)     # last z + dz
    assert cad.parse_point("@3,4,1", last=(1, 2)) == (4, 6, 1)        # dz from 0 when last has no z
    assert cad.parse_point("@3,4", last=(1, 2, None)) == (4, 6, None)


def test_parse_point_polar():
    x, y, z = cad.parse_point("@5<90", last=(1, 2, 3))
    assert (x, y, z) == (1, 7, 3)
    assert cad.parse_point("@2m<180", last=(1, 1)) == (-1, 1, None)
    assert cad.parse_point("10<30") == pytest.approx((10 * math.cos(math.radians(30)), 5, None))
    assert cad.parse_point("5 < 0", last=(9, 9, 9)) == (5, 0, None)  # from the origin
    assert cad.parse_point("@50cm<-90", last=(0, 0)) == pytest.approx((0, -0.5, None))
    assert cad.parse_point("@1<1.5708rad", last=(0, 0))[:2] == pytest.approx((0, 1), abs=1e-4)


def test_parse_point_last_point():
    assert cad.parse_point("@", last=(4, 5)) == (4, 5, None)
    assert cad.parse_point(" @ ", last=(4, 5, 6)) == (4, 5, 6)


@pytest.mark.parametrize("text", ["@", "@3,4", "@5<30", "@3,4,5"])
def test_parse_point_needs_last(text):
    with pytest.raises(CadInputError) as err:
        cad.parse_point(text)
    assert str(err.value) == "There is no previous point yet: type an absolute point like 10,5"


@pytest.mark.parametrize("text", ["", "10", "1,2,3,4", "a,b", "10,", "5<", "<30", "5<x", "@@1,2", "1;2"])
def test_parse_point_rejects(text):
    with pytest.raises(CadInputError, match="Type a point like 10,5"):
        cad.parse_point(text, last=(0, 0))


# ---------------------------------------------------------------- drawing locks

def test_direction_point():
    assert cad.direction_point((1, 1), (1, 10), 3) == pytest.approx((1, 4))
    assert cad.direction_point((0, 0), (3, 4), 10) == pytest.approx((6, 8))
    assert cad.direction_point((0, 0), (3, 4), -5) == pytest.approx((-3, -4))
    assert cad.direction_point((2, 2), (2, 2), 5) == pytest.approx((7, 2))  # same point: +X


def test_ortho():
    assert cad.ortho((1, 1), (5, 2)) == (5, 1)
    assert cad.ortho((1, 1), (2, -6)) == (1, -6)
    assert cad.ortho((0, 0), (-3, 3)) == (-3, 0)  # a tie goes to X


def test_polar_snap():
    assert cad.polar_snap((0, 0), (10, 0.5)) == pytest.approx((10.0125, 0), abs=1e-3)
    x, y = cad.polar_snap((1, 1), (1 + 5 * math.cos(math.radians(32)), 1 + 5 * math.sin(math.radians(32))))
    assert (x - 1, y - 1) == pytest.approx((5 * math.cos(math.radians(30)), 2.5))
    assert cad.polar_snap((0, 0), (0.1, 4), step_deg=45) == (0, pytest.approx(math.hypot(0.1, 4)))
    assert cad.polar_snap((0, 0), (-3, -0.2), step_deg=90)[1] == 0  # exact on the axes
    assert cad.polar_snap((2, 2), (2, 2)) == (2, 2)
    assert cad.polar_snap((0, 0), (3, 1), step_deg=0) == (3, 1)


def test_grid_snap():
    assert cad.grid_snap((1.26, -0.74), 0.5) == pytest.approx((1.5, -0.5))
    assert cad.grid_snap((12.4, 7.6, 3.3), 5) == (10, 10)
    assert cad.grid_snap((0.25, 0.75), 0.5) == pytest.approx((0.5, 1.0))  # halves round up
    assert cad.grid_snap((1.23, 4.56), 0) == (1.23, 4.56)
    assert cad.grid_snap((1.23, 4.56), -1) == (1.23, 4.56)


# ---------------------------------------------------------------- snaps

def test_snap_tables():
    assert cad.ALL_SNAPS == {"endpoint", "midpoint", "center", "intersection", "perpendicular", "nearest"}
    assert set(cad.SNAP_LABELS) == set(cad.SNAP_MARKERS) == set(cad.SNAP_WEIGHTS) == cad.ALL_SNAPS
    assert cad.SNAP_LABELS[cad.ENDPOINT] == "Endpoint"
    assert cad.SNAP_MARKERS == {"endpoint": "square", "midpoint": "triangle", "center": "circle",
                                "intersection": "x", "perpendicular": "perp", "nearest": "hourglass"}


def test_polygon_segments():
    assert cad.polygon_segments(box(0, 0, 2, 1)) == [((2, 0), (2, 1)), ((2, 1), (0, 1)), ((0, 1), (0, 0)),
                                                     ((0, 0), (2, 0))]
    holed = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(2, 2), (4, 2), (4, 4), (2, 4)]])
    assert len(cad.polygon_segments(holed)) == 8
    assert len(cad.polygon_segments(MultiPolygon([box(0, 0, 1, 1), box(5, 5, 6, 6)]))) == 8
    assert cad.polygon_segments(LineString([(0, 0), (1, 0), (1, 0), (1, 2)])) == [((0, 0), (1, 0)), ((1, 0), (1, 2))]
    assert cad.polygon_segments(Polygon([(0, 0, 5), (1, 0, 5), (1, 1, 5)]))[0] == ((0, 0), (1, 0))  # 2D only
    assert cad.polygon_segments(Polygon()) == []
    assert cad.polygon_segments(None) == []


SQUARE = cad.polygon_segments(box(0, 0, 10, 10))
CROSS = [((0, 0), (10, 10)), ((0, 10), (10, 0))]
LINE = [((0, 0), (10, 0))]


def test_snap_endpoint():
    assert cad.find_snap((10.2, 9.9), SQUARE) == cad.Snap("endpoint", (10, 10))


def test_snap_midpoint():
    assert cad.find_snap((5, 0.1), SQUARE) == cad.Snap("midpoint", (5, 0))


def test_snap_center():
    assert cad.find_snap((5.1, 5), SQUARE, centers=[(5, 5)]) == cad.Snap("center", (5, 5))
    assert cad.find_snap((5.1, 5), [], centers=[(5, 5, 2)]) == cad.Snap("center", (5, 5))


def test_snap_intersection():
    snap = cad.find_snap((5.1, 5), CROSS)
    assert snap.kind == "intersection" and snap.point == pytest.approx((5, 5))
    # a T-junction counts, a shared corner does not (that is an endpoint)
    tee = [((0, 0), (10, 0)), ((4, 0), (4, 5))]
    assert cad.find_snap((4.1, 0.1), tee, kinds={"intersection"}).point == pytest.approx((4, 0))
    assert cad.find_snap((0.1, 0.1), SQUARE, kinds={"intersection"}) is None
    assert cad.find_snap((5, 0.1), [((0, 0), (10, 0)), ((0, 1), (10, 1))], kinds={"intersection"}) is None


def test_snap_perpendicular_needs_base():
    cursor = (3.02, 0.1)
    snap = cad.find_snap(cursor, LINE, base=(3, 5))
    assert snap.kind == "perpendicular" and snap.point == pytest.approx((3, 0))
    assert cad.find_snap(cursor, LINE).kind == "nearest"
    assert cad.find_snap(cursor, LINE, base=(30, 5), kinds={"perpendicular"}) is None  # foot is off the segment


def test_snap_nearest():
    assert cad.find_snap((2, 0.1), LINE) == cad.Snap("nearest", (2, 0))
    assert cad.find_snap((-0.3, 0), LINE, kinds={"nearest"}).point == (0, 0)  # clamped to the end


def test_snap_weighting_prefers_endpoint():
    # the edge is 0.2 away (score 0.26), the corner 0.36 away (score 0.22): the corner wins
    assert cad.find_snap((0.3, 0.2), LINE) == cad.Snap("endpoint", (0, 0))
    snap = cad.find_snap((0.3, 0.2), LINE, kinds={"nearest", "midpoint"})
    assert snap.kind == "nearest" and snap.point == pytest.approx((0.3, 0))


def test_snap_tolerance_and_kinds():
    assert cad.find_snap((5, 0.6), LINE) is None
    assert cad.find_snap((5, 0.6), LINE, tolerance=1).kind == "midpoint"
    assert cad.find_snap((50, 50), SQUARE, centers=[(5, 5)]) is None
    assert cad.find_snap((0, 0), SQUARE, kinds=()) is None
    assert cad.find_snap((0, 0), []) is None


def test_snap_accepts_numpy_segments():
    import numpy as np
    assert cad.find_snap((10.1, 0), np.array([[0, 0, 10, 0]])) == cad.Snap("endpoint", (10, 0))


def test_snap_speed():
    rng = random.Random(4)
    segments = []
    for _ in range(5000):
        x, y = rng.uniform(0, 100), rng.uniform(0, 100)
        segments.append(((x, y), (x + rng.uniform(-5, 5), y + rng.uniform(-5, 5))))
    for tolerance in (0.5, 3.0):
        best = math.inf
        for _ in range(5):
            start = time.perf_counter()
            cad.find_snap((50, 50), segments, centers=[(50, 50.2)], tolerance=tolerance, base=(40, 40))
            best = min(best, time.perf_counter() - start)
        assert best < 0.05


# ---------------------------------------------------------------- measuring and editing

def test_distance_info():
    info = cad.distance_info((0, 0), (3, 4))
    assert info == pytest.approx({"distance": 5, "dx": 3, "dy": 4, "dz": 0, "angle": math.degrees(math.atan2(4, 3))})
    info = cad.distance_info((1, 1, 1), (1, 3, 1 + math.sqrt(5)))
    assert info["distance"] == pytest.approx(3) and info["dz"] == pytest.approx(math.sqrt(5))
    assert info["angle"] == pytest.approx(90)
    assert cad.distance_info((0, 0, 5), (0, -2))["distance"] == pytest.approx(2)  # z only counts when both have it
    assert cad.distance_info((0, 0), (0, -2))["angle"] == pytest.approx(270)
    assert cad.distance_info((1, 1), (1, 1))["angle"] == 0


def test_area_info():
    assert cad.area_info([(0, 0), (4, 0), (4, 3)]) == pytest.approx({"area": 6, "perimeter": 12})
    assert cad.area_info([(0, 0), (0, 2), (2, 2), (2, 0)]) == pytest.approx({"area": 4, "perimeter": 8})
    with pytest.raises(CadInputError, match="at least 3 points"):
        cad.area_info([(0, 0), (1, 1)])


def test_offset_footprint():
    grown = cad.offset_footprint(box(0, 0, 10, 4), 1)
    assert grown.area == pytest.approx(12 * 6) and grown.bounds == pytest.approx((-1, -1, 11, 5))  # sharp corners
    assert cad.offset_footprint(box(0, 0, 10, 4), -1).area == pytest.approx(8 * 2)
    # a dumbbell whose neck vanishes keeps the larger end
    dumbbell = box(0, 0, 10, 10).union(box(10, 4.5, 14, 5.5)).union(box(14, 2, 18, 8))
    shrunk = cad.offset_footprint(dumbbell, -1)
    assert shrunk.geom_type == "Polygon" and shrunk.bounds == pytest.approx((1, 1, 9, 9))
    with pytest.raises(CadInputError, match="That offset leaves nothing of the shape"):
        cad.offset_footprint(box(0, 0, 10, 4), -2.5)


def test_rect_array_offsets():
    assert cad.rect_array_offsets(2, 3, 5, 2) == [(5, 0), (10, 0), (0, 2), (5, 2), (10, 2)]
    assert cad.rect_array_offsets(1, 1, 5, 5) == []
    assert cad.rect_array_offsets(3, 1, 9, -1) == [(0, -1), (0, -2)]
    for rows, cols in ((0, 2), (2, 0), (-1, 1)):
        with pytest.raises(CadInputError, match="at least 1 row"):
            cad.rect_array_offsets(rows, cols, 1, 1)


def test_polar_array_angles():
    assert cad.polar_array_angles(4) == pytest.approx([90, 180, 270])
    assert cad.polar_array_angles(3, 180) == pytest.approx([90, 180])
    assert cad.polar_array_angles(5, 90) == pytest.approx([22.5, 45, 67.5, 90])
    assert cad.polar_array_angles(4, -360) == pytest.approx([-90, -180, -270])
    with pytest.raises(CadInputError, match="at least 2 items"):
        cad.polar_array_angles(1)
    with pytest.raises(CadInputError):
        cad.polar_array_angles(3, 0)


def test_formatting():
    assert cad.format_length(12.3456) == "12.35 m"
    assert cad.format_length(3, decimals=0) == "3 m"
    assert cad.format_length(-0.001) == "0.00 m"
    assert cad.format_point((12.346, 4)) == "12.35, 4.00"
    assert cad.format_point((1, 2, 3.5)) == "1.00, 2.00, 3.50"
    assert cad.format_point((1, 2, None)) == "1.00, 2.00"


# ---------------------------------------------------------------- commands

EXPECTED_COMMANDS = {
    "rectangle": ("rec", "rect"), "polygon": ("pol", "pl"), "pushpull": ("pp", "p"), "height": ("h",),
    "move": ("m",), "copy": ("co", "cp", "cop"), "rotate": ("ro",), "tilt": (), "turnscan": (), "scale": ("sc",), "mirror": ("mi",),
    "array": ("ar",), "offset": ("o",), "erase": ("e", "del"), "undo": ("u",), "redo": ("re",),
    "distance": ("di", "dist"), "area": ("aa",), "zoom": ("z",), "layer": ("la",), "import": ("imp", "i"),
    "export": ("exp",), "paint": ("b",), "sticker": ("st",), "ortho": ("or",), "osnap": ("os",),
    "grid": ("gr",), "select": ("sel",), "circle": ("c", "ci"), "ngon": (), "arc3": ("3parc",), "curve": ("cv", "arc", "cur"), "shapes": ("shp",), "text": ("tx",), "section": ("sec",),
    "scene": ("scn",), "style": ("sty",), "line": ("ln",), "around": ("band",), "inset": ("in", "f"),
    "auto": ("auto3d",),
    "facade": ("fac",), "ornament": ("orn", "trace"), "block": ("blk",), "group": ("grp",), "component": ("comp",), "explode": ("xp",),
    "followme": ("fm", "follow"), "3dtext": ("t3d",), "walk": ("wk",), "lookaround": ("look", "lk"),
    "camera": ("poscam", "pc"), "angle": ("protractor", "prot"), "box": ("rotrect", "rr"), "axes": (),
    "terrain": ("fromscratch", "scratch"), "contours": ("fromcontours",), "smoove": ("sm",), "stamp": ("stp",),
    "drape": ("dp",), "adddetail": (), "flipedge": (), "toggleterrain": (),
    "maproofs": ("mr", "maproof"),
    "locate": ("loc", "find", "where"), "compact": ("cpt",),
    "lasso": (), "tag": (), "dimension": ("dim",), "pipe": (), "copypath": ("cpath",), "curtain": ("cw",),
    "lattice": (), "union": (), "subtract": (), "intersect": (), "trim": (), "split": (), "shell": (),
    "checksolid": ("cs",), "fixsolid": (), "round": (), "stretch": (), "purge": (), "nopaint": (),
    "help": ("?",), "new": (), "open": (), "save": (), "saveas": (),
}


def test_command_list():
    assert {spec.name: spec.aliases for spec in cad.COMMANDS} == EXPECTED_COMMANDS
    words = [spec.name for spec in cad.COMMANDS] + [a for spec in cad.COMMANDS for a in spec.aliases]
    assert len(words) == len(set(words))  # names and aliases are all different
    for spec in cad.COMMANDS:
        assert spec.title and spec.help.endswith(".") and spec.name == spec.name.lower()
    assert next(s for s in cad.COMMANDS if s.name == "move").title == "Move"


@pytest.mark.parametrize("text, name", [
    ("move", "move"), ("M", "move"), (" Move ", "move"), ("re", "redo"), ("rec", "rectangle"),
    ("rect", "rectangle"), ("recta", "rectangle"), ("red", "redo"), ("rot", "rotate"), ("pus", "pushpull"),
    ("?", "help"), ("DEL", "erase"), ("osn", "osnap"), ("ort", "ortho"), ("or", "ortho"), ("i", "import"),
])
def test_resolve_command(text, name):
    assert cad.resolve_command(text).name == name


@pytest.mark.parametrize("text", ["", "  ", "x", "mo", "zz", "rectangles", "dis tance", "ro tate"])
def test_resolve_command_unknown(text):
    assert cad.resolve_command(text) is None


def test_resolve_command_ambiguous_prefix(monkeypatch):
    redraw = cad.CommandSpec("redraw", (), "Redraw", "Draw the view again.")
    monkeypatch.setattr(cad, "COMMANDS", cad.COMMANDS + (redraw,))
    assert cad.resolve_command("red") is None      # redo and redraw
    assert cad.resolve_command("redr") is redraw
    assert cad.resolve_command("redo").name == "redo"
    assert cad.resolve_command("re").name == "redo"


def test_suggestions():
    assert [s.name for s in cad.suggestions("re")] == ["redo", "rectangle"]
    assert [s.name for s in cad.suggestions("r")] == ["rectangle", "redo", "rotate", "round", "box"]  # box: rotrect
    assert [s.name for s in cad.suggestions("o")][:1] == ["offset"]  # exact alias first
    assert [s.name for s in cad.suggestions("O")] == ["offset", "open", "ornament", "ortho", "osnap"]
    assert [s.name for s in cad.suggestions("ex")] == ["explode", "export"]
    assert [s.name for s in cad.suggestions("p")] == ["pushpull", "paint", "pipe", "polygon", "purge", "angle"]
    assert len(cad.suggestions("s", limit=2)) == 2
    assert cad.suggestions("") == [] and cad.suggestions("qq") == []


def test_three_letter_names_that_worked_still_work():
    assert cad.resolve_command("cop").name == "copy"
    assert cad.resolve_command("cur").name == "curve"
