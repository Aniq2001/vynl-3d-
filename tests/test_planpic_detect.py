"""End-to-end floor-plan detection pipeline on both fixtures and edge cases (planpic.detect)."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Point, box

from postterra_sketchmapper.planpic import Plan, Settings, convert, plausible
from postterra_sketchmapper.planpic.model import Room, Scale, Wall

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "floorplans")


def test_line_plan_rooms():
    path = os.path.join(DATA, "line_apartment.png")
    with open(os.path.join(DATA, "line_apartment.json"), encoding="utf-8") as fh:
        truth = json.load(fh)
    plan = convert(path)
    assert isinstance(plan, Plan)
    assert plan.homography is not None
    H = plan.homography / plan.homography[2, 2]
    k = math.sqrt(abs(np.linalg.det(H[:2, :2])))
    px_per_m = truth["px_per_m"]
    plan.scale = Scale(1.0 / (px_per_m * k), 1.0 / (px_per_m * k), guessed=False)

    assert len(plan.rooms) == len(truth["rooms"]), [(r.name, plan.room_area_m2(r)) for r in plan.rooms]
    assert all(r.closed for r in plan.rooms)

    # Match each truth room by its interior point (transformed by H) and verify area within 5 %.
    for t in truth["rooms"]:
        p = H @ np.array([t["x"] * px_per_m, t["y"] * px_per_m, 1.0])
        tx, ty = float(p[0] / p[2]), float(p[1] / p[2])
        hits = [r for r in plan.rooms if r.polygon.covers(Point(tx, ty))]
        assert len(hits) == 1, (t, [(r.name, plan.room_area_m2(r)) for r in plan.rooms])
        area = plan.room_area_m2(hits[0])
        assert abs(area - t["area_m2"]) <= 0.05 * t["area_m2"], (t["name"], area, t["area_m2"])


def test_render_rooms():
    path = os.path.join(DATA, "render_apartment.png")
    t0 = time.perf_counter()
    plan = convert(path)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"convert took {elapsed:.2f}s"
    assert len(plan.walls) >= 15, len(plan.walls)
    assert 5 <= len(plan.rooms) <= 8, [(r.name, round(plan.room_area_m2(r), 1), r.closed) for r in plan.rooms]

    assert plan.outside is not None
    not_outside_m2 = float((~plan.outside).sum()) * plan.scale.sx * plan.scale.sy
    total_m2 = plan.total_area_m2()
    assert 0 < total_m2 <= not_outside_m2, (total_m2, not_outside_m2)
    for r in plan.rooms:
        assert plan.room_area_m2(r) <= 0.5 * not_outside_m2, (r.name, plan.room_area_m2(r), not_outside_m2)
    assert any("Straightened" in n for n in plan.notes)


def test_no_plan_in_picture():
    rng = np.random.default_rng(42)
    from scipy import ndimage
    noise = ndimage.gaussian_filter(rng.uniform(0, 255, (300, 400)), sigma=4.0)
    noise_rgb = np.repeat(np.clip(noise, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    with pytest.raises(ValueError, match="^No walls found"):
        convert(noise_rgb)

    white = np.full((300, 400, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="^No walls found"):
        convert(white)


def test_big_scan_is_quick():
    im = Image.open(os.path.join(DATA, "line_apartment.png")).convert("RGB")
    big = np.asarray(im.resize((im.width * 4, im.height * 4), Image.LANCZOS))
    t0 = time.perf_counter()
    plan = convert(big)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"big scan took {elapsed:.2f}s"
    assert len(plan.rooms) == 6, len(plan.rooms)


def test_straighten_false_keeps_identity():
    plan = convert(os.path.join(DATA, "line_apartment.png"), Settings(straighten=False))
    assert np.allclose(plan.homography, np.eye(3))
    assert len(plan.rooms) == 6


def _kinds(plan: Plan) -> tuple[int, int]:
    """(doors, windows)."""
    return tuple(sum(1 for o in plan.openings if o.kind == k) for k in ("door", "window"))


def _drawn_plan(long_m: float, wide_m: float, wall_m: float, inner_m: float | None = None, px_per_m: float = 100.0,
                front_door: bool = True, ink: int = 0) -> Image.Image:
    """Two rooms with an inner door, a window in the top wall and a front door that is a plain gap in the bottom one."""
    s, m, t = px_per_m, 60, wall_m
    inner = wall_m if inner_m is None else inner_m
    img = Image.new("RGB", (int(long_m * s) + 2 * m, int(wide_m * s) + 2 * m), "white")
    d = ImageDraw.Draw(img)

    def fill(x0, y0, x1, y1, colour=(ink,) * 3):
        d.rectangle((m + x0 * s, m + y0 * s, m + x1 * s - 1, m + y1 * s - 1), fill=colour)

    fill(0, 0, long_m, t), fill(0, wide_m - t, long_m, wide_m)
    fill(0, 0, t, wide_m), fill(long_m - t, 0, long_m, wide_m)
    cx, wx = long_m * 0.6, long_m * 0.2
    fill(cx, 0, cx + inner, wide_m)
    fill(cx, wide_m * 0.5, cx + inner, wide_m * 0.5 + 0.9, "white")
    fill(wx, 0, wx + 1.5, t, "white")
    for k in (0.02, t / 2, t - 0.02):
        d.line((m + wx * s, m + k * s, m + (wx + 1.5) * s, m + k * s), fill=(ink,) * 3, width=1)
    if front_door:
        fill(wx, wide_m - t, wx + 0.9, wide_m, "white")
    return img


# ---- the first guess of the scale
def test_first_guess_on_the_render_comes_from_its_doors():
    plan = convert(os.path.join(DATA, "render_apartment.png"))
    assert plan.scale.guessed
    assert "Scale is a guess (ordinary doors taken as 0.85 m wide): measure a length you know." in plan.notes
    assert 55.0 <= plan.total_area_m2() <= 95.0, plan.total_area_m2()
    assert len(plan.rooms) == 8
    assert 30.0 <= max(plan.room_area_m2(r) for r in plan.rooms) <= 45.0


def test_first_guess_on_the_line_plan_is_near_the_truth():
    plan = convert(os.path.join(DATA, "line_apartment.png"))
    with open(os.path.join(DATA, "line_apartment.json"), encoding="utf-8") as fh:
        px_per_m = json.load(fh)["px_per_m"]
    H = plan.homography / plan.homography[2, 2]
    true = 1.0 / (px_per_m * math.sqrt(abs(np.linalg.det(H[:2, :2]))))
    assert plan.scale.guessed and plan.scale.sx == pytest.approx(true, rel=0.10)
    assert len(plan.rooms) == 6


def test_first_guess_falls_back_to_the_wall_thickness():
    plan = convert(np.asarray(_drawn_plan(10, 7, 0.25)))  # two doors only
    assert plan.scale.guessed and plan.scale.sx * plan.thickness == pytest.approx(0.20)
    assert "Scale is a guess (walls taken as 0.20 m thick): measure a length you know." in plan.notes


def test_a_wall_thickness_from_the_user_is_not_a_guess():
    plan = convert(os.path.join(DATA, "line_apartment.png"), Settings(wall_m=0.25))
    assert not plan.scale.guessed and plan.scale.sx * plan.thickness == pytest.approx(0.25)
    assert not any(n.startswith("Scale is a guess") for n in plan.notes)
    with pytest.raises(ValueError):
        convert(os.path.join(DATA, "line_apartment.png"), Settings(wall_m=0.0))


# ---- a front door that is a plain gap: the paper inside is then joined to the paper outside
def test_a_plain_gap_front_door_leaves_the_windows_alone():
    plan = convert(np.asarray(_drawn_plan(10, 7, 0.25, 0.12)))
    assert _kinds(plan) == (2, 1), plan.openings
    assert len(plan.rooms) == 2 and all(r.closed for r in plan.rooms)
    front = [o for o in plan.openings if o.exterior and o.kind == "door"]
    assert len(front) == 1 and front[0].horizontal
    x, y = plan.rooms[0].label_point()
    assert not plan.outside[int(y), int(x)]


def test_a_plain_gap_front_door_keeps_narrow_rooms():
    img = _drawn_plan(10, 7, 0.25, 0.12)
    d = ImageDraw.Draw(img)
    d.rectangle((60 + 25, 60 + 105, 60 + 330, 60 + 116), fill="black")  # a 0.80 m wide room in the top left corner
    d.rectangle((60 + 330, 60, 60 + 341, 60 + 116), fill="black")
    d.rectangle((60 + 120, 60 + 105, 60 + 200, 60 + 116), fill="white")  # with a plain gap for a door
    plan = convert(np.asarray(img), Settings(wall_m=0.25))
    assert len(plan.rooms) == 3, [(r.name, plan.room_area_m2(r)) for r in plan.rooms]
    assert min(plan.room_area_m2(r) for r in plan.rooms) == pytest.approx(0.80 * 3.05, rel=0.12)


# ---- thick walls
@pytest.mark.parametrize("wall_m", [0.25, 0.40])
def test_thick_walls_of_a_small_plan(wall_m):
    plan = convert(np.asarray(_drawn_plan(6, 4.5, wall_m)))
    assert _kinds(plan) == (2, 1), plan.openings
    assert len(plan.rooms) == 2 and all(r.closed for r in plan.rooms)
    k = 1600.0 / 600.0  # straightened px per picture px
    assert plan.thickness == pytest.approx(wall_m * 100.0 * k, rel=0.05)


def test_thick_walls_drawn_as_double_lines():
    from scipy import ndimage

    img = np.array(_drawn_plan(6, 4.5, 0.3))
    walls = ndimage.binary_opening(img[:, :, 0] < 60, np.ones((9, 9), dtype=bool))
    img[ndimage.binary_erosion(walls, np.ones((7, 7), dtype=bool))] = 255
    plan = convert(img, Settings(wall_m=0.3))
    assert len(plan.rooms) == 2 and all(r.closed for r in plan.rooms)
    assert _kinds(plan) == (2, 1)


@pytest.mark.parametrize("grey", [False, True])
def test_pure_noise_is_refused_quickly(grey):
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, (1800, 2400, 1 if grey else 3), np.uint8)
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="^No walls found"):
        convert(np.repeat(noise, 3, axis=2) if grey else noise)
    assert time.perf_counter() - t0 < 8.0


def _town() -> np.ndarray:
    """A picture that is no plan: dark blocks of a town in front of a pale sky."""
    img = Image.fromarray(np.repeat(np.linspace(250, 225, 600).astype(np.uint8)[:, None, None], 900, 1).repeat(3, 2))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(3)
    for x in range(60, 840, 65):
        top = int(rng.integers(150, 430))
        d.rectangle([x, top, x + int(rng.integers(18, 46)), 540], fill=(40, 45, 50))
    d.ellipse([690, 40, 780, 130], fill=(60, 50, 40))
    d.rectangle([0, 540, 899, 560], fill=(50, 50, 50))
    return np.asarray(img)


def test_a_doubtful_picture_is_taken_with_a_note():
    plan = convert(_town())
    assert plausible.DOUBT_NOTE in plan.notes
    assert plausible.DOUBT_NOTE == "This doesn't look much like a floor plan: check the result."


def test_plans_get_no_such_note():
    pictures = [os.path.join(DATA, "render_apartment.png"), os.path.join(DATA, "line_apartment.png"),
                np.asarray(_drawn_plan(10, 7, 0.25, 0.12)), np.asarray(_drawn_plan(6, 4.5, 0.4))]
    for picture in pictures:
        assert plausible.DOUBT_NOTE not in convert(picture).notes


def test_only_a_picture_failing_every_sign_is_refused():
    wall = Wall(100, 100, 300, 100, 10, True)
    loose = [wall, Wall(100, 400, 300, 400, 10, True), Wall(500, 150, 500, 350, 10, True)]
    ring = [wall, Wall(300, 100, 300, 300, 10, True), Wall(100, 300, 300, 300, 10, True),
            Wall(100, 100, 100, 300, 10, True)]
    room = [Room("Room 1", box(105, 105, 295, 295))]
    assert plausible.judge(0.2, loose, [], []) == "refuse"
    assert plausible.judge(0.9, loose, [], []) == "doubt"  # its thick strokes are all walls: maybe a plan
    assert plausible.judge(0.2, ring, [], room) == "doubt"
    assert plausible.judge(0.9, ring, [], room) == "plan"
    assert plausible.only_scraps(0.05, loose * 100) and not plausible.only_scraps(0.05, loose)
    assert not plausible.only_scraps(0.5, loose * 1000)  # a big building


# ---- the owner's example: rooms that ran into each other, the entrance taken for a window (29 December)
SPOTS = {"living": (330, 800), "bedroom 1": (780, 480), "bedroom 2": (1200, 600), "bathroom 1": (1330, 930),
         "bathroom 2": (900, 1100), "bedroom 3": (1200, 1250), "utility": (690, 1400), "service": (890, 1450)}


@pytest.fixture(scope="module")
def render_plan():
    return convert(os.path.join(DATA, "render_apartment.png"))


def test_every_room_of_the_render_is_one_of_its_own(render_plan):
    plan = render_plan
    of = {name: [r.name for r in plan.rooms if r.polygon.covers(Point(at))] for name, at in SPOTS.items()}
    assert all(len(v) == 1 for v in of.values()), of
    assert len({v[0] for v in of.values()}) == len(SPOTS), of
    assert all(r.closed for r in plan.rooms)
    corridor = [r.name for r in plan.rooms if r.polygon.covers(Point(1100, 850))]
    assert corridor == of["living"]  # open to the hall, a wall and a door away from bedroom 3


@pytest.mark.parametrize("name, at, kind", (
    ("entrance", (320, 228), "door"), ("bedroom 1", (917, 655), "door"), ("bedroom 2", (1137, 790), "door"),
    ("bedroom 3", (1145, 922), "door"), ("bathroom 1", (1211, 995), "door"), ("bathroom 2", (919, 922), "door"),
    ("bedroom 1's window", (989, 330), "window"), ("bedroom 2's window", (1460, 613), "window"),
    ("bathroom 1's window", (1460, 860), "window"), ("bedroom 3's window", (1215, 1424), "window")))
def test_the_doors_and_windows_of_the_render(render_plan, name, at, kind):
    got = [o for o in render_plan.openings if o.polygon().buffer(8).covers(Point(at))]
    assert [o.kind for o in got] == [kind], (name, got)


def test_a_dark_window_is_not_left_behind_as_a_wall(render_plan):
    for at in ((989, 330), (1457, 613), (1457, 860), (1215, 1438)):
        assert not [w for w in render_plan.walls if w.polygon().covers(Point(at))], at
