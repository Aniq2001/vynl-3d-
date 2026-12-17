"""Scans without a window: picking the point under the mouse, boxes and slices, several scans, and the check of the
model against the scan (scan_pick.py, scan_box.py, scans.py, scan_check.py)."""
import csv
import json
import shutil
import zipfile

import numpy as np
import pytest
from shapely.geometry import box as rect

from postterra_sketchmapper import scan_box as sbx
from postterra_sketchmapper import scan_check as sc
from postterra_sketchmapper import scans, turning
from postterra_sketchmapper.loaders import PointCloud, load_file
from postterra_sketchmapper.project import KNOWN_KEYS, Project
from postterra_sketchmapper.scan_pick import PointPicker


# ------------------------------------------------------------------------------------------------- picking
def slow_pick(P, o, d, r0, r1):
    q = P - o
    z = q @ d
    off = np.sqrt(np.maximum((q * q).sum(1) - z * z, 0))
    ok = (z > 0) & (off <= r0 + r1 * z)
    return ok, z, off


def test_pick_gives_a_scan_point_on_the_front_surface():
    rng = np.random.default_rng(3)
    front = np.column_stack([rng.uniform(0, 20, 40_000), np.zeros(40_000), rng.uniform(0, 8, 40_000)])
    back = front + [0, 12, 0]
    P = np.vstack([back, front])
    pk = PointPicker(P)
    cam = np.array([10.0, -30.0, 2.0])
    for _ in range(60):
        to = np.array([rng.uniform(1, 19), 0, rng.uniform(1, 7)]) - cam
        d = to / np.linalg.norm(to)
        h = pk.pick(cam, d, 0.0, 0.004)
        ok, z, off = slow_pick(P, cam, d, 0.0, 0.004)
        assert h is not None and h.index >= 40_000 and np.array_equal(h.point, P[h.index])  # never the wall behind
        mine = ok & (np.arange(len(P)) >= 40_000)
        assert off[h.index] == pytest.approx(off[mine].min(), abs=0.03)  # about the nearest one to the mouse


def test_pick_respects_a_wall_a_box_and_nothing_near():
    P = np.array([[0, 5, 0], [0, 15, 0], [3, 5, 0]], float)
    pk = PointPicker(P)
    o, d = np.zeros(3), np.array([0.0, 1.0, 0.0])
    assert pk.pick(o, d, 0.1, 0).index == 0
    assert pk.pick(o, d, 0.1, 0, wall=3.0) is None  # both behind a model's face
    assert pk.pick(o, d, 0.1, 0, keep=lambda p: p[:, 1] > 10).index == 1
    assert pk.pick(o, -d, 0.1, 0) is None and pk.pick(o + [1.5, 0, 0], d, 0.1, 0) is None
    for empty in (np.zeros((0, 3)), np.full((4, 3), np.nan)):
        assert PointPicker(empty).pick(o, d, 1.0, 0) is None
    one = PointPicker(np.array([[0, 5, 0], [np.nan, 0, 0], [0, 5, 0.0]]))
    assert one.pick(o, d, 0.1, 0).index in (0, 2)


def test_points_in_a_box_are_all_found():
    P = np.random.default_rng(0).uniform(-50, 50, (200_000, 3))
    lo, hi = np.array([-3.0, 10, -20]), np.array([9.0, 14, 33])
    want = np.flatnonzero(((P >= lo) & (P <= hi)).all(axis=1))
    assert np.array_equal(np.sort(PointPicker(P).in_box(lo, hi)), want)


# ------------------------------------------------------------------------------------------------- boxes and slices
def test_boxes_and_slices():
    P = np.array([[0, 0, 0], [1, 1, 1], [2, 0, 0], [0, 0, 5], [1.4, 1.4, 0]], float)
    assert sbx.box((0, 0, 0), (2, 2, 2)).holds(P).tolist() == [True, True, False, False, False]
    assert sbx.box((0, 0, 0), (2, 2, 2), 45).holds(P).tolist() == [True, False, False, False, False]
    assert sbx.box((0, 0, 0), (4, 1, 1), 90).holds([[0, 1.9, 0], [1.9, 0, 0]]).tolist() == [True, False]
    assert sbx.level_slice(1.0, 0.2).holds(P).tolist() == [False, True, False, False, False]
    assert sbx.upright_slice((0, 0), (1, 1), 0.1).holds(P).tolist() == [True, True, False, True, True]
    assert sbx.around((0, 0, 0), (1, 1, 1), 0.5).holds([[-0.5, 0, 1.5], [1.6, 0, 0]]).tolist() == [True, False]
    for bad in (lambda: sbx.level_slice(1, 0), lambda: sbx.box((0, 0, 0), (1, -1, 1)),
                lambda: sbx.upright_slice((1, 1), (1, 1), 0.1), lambda: sbx.level_slice(1, float("nan"))):
        with pytest.raises(ValueError):
            bad()


# ------------------------------------------------------------------------------------------------- several scans
E0, N0 = 412_345.0, 171_234.0


def write_xyz(path, P):
    np.savetxt(path, P, fmt="%.4f")
    return path


@pytest.fixture
def two_files(tmp_path):
    rng = np.random.default_rng(5)
    a = rng.uniform([0, 0, 0], [30, 20, 6], (3000, 3)) + [E0, N0, 12]
    b = rng.uniform([30, 0, 0], [55, 20, 6], (2500, 3)) + [E0, N0, 12]  # right beside it
    return write_xyz(tmp_path / "a.xyz", a), write_xyz(tmp_path / "b.xyz", b), a, b


def real(prj, pc):
    return pc.points + prj.offset


def test_a_second_scan_lies_where_its_map_coordinates_say(two_files, tmp_path):
    fa, fb, a, b = two_files
    prj = Project()
    prj.load(fa)
    row, note = scans.add(prj, fb)
    assert note == "" and np.abs(prj.scan_clouds[row["id"]].points).max() < 100  # kept near 0
    np.testing.assert_allclose(real(prj, prj.scan_clouds[row["id"]]), b, atol=1.5e-4)
    with pytest.raises(ValueError, match="already"):
        scans.add(prj, fb)
    with pytest.raises(ValueError, match="already"):
        scans.add(prj, fa)
    # small local coordinates beside small ones; far away ones get a warning
    far = write_xyz(tmp_path / "far.xyz", b + [400_000, 0, 0])
    assert "km from the main scan" in scans.add(prj, far)[1]


def test_turned_scan_save_open_and_moved_folder(two_files, tmp_path):
    fa, fb, a, b = two_files
    prj = Project()
    prj.load(fa)
    sid = scans.add(prj, fb)[0]["id"]
    before = prj.scan_clouds[sid].points.copy()
    turning.turn_scan(prj, 30)
    assert scans.follow_turn(prj) and not scans.follow_turn(prj)
    t = prj.data.turned
    np.testing.assert_allclose(prj.scan_clouds[sid].points, before @ t[:3, :3].T + t[:3, 3], atol=1e-9)
    scans.entry(prj, sid).update(visible=False, color=[255, 0, 0], name="North side")
    assert prj.has_unsaved_changes
    work = tmp_path / "work"
    work.mkdir()
    for f in (fa, fb):
        shutil.copy(f, work)
    scans.entry(prj, sid)["path"] = str(work / "b.xyz")
    prj.source = str(work / "a.xyz")
    prj.save(work / "d.ptsm")
    assert not prj.has_unsaved_changes
    doc = json.loads(zipfile.ZipFile(work / "d.ptsm").read("project.json"))
    assert doc["more_scans"]["scans"][0]["near"] == "b.xyz" and set(doc) <= KNOWN_KEYS
    back = Project.open(work / "d.ptsm")
    e = back.more_scans[0]
    assert (e["name"], e["visible"], e["color"]) == ("North side", False, [255, 0, 0])
    np.testing.assert_allclose(back.scan_clouds[e["id"]].points, prj.scan_clouds[sid].points, atol=1e-6)
    assert not back.has_unsaved_changes and not scans.shown(back)[1:]
    # the folder goes somewhere else: the file beside the project is found; without it the rest still opens
    moved = tmp_path / "moved"
    shutil.move(str(work), str(moved))
    back = Project.open(moved / "d.ptsm")
    assert back.more_scans[0]["path"] == str((moved / "b.xyz").resolve()) and not scans.missing(back)
    (moved / "b.xyz").unlink()
    back = Project.open(moved / "d.ptsm")
    assert [m["name"] for m in scans.missing(back)] == ["North side"] and len(back.more_scans) == 1
    back.save(moved / "d2.ptsm")  # and the scan is still named in the file saved again
    assert Project.open(moved / "d2.ptsm").more_scans[0]["shift"] == e["shift"]
    scans.find_again(back, back.more_scans[0]["id"], fb)
    assert not scans.missing(back)


def test_make_main_and_back_stays_in_place(two_files, tmp_path):
    fa, fb, a, b = two_files
    prj = Project()
    prj.load(fa)
    prj.add_building(rect(0, 0, 4, 4), 3.0)
    sid = scans.add(prj, fb)[0]["id"]
    turning.turn_scan(prj, 20)
    scans.follow_turn(prj)
    A, B = prj.data.points.copy(), prj.scan_clouds[sid].points.copy()
    scans.make_main(prj, sid)
    assert prj.source == str(fb.resolve()) and len(prj.buildings) == 1 and len(prj.more_scans) == 1
    np.testing.assert_array_equal(prj.data.points, B)
    np.testing.assert_array_equal(prj.scan_clouds[prj.more_scans[0]["id"]].points, A)
    prj.save(tmp_path / "m.ptsm")
    back = Project.open(tmp_path / "m.ptsm")
    np.testing.assert_allclose(back.data.points, B, atol=1e-6)
    np.testing.assert_allclose(back.scan_clouds[back.more_scans[0]["id"]].points, A, atol=1e-6)
    scans.make_main(back, back.more_scans[0]["id"])
    np.testing.assert_allclose(back.data.points, A, atol=1e-6)
    scans.remove(back, back.more_scans[0]["id"])
    assert not back.more_scans and not back.scan_clouds


def test_first_scan_into_an_empty_design_and_beside_buildings(two_files, tmp_path):
    fa, fb, a, b = two_files
    prj = Project()
    row, _ = scans.add(prj, fa)
    assert row["id"] == 0 and prj.is_point_cloud and not prj.more_scans
    np.testing.assert_allclose(real(prj, prj.data), a, atol=1.5e-4)
    prj = Project()  # drawn near 0, no scan: the local scan comes in as it is and the building stays
    prj.add_building(rect(0, 0, 4, 4), 3.0)
    local = write_xyz(tmp_path / "local.xyz", a - [E0, N0, 12])
    scans.add(prj, local)
    assert len(prj.buildings) == 1 and prj.is_point_cloud
    prj.save(tmp_path / "x.ptsm")
    np.testing.assert_allclose(Project.open(tmp_path / "x.ptsm").data.points, prj.data.points, atol=1e-9)


def test_other_coordinate_system_and_bad_files_are_refused(two_files, tmp_path):
    fa, fb, *_ = two_files
    prj = Project()
    prj.load(fa)
    prj.location = type(prj.location)(epsg=32649)
    other = load_file(fb)
    other.epsg = 32650
    with pytest.raises(ValueError, match="another coordinate system"):
        scans.add(prj, fb, other)
    (tmp_path / "bad.xyz").write_text("no numbers here\n")
    with pytest.raises(Exception):
        scans.add(prj, tmp_path / "bad.xyz")
    assert not prj.more_scans and not prj.scan_clouds


def test_one_scan_saves_as_before_and_odd_entries_do_no_harm(two_files, tmp_path):
    prj = Project()
    prj.load(two_files[0])
    prj.save(tmp_path / "one.ptsm")
    assert "more_scans" not in json.loads(zipfile.ZipFile(tmp_path / "one.ptsm").read("project.json"))
    for odd in ("x", [1], {"scans": 3}, {"scans": [4, {}, {"path": "q.xyz", "shift": "zz", "color": [1]}], "main": 5}):
        p = Project.from_dict(dict(prj.to_dict(), more_scans=odd))
        assert len(p.more_scans) == (1 if isinstance(odd, dict) and isinstance(odd["scans"], list) else 0)
    prj.new_scene()
    assert not prj.more_scans


# ------------------------------------------------------------------------------------------------- the check
def shell_points(n, gap, rng, w=10.0, d=8.0, h=6.0):
    """Points *gap* in front of the four walls of a w x d x h block and of its roof, away from the edges."""
    u, v = rng.uniform(0.5, 1, n) , rng.uniform(0.1, 0.9, n)
    out = []
    for k in range(5):
        a, b = u[k::5] - 0.25, v[k::5]
        out.append([np.column_stack([a * w, np.full(len(a), -gap), b * h]),
                    np.column_stack([a * w, np.full(len(a), d + gap), b * h]),
                    np.column_stack([np.full(len(a), -gap), a * d, b * h]),
                    np.column_stack([np.full(len(a), w + gap), a * d, b * h]),
                    np.column_stack([a * w, b * d, np.full(len(a), h + gap)])][k])
    return np.vstack(out)


def test_check_is_right_to_the_millimetre():
    rng = np.random.default_rng(2)
    prj = Project()
    b = prj.add_building(rect(0, 0, 10, 8), 6.0, base_z=0.0)
    out, inside = shell_points(5000, 0.012, rng), shell_points(5000, -0.030, rng)
    far = rng.uniform([20, 20, 0], [30, 30, 5], (5000, 3))
    c = sc.check(sc.surfaces_of(prj, [b.id], []), [PointPicker(np.vstack([out, inside, far]))], reach=0.5, skip_low=0)
    assert len(c.distance) == 10_000 and c.signed.all() and c.step == 1
    d = np.empty(15_000)
    d[c.index] = c.distance
    np.testing.assert_allclose(d[:5000], 0.012, atol=1e-9)
    np.testing.assert_allclose(d[5000:10_000], -0.030, atol=1e-9)
    f = c.figures
    assert f["mean"] == pytest.approx(-0.009) and f["mean size"] == pytest.approx(0.021)
    assert f["rms"] == pytest.approx(np.sqrt((0.012 ** 2 + 0.030 ** 2) / 2)) and f["95 % within"] == pytest.approx(0.030)
    assert f["shares"] == pytest.approx({0.01: 0.0, 0.02: 0.5, 0.05: 1.0, 0.10: 1.0})


def test_check_corners_a_turned_house_a_hole_and_map_size_numbers():
    """Against distances worked out another way: shapely in plan, for points beside the walls."""
    from shapely import affinity, contains_xy, distance, points

    ring = rect(0, 0, 12, 9).difference(rect(4, 3, 7, 6))
    ring = affinity.translate(affinity.rotate(ring, 27), 4000, -3000)
    prj = Project()
    b = prj.add_building(ring, 5.0, base_z=0.0)
    rng = np.random.default_rng(4)
    x0, y0, x1, y1 = ring.bounds
    P = np.column_stack([rng.uniform(x0 - 1, x1 + 1, 30_000), rng.uniform(y0 - 1, y1 + 1, 30_000), np.full(30_000, 2.5)])
    c = sc.check(sc.surfaces_of(prj, [b.id], []), [PointPicker(P)], reach=0.8, skip_low=0)
    want = distance(ring.boundary, points(c.points[:, :2])) * np.where(contains_xy(ring, *c.points[:, :2].T), -1, 1)
    np.testing.assert_allclose(c.distance, want, atol=1e-6)
    assert len(c.distance) == (distance(ring.boundary, points(P[:, :2])) <= 0.8).sum()


def test_check_models_grounds_open_shapes_and_the_nearer_thing(tmp_path):
    from postterra_sketchmapper.loaders import MeshPart

    prj = Project()
    a, b = prj.add_building(rect(0, 0, 4, 4), 3.0), prj.add_building(rect(5, 0, 9, 4), 3.0)
    sheet = prj._add_geo_model("Sheet", [MeshPart(np.array([[0, 20, 0], [4, 20, 0], [4, 20, 4], [0, 20, 4.0]]),
                                                  np.array([[0, 1, 2], [0, 2, 3]]))], "x")
    ground = prj._add_geo_model("Ground", [MeshPart(np.array([[20, 0, 1], [30, 0, 1], [30, 10, 1], [20, 10, 1.0]]),
                                                    np.array([[0, 1, 2], [0, 2, 3]]))], "sandbox:terrain")
    P = np.array([[4.4, 2, 1.5], [4.7, 2, 1.5], [2, 20.1, 2], [2, 19.9, 2], [25, 5, 1.05], [25, 5, 0.9]])
    c = sc.check(sc.surfaces_of(prj, [a.id, b.id], [sheet.id, ground.id]), [PointPicker(P)], 0.6, 0)
    by = {int(i): (round(float(d), 9), bool(s), c.names[o]) for i, d, s, o in
          zip(c.index, c.distance, c.signed, c.owner)}
    na, nb = (x.name or f"Building {x.id}" for x in (a, b))
    assert by == {0: (0.4, True, na), 1: (0.3, True, nb), 2: (0.1, False, "Sheet"), 3: (0.1, False, "Sheet"),
                  4: (0.05, True, "Ground"), 5: (-0.1, True, "Ground")}
    text = sc.report(c, "T", ["a"])
    assert "Within 5 cm" in text and "from the 4 points" in text and "Each thing" in text
    assert sc.save_csv(c, tmp_path / "c.csv", (1000, 2000, 0)) == 6
    rows = list(csv.DictReader(open(tmp_path / "c.csv", encoding="utf-8-sig")))
    assert float(rows[0]["E"]) == pytest.approx(c.points[0, 0] + 1000) and rows[0]["Distance (m)"] == "0.4000"


def test_check_samples_leaves_out_the_ground_and_says_when_empty():
    prj = Project()
    b = prj.add_building(rect(0, 0, 10, 8), 6.0, base_z=0.0)
    s = sc.surfaces_of(prj, [b.id], [])
    P = shell_points(50_000, 0.01, np.random.default_rng(1))
    floor = np.random.default_rng(1).uniform([-0.4, -0.4, 0.0], [0, 8, 0.05], (5000, 3))
    pk = [PointPicker(np.vstack([P, floor]))]
    c = sc.check(s, pk, 0.5, 0.2, max_points=10_000)
    assert c.step == 5 and len(c.distance) == 10_000 and "one in 5 of" in sc.report(c)
    assert c.figures["mean"] == pytest.approx(0.01)
    none = sc.check(s, [PointPicker(P + 100)], 0.5, 0.2)
    assert none.figures.get("points", 0) == 0 and "No scan points" in sc.report(none)
    with pytest.raises(ValueError):
        sc.check([], pk)
