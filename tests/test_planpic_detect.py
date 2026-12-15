"""End-to-end floor-plan detection pipeline on both fixtures and edge cases (planpic.detect)."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper.planpic import Plan, Settings, convert
from postterra_sketchmapper.planpic.model import Scale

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
        from shapely.geometry import Point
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
    assert 7 <= len(plan.rooms) <= 14, [(r.name, round(plan.room_area_m2(r), 1), r.closed) for r in plan.rooms]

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
