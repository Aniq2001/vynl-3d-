"""Ornaments from a photo (ornament.py): tracing, the clean-up by symmetry, the frame, the 3D piece, and placing
it in a wall, on a wall or on the ground."""
import math

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import ornament as orn
from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project


@pytest.fixture(scope="module")
def rose():
    return orn.trace(orn.sample_photo("rose", fold=12, tilt=0.85))


@pytest.fixture(scope="module")
def grille():
    return orn.trace(orn.sample_photo("grille"))


def _iou(a, b) -> float:
    return a.intersection(b).area / max(a.union(b).area, 1e-12)


# ---------------------------------------------------------------- tracing
@pytest.mark.parametrize("fold", [5, 8, 12])
def test_a_rose_is_round_with_its_turns_and_mirror(fold):
    tr = orn.trace(orn.sample_photo("rose", fold=fold, tilt=0.85))
    assert tr.shape == "round" and tr.fold == fold and tr.mirror
    assert len(orn._polys(tr.openings)) == 2 * fold + 1  # petals, a ring of small holes, the centre
    assert abs(tr.tilt - 0.85) < 0.03
    assert tr.name == ("Rose window" if fold >= 5 else "Round window")
    assert f"{fold} turns, each mirrored" in tr.summary()
    assert any("straightened" in n for n in tr.notes)


def test_the_clean_trace_repeats_exactly(rose):
    """One clean segment is repeated: the openings turned by one segment (or mirrored) lie on themselves."""
    turned = affinity.rotate(rose.openings, 360.0 / rose.fold, origin=(0, 0))
    assert _iou(turned, rose.openings) > 0.97
    petals = sorted(orn._polys(rose.openings), key=lambda p: -p.area)[1:]  # the centre is the biggest
    areas = np.array([p.area for p in petals[:rose.fold]])
    assert areas.std() / areas.mean() < 0.02


def test_a_blurred_grainy_photo_gives_the_same_piece(rose):
    rough = orn.trace(orn.sample_photo("rose", fold=12, tilt=0.85, blur=2.4, seed=7))
    assert rough.fold == 12 and rough.mirror
    # the same piece up to its turn about the centre (the clean-up may start its segments anywhere)
    best = max(_iou(affinity.rotate(rough.openings, a, origin=(0, 0)), rose.openings) for a in np.arange(0, 30, 0.5))
    assert best > 0.9, best


def test_the_frame_steps_come_from_the_moulding(rose):
    # the sample's frame: a lip, a darker groove and a bright outer band (1.42 field radii of the drawn disc)
    assert len(rose.rings) == 2
    (a0, b0, f0), (a1, b1, f1) = rose.rings
    assert a0 == 0.0 and b0 == a1 and f1 == 1.0 and f0 < f1  # the bright outer band stands forward
    r_hole_edge = 0.88 + 0.045  # the field is the openings' outline: the ring of small holes
    assert abs((1.0 + b1) * r_hole_edge - 1.42) < 0.06


def test_a_grille_repeats_across_and_up(grille):
    assert grille.shape == "rect" and grille.fold == 6 and grille.repeat_up == 3
    assert grille.mirror and grille.mirror_ud
    assert len(orn._polys(grille.openings)) == 18
    assert grille.name == "Grille"
    areas = np.array([p.area for p in orn._polys(grille.openings)])
    inner = np.sort(areas)[4:]  # those at the edge are trimmed by the field's lip
    assert inner.std() / inner.mean() < 0.03


def test_the_choices_override_what_is_found():
    img = orn.sample_photo("rose", fold=12, tilt=0.9)
    plain = orn.trace(img, fold=1, mirror=False)
    assert plain.fold == 1 and not plain.mirror
    thin, thick = orn.trace(img, bars=-0.8), orn.trace(img, bars=0.8)
    assert thick.solid().area > thin.solid().area * 1.05
    assert orn.trace(img, shape="rect").shape == "rect"


def test_a_photo_with_no_openings_is_refused():
    with pytest.raises(ValueError, match="one brightness"):
        orn.trace(np.full((200, 300, 3), 128, np.uint8))
    speckle = np.full((300, 300, 3), 200, np.uint8)
    speckle[140:146, 140:146] = 20  # one tiny dark speck is not an ornament
    with pytest.raises(ValueError, match="No openings"):
        orn.trace(speckle)


def test_frame_steps_from_a_brightness_profile():
    o = np.linspace(0.0, 0.6, 121)
    p = np.where(o < 0.1, 0.55, np.where(o < 0.3, 0.75, 0.45))  # groove, bright band, then the wall
    rings = orn._frame_steps(o, p, 0.18)
    assert len(rings) == 2
    assert abs(rings[0][1] - 0.1) < 0.02 and abs(rings[1][1] - 0.3) < 0.02
    assert rings[1][2] == 1.0 and rings[0][2] == 0.0
    flat = orn._frame_steps(o, np.full_like(o, 0.5), 0.18)
    assert flat == ((0.0, 0.18, 1.0),)


# ---------------------------------------------------------------- the 3D piece
def _closed(part) -> bool:
    """Every edge used once each way (vertices matched by position), and the volume positive (faces out)."""
    V = np.round(np.asarray(part.vertices, float), 7)
    _, ids = np.unique(V, axis=0, return_inverse=True)
    F = ids.reshape(-1)[np.asarray(part.faces).reshape(-1)].reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    edges = {}
    for a, b, c in F:
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    if any(edges.get((b, a), 0) != n for (a, b), n in edges.items()):
        return False
    P = np.asarray(part.vertices, float)[np.asarray(part.faces)]
    vol = np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6
    return vol > 0


def test_the_piece_is_frame_tracery_and_glass(rose):
    parts = orn.build_parts(rose, size=2.0, thickness=0.12, textured=False)
    assert [p.name for p in parts] == ["Rose window frame", "Rose window tracery", "Rose window glass"]
    assert parts[2].color == rose.glass_colour and parts[1].color == rose.solid_colour
    for p in parts[1:]:
        assert _closed(p), p.name
    V = np.vstack([p.vertices for p in parts])
    lo, hi = V.min(axis=0), V.max(axis=0)
    assert abs((hi[0] - lo[0]) - 2.0) < 0.01 and abs(lo[2]) < 1e-6 and abs(hi[2] - 2.0) < 0.01
    L = orn.layout(rose, 2.0, 0.12, "wall")
    assert abs(lo[1] + L.proud) < 1e-6 and abs(hi[1] - L.depth) < 1e-6  # proud of the wall, back in the recess
    tracery = parts[1].vertices
    assert abs(np.ptp(tracery[:, 1]) - 0.12) < 1e-6
    # each ring of the frame is closed on its own
    ring = orn.build_parts(orn.Trace(**{**rose.__dict__, "rings": rose.rings[:1]}), 2.0, 0.12, textured=False)[0]
    assert _closed(ring)


def test_without_glass_and_with_real_textures(rose):
    parts = orn.build_parts(rose, glass=False, textured=True)
    assert len(parts) == 2 and all(p.image is not None and p.uv is not None for p in parts)


def test_hung_and_standing_pieces_sit_in_front_of_the_wall_and_on_their_middle(rose):
    hung = np.vstack([p.vertices for p in orn.build_parts(rose, place="facade", textured=False)])
    assert hung[:, 1].max() <= 1e-9  # all in front of the wall's face
    stand = np.vstack([p.vertices for p in orn.build_parts(rose, place="ground", textured=False)])
    assert abs(stand[:, 1].max() + stand[:, 1].min() + orn.layout(rose, 2.0, 0.12, "ground").proud) < 0.02


def test_outline_matches_the_frame(rose, grille):
    pts = orn.outline(rose, 2.0)
    assert len(pts) == orn.CIRCLE_SIDES and np.allclose(pts[0], (0, 0))
    assert abs(np.ptp(pts[:, 0]) - 2.0) < 0.01 and abs(pts[:, 1].max() - 2.0) < 1e-6
    rect = orn.outline(grille, 3.0)
    assert len(rect) == 4 and abs(np.ptp(rect[:, 0]) - 3.0) < 1e-9
    assert orn.default_size(grille) == pytest.approx(1.2 * grille.outer[0] / grille.outer[1], abs=0.01)


# ---------------------------------------------------------------- placing
@pytest.fixture
def scene():
    prj = Project()
    b = prj.add_building(box(0, 0, 12, 8), 9.0, base_z=0.0)
    return prj, b


def test_pushed_into_a_wall_in_one_undo_step(scene, rose):
    prj, b = scene
    steps = len(prj._undo)
    g, nb = orn.place(prj, rose, "wall", 2.0, 0.12, bid=b.id, point=(6.0, 0.0, 5.0), normal=(0, -1, 0))
    assert len(prj._undo) == steps + 1
    s = nb.solid
    assert s.is_closed()
    L = orn.layout(rose, 2.0, 0.12, "wall")
    area = 0.5 * orn.CIRCLE_SIDES * math.sin(2 * math.pi / orn.CIRCLE_SIDES)  # the 96-gon of radius 1 m
    assert abs((12 * 8 * 9 - s.volume()) - area * L.depth) < 1e-3
    assert np.allclose(g.matrix[:3, 3], (6.0, 0.0, 4.0))  # centred on the click
    cd = prj.definition(g.definition)
    assert cd.attributes["type"] == orn.KIND and cd.glue == "vertical"
    assert prj.model(g.models[0]).source == orn.SOURCE + rose.key
    ops = ds.openings_on(prj, b.id)
    assert len(ops) == 1 and ops[0][0] == "ornament" and abs(ops[0][2]["depth"] - L.depth) < 1e-4
    prj.undo()
    assert prj.building(b.id).solid is None and not prj.groups and not prj.models


def test_copies_share_one_component_and_a_new_roof_keeps_them(scene, rose):
    prj, b = scene
    orn.place(prj, rose, "wall", 2.0, 0.12, bid=b.id, point=(3.0, 0.0, 5.0), normal=(0, -1, 0))
    orn.place(prj, rose, "wall", 2.0, 0.12, bid=b.id, point=(0.0, 4.0, 5.0), normal=(-1, 0, 0))
    assert len(prj.definitions) == 1 and len(prj.groups) == 2
    orn.place(prj, rose, "wall", 1.5, 0.12, bid=b.id, point=(9.0, 0.0, 5.0), normal=(0, -1, 0))
    assert len(prj.definitions) == 2  # another size, another component
    walls = prj.building(b.id).solid
    before = walls.volume()
    nb = ds.apply_roof(prj, "roof_hip", b.id)
    assert len(ds.openings_on(prj, b.id)) == 3
    # the roof is a piece of its own on the walls (roofs.py): the walls keep the three recesses as they were
    assert nb.solid is walls and nb.roof is not None and nb.roof.spec.kind == "hip"
    whole = roofs.whole(nb)
    assert abs((12 * 8 * 9 + nb.roof.solid.volume() - whole.volume()) - (12 * 8 * 9 - before)) < 1e-3


def test_it_slides_along_the_wall_to_fit_or_says_why_not(scene, rose):
    prj, b = scene
    g, _ = orn.place(prj, rose, "wall", 2.0, 0.12, bid=b.id, point=(0.3, 0.0, 8.8), normal=(0, -1, 0))
    o = g.matrix[:3, 3]
    assert o[0] - 1.0 >= ds.MARGIN - 1e-6 and o[2] + 2.0 <= 9.0 - ds.MARGIN + 1e-6
    with pytest.raises(ValueError, match="no room"):
        orn.place(prj, rose, "wall", 9.5, 0.12, bid=b.id, point=(6.0, 0.0, 4.0), normal=(0, -1, 0))


def test_hung_on_a_wall_and_stood_on_the_ground(scene, grille):
    prj, b = scene
    g, nb = orn.place(prj, grille, "facade", 3.0, 0.06, bid=b.id, point=(6.0, 0.0, 3.0), normal=(0, -1, 0))
    assert nb is None and prj.building(b.id).solid is None  # nothing cut
    lo, hi = prj.model(g.models[0]).bounds()
    assert hi[1] <= 1e-6 and abs((hi[0] - lo[0]) - 3.0) < 1e-6
    g2, _ = orn.place(prj, grille, "ground", 3.0, 0.06, position=(20.0, 5.0, 0.0), turn_deg=90)
    lo, hi = prj.model(g2.models[0]).bounds()
    assert abs(lo[2]) < 1e-6 and abs((hi[1] - lo[1]) - 3.0) < 1e-6  # turned to run along y
    assert prj.definition(g2.definition).glue == "horizontal"
    assert not ds.openings_on(prj, b.id)


def test_saved_and_opened_again(scene, rose, tmp_path):
    prj, b = scene
    orn.place(prj, rose, "wall", 2.0, 0.12, bid=b.id, point=(6.0, 0.0, 5.0), normal=(0, -1, 0))
    path = tmp_path / "rose.ptsm"
    prj.save(str(path))
    back = Project.open(str(path))
    cd = back.definitions[0]
    assert cd.attributes["type"] == orn.KIND and cd.attributes["ornament"] == rose.key
    assert len(orn.outline_from(cd.attributes["outline"])) == orn.CIRCLE_SIDES
    assert len(ds.openings_on(back, b.id)) == 1
    names = sorted(p.name for p in back.models[0].parts)
    assert names == ["Rose window frame", "Rose window glass", "Rose window tracery"]
