"""Khubaib's festival outfits: pictures cut from the user's character sheet, their heights, the dragon's wave; his
outfit meshes, greeting and head point; dressing only the view's drawing of him."""
import json
import types

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage, signal

from postterra_sketchmapper import khubaib as kb
from postterra_sketchmapper.project import Project

FIG = kb.ART.parent
OUTFITS = ("cny", "raya", "gawai", "halloween", "christmas")
GREETINGS = {"cny": "Gong Xi Fa Cai!", "raya": "Selamat Hari Raya! Maaf zahir dan batin.",
             "gawai": "Selamat Hari Gawai! Gayu guru, gerai nyamai!", "halloween": "Happy Halloween!",
             "christmas": "Merry Christmas!"}


def test_cut_picture_is_what_cutout_does():
    rgb, him = kb.cut_picture(np.asarray(Image.open(kb.ART).convert("RGB")))
    assert np.array_equal(rgb, kb.cutout()[0]) and np.array_equal(him, kb.cutout()[1])


@pytest.mark.parametrize("outfit", OUTFITS)
def test_outfit_picture_is_on_white_paper(outfit):
    a = np.asarray(Image.open(FIG / f"khubaib_{outfit}.png").convert("RGB"))
    assert 1000 <= a.shape[0] <= 1500
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    assert (edge.min(axis=1) >= 244).mean() > 0.98


def test_outfit_heights_table():
    h = json.loads((FIG / "khubaib_outfits.json").read_text(encoding="utf-8"))["heights"]
    assert set(h) == set(OUTFITS)
    assert h["halloween"] == pytest.approx(1.77, abs=0.03)  # no headwear: the man himself
    assert 1.80 < h["christmas"] < 1.92 and h["gawai"] > 1.95  # Santa hat; hornbill feathers
    assert all(1.70 <= v <= 2.40 for v in h.values())


def test_dragon_wave():
    pts = np.array(json.loads((FIG / "dragon_wave.json").read_text(encoding="utf-8"))["points"])
    assert len(pts) == 64 and ((pts >= 0) & (pts <= 1)).all()
    assert pts[0, 0] < 0.1 and pts[-1, 0] > 0.85 and (np.diff(pts[:, 0]) > 0).all()
    y = pts[:, 1]
    crests, _ = signal.find_peaks(-y, prominence=0.15)  # y grows downward: a crest is a low y
    troughs, _ = signal.find_peaks(y, prominence=0.15)
    assert len(crests) >= 2 and len(troughs) >= 2 and np.ptp(y) > 0.4


@pytest.mark.parametrize("outfit", OUTFITS)
def test_outfit_mesh_stands_on_his_spot_at_its_height(outfit):
    part = kb.mesh_part(outfit)
    v = part.vertices
    assert v[:, 2].min() == pytest.approx(0.0, abs=0.005)
    assert v[:, 2].max() == pytest.approx(kb.full_height(outfit), abs=0.01)
    assert np.allclose(v[:, 1], 0.0)
    feet = v[v[:, 2] < 0.04]
    assert abs(feet[:, 0].min() + feet[:, 0].max()) < 0.06 and np.ptp(feet[:, 0]) < 0.45
    assert ndimage.label(kb.cutout(outfit)[1])[1] == 1
    assert part.image is kb.picture(outfit)


def test_unknown_or_missing_outfit_is_his_polo(monkeypatch, tmp_path):
    assert kb.outfit_or_everyday("easter") == "" and kb.outfit_or_everyday(7) == ""
    assert kb.full_height("easter") == kb.HEAD_TOP and kb.picture("easter") is kb.picture()
    monkeypatch.setattr(kb, "FIGURES", tmp_path)  # the outfit pictures are gone
    assert kb.outfit_or_everyday("cny") == ""


def test_greeting_names_the_festival():
    title, everyday = kb.greeting(10)
    rest = everyday.split("welcome to your new design! ", 1)[1]
    for outfit, words in GREETINGS.items():
        assert kb.greeting(10, outfit) == (title, f"{words} Welcome to your new design! {rest}")
    assert kb.greeting(10, "") == (title, everyday)


def test_head_point_is_above_the_costume():
    m = types.SimpleNamespace(matrix=np.eye(4))
    assert kb.head_point(m, "gawai")[2] == pytest.approx(kb.full_height("gawai") + 0.12)
    assert kb.head_point(m)[2] == pytest.approx(kb.HEAD_TOP + 0.12)


def _design_with_him():
    prj = Project()
    _g, m = kb.add_figure(prj, (5.0, 3.0, 0.0), undo=False)
    return prj, m


def test_dressed_swaps_only_the_drawing():
    prj, m = _design_with_him()
    before = [(o.name, o.vertices.copy(), o.image) for o in prj.model_objects()]
    objs = prj.model_objects()
    assert kb.dressed(objs, prj, "") is objs
    him = [o for o in kb.dressed(objs, prj, "cny") if o.model_id == m.id]
    assert len(him) == 1 and him[0].image is kb.picture("cny")
    assert him[0].vertices[:, 2].max() == pytest.approx(kb.full_height("cny"), abs=0.01)
    feet = him[0].vertices[him[0].vertices[:, 2] < 0.04]
    assert abs(np.median(feet[:, 0]) - 5.0) < 0.1 and abs(np.median(feet[:, 1]) - 3.0) < 0.01
    after = prj.model_objects()  # the design itself still has his polo
    assert [(o.name, o.image) for o in after] == [(n, i) for n, _v, i in before]
    assert all(np.array_equal(o.vertices, v) for o, (_n, v, _i) in zip(after, before))
    assert m.parts[0].image is kb.picture()


def test_painted_or_changed_him_keeps_his_look():
    prj, m = _design_with_him()
    m.color = (200, 30, 30)  # Paint Bucket
    objs = prj.model_objects()
    assert all(a is b for a, b in zip(kb.dressed(objs, prj, "cny"), objs))
    m.color = None
    m.parts.append(kb.mesh_part())  # no longer his single drawing
    objs = prj.model_objects()
    assert all(a is b for a, b in zip(kb.dressed(objs, prj, "cny"), objs))


@pytest.mark.parametrize("how", ("colour", "picture", "group"))
def test_painted_with_the_paint_bucket_he_keeps_his_look(how):
    """The real Paint Bucket swaps his part for a painted one (his model's colour stays None)."""
    from postterra_sketchmapper import design_materials as dm

    prj, m = _design_with_him()
    if how == "colour":
        dm.paint_part(prj, m.id, 0, colour=(200, 30, 30))
    elif how == "picture":
        img = np.full((64, 64, 3), (40, 120, 200), np.uint8)
        img[::8] = 0
        dm.paint_part(prj, m.id, 0, image=img, tile=(1.0, 1.0))
    else:
        dm.paint_models(prj, [m.id], colour=(10, 200, 10))
    m = prj.model(m.id)
    objs = prj.model_objects()
    assert all(a is b for a, b in zip(kb.dressed(objs, prj, "cny"), objs))
    assert kb.worn(m, "gawai") == ""  # his bubble points at his own head, not a headdress he isn't wearing


def test_worn_is_the_outfit_on_an_untouched_him():
    prj, m = _design_with_him()
    assert kb.worn(m, "gawai") == "gawai" and kb.worn(m, "") == "" and kb.worn(m, "easter") == ""


def test_a_new_outfit_changes_the_view_only_where_he_wears_it():
    from postterra_sketchmapper import design_materials as dm

    prj = Project()
    assert not kb.outfit_changes(prj, "", "cny")  # nobody in the design to dress: nothing to redraw
    _g, m = kb.add_figure(prj, (0.0, 0.0, 0.0), undo=False)
    assert kb.outfit_changes(prj, "", "cny") and kb.outfit_changes(prj, "cny", "raya")
    assert not kb.outfit_changes(prj, "cny", "cny") and not kb.outfit_changes(prj, "easter", "")
    dm.paint_part(prj, m.id, 0, colour=(200, 30, 30))
    assert not kb.outfit_changes(prj, "", "cny")  # painted: he keeps his look whatever the theme


def test_view_mesh_and_bounds_follow_what_he_wears():
    from postterra_sketchmapper import design_materials as dm

    prj, m = _design_with_him()
    v, f = kb.view_mesh(m, "gawai")
    assert v[:, 2].max() == pytest.approx(kb.full_height("gawai"), abs=0.01) and f.max() < len(v)
    lo, hi = kb.view_bounds(m, "gawai")
    assert hi[2] == pytest.approx(kb.full_height("gawai"), abs=0.01)
    assert lo[0] < 5.0 < hi[0] and lo[1] <= 3.0 <= hi[1]  # at his own place
    pv_, pf = m.world_mesh()
    v0, f0 = kb.view_mesh(m, "")
    assert np.array_equal(v0, pv_) and np.array_equal(f0, pf)
    assert all(np.array_equal(a, b) for a, b in zip(kb.view_bounds(m, ""), m.bounds()))
    dm.paint_part(prj, m.id, 0, colour=(200, 30, 30))
    m = prj.model(m.id)
    assert kb.view_bounds(m, "gawai")[1][2] == pytest.approx(m.bounds()[1][2])


def test_a_broken_outfit_picture_is_his_polo(monkeypatch, tmp_path):
    good = (kb.FIGURES / "khubaib_cny.png").read_bytes()
    (tmp_path / "khubaib_cny.png").write_bytes(good[: len(good) // 3])  # cut short
    (tmp_path / "khubaib_raya.png").write_bytes(b"not a picture")
    monkeypatch.setattr(kb, "FIGURES", tmp_path)
    assert kb.outfit_or_everyday("cny") == "" and kb.outfit_or_everyday("raya") == ""
    prj, _m = _design_with_him()
    objs = prj.model_objects()
    assert kb.dressed(objs, prj, "cny") is objs


def test_mirrored_him_is_dressed_facing_the_same_way():
    prj, m = _design_with_him()
    m.matrix = m.matrix @ np.diag([-1.0, 1.0, 1.0, 1.0])

    def facing(o):
        a, b, c = (o.vertices[o.faces[:, k]] for k in range(3))
        return np.sign(np.cross(b - a, c - a)[:, 1].sum())

    everyday = next(o for o in prj.model_objects() if o.model_id == m.id)
    him = next(o for o in kb.dressed(prj.model_objects(), prj, "cny") if o.model_id == m.id)
    assert facing(him) == facing(everyday)
