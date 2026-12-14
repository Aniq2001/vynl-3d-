"""The Sarawak kind's shared groundwork (design_sarawak.py): the kind comes last, after Church; pieces register
themselves (designs, builders, round openings, their own opening outlines, wall pieces that stand on the floor like
a door, pieces that go onto a pitched roof's ridge, words for their colours); the lathe makes closed round solids."""
from collections import Counter

import math

import numpy as np
import pytest

from postterra_sketchmapper import design_church as dc
from postterra_sketchmapper import design_sarawak as sw
from postterra_sketchmapper import designs as ds


def _closed_and_outward(V, F):
    V, F = np.asarray(V, float), np.asarray(F)
    edges = Counter(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])))
    assert all(edges[(b, a)] == k for (a, b), k in edges.items()), "open or turned edges"
    t = V[F]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def test_the_sarawak_kinds_come_after_church_in_order():
    after = ds.CATEGORIES[ds.CATEGORIES.index("Church") + 1:]
    assert after == tuple(k for k in sw.KINDS if any(d.category == k for d in ds.DESIGNS))  # each once it has pieces
    for k in after:
        assert len(ds.in_category(k)) >= 2, k


def test_the_lathe_turns_a_profile_into_a_closed_round_solid():
    # a cylinder of radius 1 and height 2 with a cone 1 high on top
    V, F = sw.lathe([(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 3.0)], n=64)
    vol = _closed_and_outward(V, F)
    assert vol == pytest.approx(math.pi * 2.0 + math.pi / 3.0, rel=0.01)
    assert np.asarray(V)[:, 2].min() == pytest.approx(0.0) and np.asarray(V)[:, 2].max() == pytest.approx(3.0)
    # an open-topped profile (a ring, not reaching the axis) is closed too
    V, F = sw.lathe([(0.8, 0.0), (1.0, 0.0), (1.0, 1.0), (0.8, 1.0)], n=48)
    assert _closed_and_outward(V, F) == pytest.approx(math.pi * (1.0 - 0.64), rel=0.01)


def test_register_puts_pieces_in_the_library(monkeypatch):
    for name in ("CATEGORIES", "DESIGNS", "BY_KEY", "BUILDERS", "ROUND", "OUTLINES", "DOORLIKE", "COLOUR_WORDS"):
        old = getattr(ds, name)
        monkeypatch.setattr(ds, name, type(old)(old) if not isinstance(old, tuple) else old)
    monkeypatch.setattr(dc, "ON_RIDGE", set(dc.ON_RIDGE))
    gate = ds.Design("zz_gate", "Zz kind", "Test gate", "wall", "A test",
                     (ds.Param("width", "Width", 2.0, 1.0, 3.0), ds.Param("height", "Height", 2.0, 1.0, 3.0),
                      ds.Param("depth", "Push in", 0.3, 0.1, 0.5)))
    post = ds.Design("zz_post", "Zz kind", "Test post", "ground", "A test", (ds.Param("height", "Height", 1, 1, 2),))
    ring = lambda w, h: np.array([[-w / 2, 0.0], [w / 2, 0.0], [0.0, h]])  # noqa: E731
    sw.register((gate, post), {"zz_post": lambda m, v: None}, round_=("zz_gate",), outlines={"zz_gate": ring},
                doorlike=("zz_gate",), on_ridge=("zz_post",), words={(1, 2, 3): "test paint"})
    assert ds.DESIGNS[-2:] == (gate, post) and ds.design("zz_post") is post
    assert ds.CATEGORIES[-1] == "Zz kind" and ds.CATEGORIES.count("Zz kind") == 1  # a new kind, once
    assert "zz_post" in ds.BUILDERS and "zz_gate" in ds.ROUND and "zz_post" in dc.ON_RIDGE
    assert ds.opening_outline("zz_gate", 2.0, 3.0).tolist() == [[-1.0, 0.0], [1.0, 0.0], [0.0, 3.0]]
    assert ds.stands_on_floor(gate) and not ds.stands_on_floor(post)
    assert ds.COLOUR_WORDS[(1, 2, 3)] == "test paint"
    with pytest.raises(ValueError):
        sw.register((post,), {})  # a key may not come twice


def test_a_door_still_stands_on_the_floor_and_a_window_does_not():
    assert ds.stands_on_floor(ds.design("door_panel"))
    assert not ds.stands_on_floor(ds.design("window_casement"))


def test_every_sarawak_colour_has_a_word():
    for c in sw.COLOURS:
        assert ds.COLOUR_WORDS.get(c), c
