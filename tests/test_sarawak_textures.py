"""Real textures for the Sarawak materials (design_materials.py): every Sarawak colour is a kind of surface with its
own detailed picture (weathered belian grain, rows of atap thatch, bamboo with node rings, granite speckle, glazed
tiles, gold leaf, red lacquer ...), so a placed piece looks like the real material, not a flat colour."""
import numpy as np
import pytest

from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import design_sarawak as sw
from postterra_sketchmapper.loaders import MeshPart

NEW = ("belian", "thatch", "bamboo", "gold", "copper", "lacquer", "glazed", "granite", "terracotta", "iron",
       "bark", "rattan")


def test_every_sarawak_colour_is_a_kind_of_surface():
    for c in sw.COLOURS:
        assert dm.ROLE.get(c), c
    assert dm.ROLE[sw.BELIAN] == "belian" and dm.ROLE[sw.ATAP] == "thatch" and dm.ROLE[sw.BAMBOO] == "bamboo"
    assert dm.ROLE[sw.GRANITE] == "granite" and dm.ROLE[sw.GOLD] == "gold" and dm.ROLE[sw.LACQUER_RED] == "lacquer"
    for c in (sw.MOTIF_BLACK, sw.MOTIF_WHITE, sw.MOTIF_YELLOW, sw.MOTIF_RED):
        assert dm.ROLE[c] == "paint"  # painted motifs stay crisp


@pytest.mark.parametrize("role", NEW)
def test_each_new_surface_is_a_detailed_picture_that_tiles(role):
    p = dm.pattern(role)
    assert p.ndim == 3 and p.shape[0] == p.shape[1] >= 512 and p.shape[2] in (1, 3)
    assert np.isfinite(p).all() and 0.75 < float(p.mean()) < 1.25
    assert float(p.std()) > 0.03, "flat: no detail"
    # it tiles: the jump across the seam is no bigger than the sharpest line inside the picture (tiles, rows of
    # thatch and woven strands have hard edges of their own)
    for axis in (0, 1):
        inside = np.abs(np.diff(p, axis=axis)).mean(axis=tuple(a for a in range(p.ndim) if a != axis))
        seam = np.abs(np.take(p, 0, axis=axis) - np.take(p, -1, axis=axis)).mean()
        assert seam <= 1.05 * inside.max() + 0.02, (role, axis)
    assert dm.pattern(role) is p  # made once
    assert role in dm.NAMES and role in dm.TILE


def test_patterns_are_the_same_every_run():
    a = dm.pattern("thatch").copy()
    dm._PATTERNS.pop("thatch")
    assert np.array_equal(dm.pattern("thatch"), a)


def test_the_thatch_lies_in_rows_and_bamboo_has_node_rings():
    t = dm.pattern("thatch")[..., :].mean(axis=2)
    rows = t.mean(axis=1)  # brightness down the picture: dark shadow lines where one row overlaps the next
    assert rows.max() - rows.min() > 0.15
    b = dm.pattern("bamboo").mean(axis=2)
    across = b.mean(axis=1)  # node rings run across the culm
    assert across.max() - across.min() > 0.1


def test_a_belian_part_gets_its_picture_in_its_own_colour():
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 2], [0, 0, 2.0]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    out = dm.textured([MeshPart(vertices=V, faces=F, color=sw.BELIAN, name="Post belian")])[0]
    assert out.image is not None and out.uv is not None
    mean = out.image.reshape(-1, out.image.shape[-1])[:, :3].mean(axis=0)
    assert np.abs(mean - np.asarray(sw.BELIAN)).max() < 25  # its own colour on average
