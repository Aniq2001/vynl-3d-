"""Longhouse pieces, part 8 (design_sw_long8.py): the Melanau pieces of the sago country round Mukah, Dalat and the
Oya river: a crisscross nibong floor, a sago-trunk plank wall, a floating sago log raft, a riverside sago mill
shed, a sago pearl roasting stove, a sago log rasping cradle, a sago trampling (menyak) platform, a tall braced
stilt frame, a whole Melanau tall house (rumah tinggi) and its tall two-rail entry ladder. Each is built as a
skilled modeller would: every post, beam, joist, rafter, plank, strip, thatch row and rattan lashing its own piece."""
import time

import numpy as np
import pytest

from postterra_sketchmapper import design_sw_long8 as l8
from postterra_sketchmapper import designs as ds

KEYS = ("melanau_nibong_lattice_floor", "melanau_sago_bark_wall", "melanau_sago_log_raft", "melanau_sago_mill_shed",
        "melanau_sago_pearl_stove", "melanau_sago_rasping_cradle", "melanau_sago_trampling_platform",
        "melanau_stilt_frame", "melanau_tall_house", "melanau_tall_ladder")


def _lo(key):
    return {p.key: p.lo for p in ds.design(key).params}


def _hi(key):
    return {p.key: p.hi for p in ds.design(key).params}


def _parts(key, vals=None):
    return ds.build(key, vals)


def _words(key, parts) -> set:
    return {ds.part_word(ds.design(key).name, p) for p in parts}


def _part(key, parts, word):
    found = [p for p in parts if ds.part_word(ds.design(key).name, p) == word]
    assert found, f"{key} has no {word!r} part: {sorted(_words(key, parts))}"
    return found[0]


def _tris(parts) -> int:
    return sum(len(p.faces) for p in parts)


def _box(parts):
    V = np.vstack([np.asarray(p.vertices) for p in parts])
    return V.min(axis=0), V.max(axis=0)


def _size(parts):
    lo, hi = _box(parts)
    return hi - lo


def _pieces(part) -> int:
    """How many separate closed pieces a part is made of (like test_design_church.py)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[0]


def _tri_extent(part, axis: int) -> float:
    """The longest any one triangle of a part reaches along *axis* (long triangles sort badly in the tile)."""
    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    T = V[F][:, :, axis]
    return float((T.max(axis=1) - T.min(axis=1)).max())


# ------------------------------------------------------------------ every piece
def test_the_pieces_are_in_the_longhouse_kind_in_order():
    assert tuple(d.key for d in l8.DESIGNS) == KEYS
    own = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        d = ds.design(key)
        assert key in own and d.category == "Longhouse" and key in ds.BUILDERS
        assert d.place in ("ground", "facade") and d.tip.endswith(".") and 2 <= len(d.params) <= 6
        for p in d.params:
            assert p.lo <= p.default <= p.hi, (key, p.key)
            if p.step == 1 and p.unit == "":
                assert p.decimals == 0 and float(p.default).is_integer()


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_builds_at_every_size_and_names_every_part(key):
    for vals in (None, _lo(key), _hi(key)):
        parts = _parts(key, vals)
        assert parts
        for p in parts:
            word = ds.part_word(ds.design(key).name, p)
            assert word and not word.startswith("part "), (key, p.name)
            assert np.isfinite(np.asarray(p.vertices)).all()
        lo, hi = _box(parts)
        if ds.design(key).place == "facade":
            assert hi[1] <= 1e-6
        else:
            assert lo[2] >= -0.06


@pytest.mark.parametrize("key", KEYS)
def test_each_piece_is_detailed_but_stays_in_the_drawing_budget(key):
    t0 = time.perf_counter()
    parts = _parts(key)
    took = time.perf_counter() - t0
    n = _tris(parts)
    assert took < 2.0, f"{key} took {took:.2f} s"
    assert 3000 <= n <= 150_000, (key, n)  # detailed, yet smooth to draw
    assert len(parts) >= 4, key  # separate parts by material and member
    assert _tris(_parts(key, _hi(key))) <= 400_000, key
    assert _tris(_parts(key, _lo(key))) <= 400_000, key


# ------------------------------------------------------------------ the crisscross nibong floor
def test_the_nibong_floor_covers_its_length_and_width_on_round_joists():
    key = "melanau_nibong_lattice_floor"
    for L, W in ((6.0, 4.0), (2.0, 1.5), (14.0, 9.0)):
        parts = _parts(key, {"length": L, "width": W})
        sx, sy, sz = _size(parts)
        assert sx == pytest.approx(L, rel=0.02) and sy == pytest.approx(W, rel=0.02)
        assert sz < 0.45  # a floor, not a box
    words = _words(key, _parts(key))
    assert {"strips", "joists", "bearers", "edge battens", "rattan lashing"} <= words


def _components(part) -> list:
    """The points of each separate closed piece of a part."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V, F = np.asarray(part.vertices), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    n = len(uniq)
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return [uniq[lab == k] for k in range(lab.max() + 1)]


def test_the_nibong_strips_cross_at_the_angle_with_gaps():
    key = "melanau_nibong_lattice_floor"

    def strips(**v):
        return _pieces(_part(key, _parts(key, v), "strips"))

    tight, open_ = strips(gap=0.0), strips(gap=0.04)
    assert tight > open_ * 1.4  # the strips follow their width and the gap between them
    p = 0.05 + 0.015
    E = 3.0 * np.sin(np.radians(45)) + 2.0 * np.cos(np.radians(45))  # half the floor across a layer's strips
    assert strips() == pytest.approx(2 * (2 * E / p), rel=0.12)  # two layers, a strip every width + gap
    straight = strips(angle=0)
    assert strips(angle=90) == straight and strips() > 1.3 * straight  # diagonal strips are many more, shorter
    # at angle 0 every strip runs along x or along y, its two layers one over the other
    pieces = _components(_part(key, _parts(key, {"angle": 0}), "strips"))
    ext = np.array([P.max(axis=0) - P.min(axis=0) for P in pieces])
    assert (np.minimum(ext[:, 0], ext[:, 1]) < 0.065).all()
    along_x = [P for P, e in zip(pieces, ext) if e[0] > e[1]]
    along_y = [P for P, e in zip(pieces, ext) if e[1] > e[0]]
    assert np.mean([P[:, 2].mean() for P in along_y]) > np.mean([P[:, 2].mean() for P in along_x])


def test_the_nibong_edge_lashings_go_round_the_joists_not_through_them():
    key = "melanau_nibong_lattice_floor"
    for L, W in ((6.0, 4.0), (3.0, 2.0)):
        parts = _parts(key, {"length": L, "width": W})
        joists = _components(_part(key, parts, "joists"))
        axes = [((P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 2].min() + P[:, 2].max()) / 2,
                 (P[:, 0].max() - P[:, 0].min()) / 2, P[:, 1].min(), P[:, 1].max()) for P in joists]
        batten = _part(key, parts, "edge battens")
        yb = np.abs(np.asarray(batten.vertices)[:, 1]).max() - 0.04  # about the long battens' middle line
        loops = [P for P in _components(_part(key, parts, "rattan lashing"))
                 if abs(abs(P[:, 1].mean()) - yb) < 0.03]
        assert len(loops) >= 2 * (len(joists) - 2)  # every inner joist bound at both edges
        for P in loops:
            for xa, za, r, y0, y1 in axes:
                inside = (np.hypot(P[:, 0] - xa, P[:, 2] - za) < r - 0.004) & (P[:, 1] > y0) & (P[:, 1] < y1)
                assert not inside.any(), "a lashing cuts through a joist"


# ------------------------------------------------------------------ the sago-trunk plank wall
def test_the_sago_plank_wall_hangs_on_the_wall_at_its_size():
    key = "melanau_sago_bark_wall"
    for W, H, d in ((4.0, 2.8, 0), (1.0, 1.5, 1), (12.0, 4.0, 0), (6.0, 3.0, 1)):
        parts = _parts(key, {"width": W, "height": H, "direction": d})
        lo, hi = _box(parts)
        assert hi[1] <= 1e-6 and lo[1] > -0.4  # in front of the wall, a wall's thickness at most
        assert hi[0] - lo[0] == pytest.approx(W, rel=0.02) and hi[2] == pytest.approx(H, rel=0.02)
        assert lo[2] >= -1e-6
    words = _words(key, _parts(key))
    assert {"planks", "battens", "posts", "rails", "plates", "pegs"} <= words


def test_the_sago_planks_are_every_one_different_and_battens_cover_their_joints():
    key = "melanau_sago_bark_wall"
    for W, H, pw, d in ((4.0, 2.8, 0.22, 0), (4.0, 2.8, 0.22, 1), (9.0, 3.5, 0.12, 0), (2.0, 1.5, 0.35, 1)):
        v = {"width": W, "height": H, "plank": pw, "direction": d}
        widths = l8.sago_planks(ds.design(key).values(v))
        span = H if d else W
        assert len(widths) == pytest.approx(span / pw, abs=max(2.0, 0.2 * span / pw))
        assert 0.6 * pw <= min(widths) and max(widths) <= 1.45 * pw
        assert len(set(np.round(widths, 4))) == len(widths)  # every board different
        planks = _part(key, _parts(key, v), "planks")
        battens = _part(key, _parts(key, v), "battens")
        assert _pieces(planks) == len(widths) and _pieces(battens) == len(widths) - 1
    # vertical boards stand up, horizontal ones lie along the wall
    V = np.asarray(_part(key, _parts(key, {"direction": 0}), "planks").vertices)
    assert np.ptp(V[:, 2]) > 2.5
    assert l8.sago_planks(ds.design(key).values()) == l8.sago_planks(ds.design(key).values())  # fixed seed


def test_the_sago_wall_rails_and_plates_are_in_short_lengths_for_the_tile():
    key = "melanau_sago_bark_wall"
    for d in (0, 1):
        parts = _parts(key, {"width": 12.0, "direction": d})
        for word in ("rails", "plates"):
            assert _tri_extent(_part(key, parts, word), 0) <= 1.05, (d, word)


# ------------------------------------------------------------------ the floating sago log raft
def test_the_raft_has_every_log_in_its_rows():
    key = "melanau_sago_log_raft"
    for n, rows in ((30, 5), (5, 1), (120, 12), (17, 4)):
        parts = _parts(key, {"logs": n, "rows": rows})
        assert _pieces(_part(key, parts, "logs")) == n
        assert _pieces(_part(key, parts, "pith")) == 2 * n  # both cut ends show the pith
    words = _words(key, _parts(key))
    assert {"logs", "pith", "rattan ties", "cross poles", "leaf scars"} <= words


def test_the_raft_grows_with_log_size_and_rows():
    key = "melanau_sago_log_raft"
    a = _size(_parts(key, {"logs": 30, "rows": 5, "length": 1.0, "diameter": 0.45}))
    b = _size(_parts(key, {"logs": 30, "rows": 5, "length": 1.5, "diameter": 0.45}))
    c = _size(_parts(key, {"logs": 30, "rows": 10, "length": 1.0, "diameter": 0.45}))
    assert b[0] > 1.35 * a[0] and c[1] > 1.6 * a[1]
    assert a[2] == pytest.approx(0.45 * 1.15, rel=0.2)  # one log thick, bigger logs a little higher
    lo, _ = _box(_parts(key))
    assert lo[2] >= -1e-6


# ------------------------------------------------------------------ the riverside sago mill shed
def test_the_mill_shed_follows_its_sizes():
    key = "melanau_sago_mill_shed"
    for L, W, F, R in ((10.0, 5.5, 1.5, 6.0), (5.0, 4.0, 0.5, 3.0), (16.0, 8.0, 3.0, 10.0)):
        parts = _parts(key, {"length": L, "width": W, "floor": F, "ramp": R})
        roof = _part(key, parts, "atap thatch")
        rs = _size([roof])
        assert rs[0] == pytest.approx(L, rel=0.02)
        floor = _part(key, parts, "floor planks")
        assert np.asarray(floor.vertices)[:, 2].max() == pytest.approx(F, abs=0.01)
        ramp = _size([_part(key, parts, "log ramp")])
        assert ramp[1] == pytest.approx(R, rel=0.05)
    words = _words(key, _parts(key))
    assert {"stilts", "bearers", "joists", "floor planks", "roof posts", "rafters", "purlins", "atap thatch",
            "ridge cap", "log ramp", "rasping bench", "rasp spikes", "trampling platform", "settling troughs",
            "motor rasper", "jetty", "rattan lashing"} <= words


def test_the_thatched_roofs_are_drawn_in_short_lengths_with_a_thick_eave():
    for key, vals in (("melanau_sago_mill_shed", {"length": 16.0}), ("melanau_tall_house", {"length": 80.0}),
                      ("melanau_tall_house", None)):
        parts = _parts(key, vals)
        for word in ("atap thatch", "purlins", "ridge cap", "ridge pole", "ridge beam"):
            assert _tri_extent(_part(key, parts, word), 0) <= l8.THATCH_PIECE + 0.05, (key, word)
        # the eave: two or three rows of thatch stacked 12-25 cm thick at the eave
        V = np.asarray(_part(key, parts, "atap thatch").vertices)
        edge = V[V[:, 1] > V[:, 1].max() - 0.06]
        assert 0.12 <= np.ptp(edge[:, 2]) <= 0.3, (key, np.ptp(edge[:, 2]))
    # the ragged eave keeps its fine steps however long the house is
    key = "melanau_tall_house"
    a = _tris([_part(key, _parts(key, {"length": 40.0}), "atap thatch")])
    b = _tris([_part(key, _parts(key, {"length": 80.0}), "atap thatch")])
    assert b > 1.7 * a


def test_the_mill_shed_stilts_follow_its_length():
    key = "melanau_sago_mill_shed"
    short = _pieces(_part(key, _parts(key, {"length": 5.0}), "stilts"))
    long_ = _pieces(_part(key, _parts(key, {"length": 16.0}), "stilts"))
    assert long_ > 2 * short - 2


# ------------------------------------------------------------------ the sago pearl roasting stove
def test_the_stove_has_its_woks_set_in_a_body_at_its_height():
    key = "melanau_sago_pearl_stove"
    for n in (1, 2, 3):
        for L, H in ((2.2, 0.8), (4.0, 1.0), (1.2, 0.6)):
            parts = _parts(key, {"woks": n, "length": L, "height": H})
            body = _size([_part(key, parts, "clay body")])
            assert body[0] == pytest.approx(L, rel=0.02)
            assert np.asarray(_part(key, parts, "clay body").vertices)[:, 2].max() == pytest.approx(H, abs=0.005)
            assert _pieces(_part(key, parts, "woks")) == n
            assert _pieces(_part(key, parts, "firing mouths")) == n
    words = _words(key, _parts(key))
    assert {"clay body", "woks", "wok handles", "firing mouths", "brick plinth", "chimney", "firewood",
            "sago pearls"} <= words
    for n in (1, 3):  # a heap of granules on the stirred bed in every wok
        assert _pieces(_part(key, _parts(key, {"woks": n}), "sago pearls")) >= 60 * n
    wok = _size([_part(key, _parts(key, {"woks": 1, "diameter": 1.0}), "woks")])
    assert wok[0] == pytest.approx(1.0, rel=0.03)  # the wok's rim is its diameter


# ------------------------------------------------------------------ the sago log rasping cradle
def test_the_rasping_cradle_holds_its_log_at_its_height():
    key = "melanau_sago_rasping_cradle"
    for Ln, D, H in ((1.0, 0.45, 0.6), (0.6, 0.3, 0.3), (1.5, 0.6, 1.0)):
        parts = _parts(key, {"length": Ln, "diameter": D, "height": H})
        log = np.asarray(_part(key, parts, "split log").vertices)
        assert log[:, 2].min() == pytest.approx(H, abs=0.06)
        assert np.ptp(log[:, 0]) == pytest.approx(Ln, rel=0.03)
    words = _words(key, _parts(key))
    assert {"split log", "pith", "stakes", "rasp board", "rasp spikes", "rattan lashing", "catch mat",
            "rasped pith"} <= words


def test_the_cradle_shows_the_white_pith_of_the_open_split_log():
    key = "melanau_sago_rasping_cradle"
    for Ln, D, H in ((1.0, 0.45, 0.6), (0.6, 0.3, 0.3), (1.5, 0.6, 1.0)):
        parts = _parts(key, {"length": Ln, "diameter": D, "height": H})
        log = np.asarray(_part(key, parts, "split log").vertices)
        pith = np.asarray(_part(key, parts, "pith").vertices)
        assert pith[:, 2].max() > log[:, 2].max() + 0.002  # the pith shows above the shell's rim
        # an open shell: seen from straight above the middle of the log you look onto the pith, not onto bark
        mid = log[(np.abs(log[:, 0]) < 0.1 * Ln) & (np.abs(log[:, 1]) < 0.3 * D)]
        assert len(mid) == 0 or mid[:, 2].max() < H + 0.25 * D
    parts = _parts(key)
    assert tuple(_part(key, parts, "split log").color) != (112, 92, 70)  # debarked, not bark
    assert _pieces(_part(key, parts, "rasped pith")) >= 80  # shreds of pith (pou), not a few lumps
    board = np.asarray(_part(key, parts, "rasp board").vertices)
    assert board[:, 2].min() < 0.05  # the marut lies on the mat, nails up, clear of the log


def test_the_rasp_board_has_its_rows_of_spikes():
    key = "melanau_sago_rasping_cradle"
    for rows in (4, 8, 16):
        spikes = _part(key, _parts(key, {"rows": rows}), "rasp spikes")
        assert _pieces(spikes) == rows * l8.SPIKES_PER_ROW


# ------------------------------------------------------------------ the sago trampling platform
def test_the_trampling_platform_stands_at_its_height_with_its_chute():
    key = "melanau_sago_trampling_platform"
    for L, W, H, C in ((3.0, 2.0, 1.8, 2.0), (2.0, 1.5, 1.0, 1.0), (5.0, 3.0, 3.0, 4.0), (3.0, 2.0, 3.0, 1.0)):
        parts = _parts(key, {"length": L, "width": W, "height": H, "chute": C})
        slats = np.asarray(_part(key, parts, "floor slats").vertices)
        assert slats[:, 2].max() == pytest.approx(H, abs=0.01)
        assert np.ptp(slats[:, 0]) == pytest.approx(L, rel=0.03) and np.ptp(slats[:, 1]) == pytest.approx(W, rel=0.03)
        nx = int(np.ceil(L / 1.5)) + 1
        assert _pieces(_part(key, parts, "stilts")) == 2 * nx
        # the built chute: its sloping length is the Chute slider, its low end over the trough and above its rim
        chute = np.asarray(_part(key, parts, "chute").vertices)
        trough = np.asarray(_part(key, parts, "settling trough").vertices)
        run, rise = np.ptp(chute[:, 0]), np.ptp(chute[:, 2])
        assert np.hypot(run, rise) == pytest.approx(C, abs=0.16), (C, run, rise)
        low = chute[chute[:, 0] > chute[:, 0].max() - 0.05]
        assert trough[:, 0].min() < low[:, 0].mean() < trough[:, 0].max()
        assert low[:, 2].min() > trough[:, 2].max()
        # it starts at the sieve mat's outlet, a notch in the mat rim
        spout = np.asarray(_part(key, parts, "mat spout").vertices)
        rim = np.asarray(_part(key, parts, "mat rim").vertices)
        assert spout[:, 0].min() < rim[:, 0].max() and spout[:, 0].max() >= chute[:, 0].min() - 0.01
        # every trestle's lashed cross bar is right under the chute
        v = ds.design(key).values({"length": L, "width": W, "height": H, "chute": C})
        top = chute[chute[:, 0] < chute[:, 0].min() + 0.05]
        p0 = top[np.argmin(top[:, 2])]  # the bamboos' undersides run straight from p0 to p1
        p1 = low[np.argmin(low[:, 2])]
        trestles = l8.chute_trestles(v)
        if H >= 1.8:
            assert len(trestles) == (1 if C <= 2.5 else 2)
        if trestles:
            bars = np.asarray(_part(key, parts, "chute trestle").vertices)
        for xt in trestles:
            z_under = np.interp(xt, [p0[0], p1[0]], [p0[2], p1[2]])
            bar = bars[(np.abs(bars[:, 0] - xt) < 0.06) & (np.abs(bars[:, 1]) < 0.12)]
            assert 0.0 <= z_under - bar[:, 2].max() < 0.015, (L, W, H, C, xt)
    words = _words(key, _parts(key))
    assert {"stilts", "floor slats", "sieve mat", "chute", "settling trough", "ladder", "hoist post", "bucket",
            "rattan lashing", "chute trestle", "mat spout"} <= words
    # two clear half-round split bamboos side by side
    assert _pieces(_part(key, _parts(key), "chute")) >= 2


# ------------------------------------------------------------------ the tall braced stilt frame
def test_the_stilt_frame_has_a_post_at_every_grid_point():
    key = "melanau_stilt_frame"
    for L, W, s in ((20.0, 10.0, 2.5), (4.0, 3.0, 1.5), (80.0, 16.0, 4.0), (12.0, 6.0, 3.0)):
        v = ds.design(key).values({"length": L, "width": W, "spacing": s})
        nx, ny = l8.post_grid(v)
        assert nx == max(2, round(L / s) + 1) and ny == max(2, round(W / s) + 1)
        parts = _parts(key, v)
        assert _pieces(_part(key, parts, "posts")) == nx * ny
        sx, sy, sz = _size(parts)
        assert sx == pytest.approx(L, rel=0.02) and sy == pytest.approx(W, rel=0.02)
        assert _box(parts)[1][2] == pytest.approx(v["height"], abs=0.01)  # the joists' tops at its height


def test_the_stilt_frame_braces_follow_the_tiers():
    key = "melanau_stilt_frame"
    counts = []
    for t in (0, 1, 2, 4):
        parts = _parts(key, {"tiers": t})
        words = _words(key, parts)
        if t == 0:
            assert "braces" not in words
            counts.append(0)
        else:
            counts.append(_pieces(_part(key, parts, "braces")))
    assert counts[1] > 0 and counts[2] == 2 * counts[1] and counts[3] == 4 * counts[1]
    words = _words(key, _parts(key))
    assert {"posts", "girts", "braces", "bearers", "joists", "sole pads", "rattan lashing", "pegs"} <= words


# ------------------------------------------------------------------ the Melanau tall house
def test_the_tall_house_stands_on_its_stilts_at_its_length():
    key = "melanau_tall_house"
    for L, D, S, F in ((40.0, 12.0, 8.0, 3), (15.0, 8.0, 4.0, 1), (80.0, 16.0, 12.0, 3)):
        parts = _parts(key, {"length": L, "depth": D, "stilts": S, "floors": F})
        sx = _size(parts)[0]
        assert sx == pytest.approx(L, rel=0.02)
        floor = np.asarray(_part(key, parts, "nibong floor").vertices)
        assert floor[:, 2].max() == pytest.approx(S, abs=0.05)  # the living floor on top of the stilts
    tall = [_box(_parts(key, {"floors": f}))[1][2] for f in (1, 2, 3)]
    assert tall[0] < tall[1] < tall[2]
    assert 15.0 <= tall[2] <= 22.0  # 15-20 m tall overall
    steep = _box(_parts(key, {"pitch": 55}))[1][2]
    assert steep > _box(_parts(key, {"pitch": 30}))[1][2] + 2.0
    words = _words(key, _parts(key))
    assert {"stilts", "braces", "girts", "nibong floor", "sago planks", "battens", "atap thatch", "ridge cap",
            "rafters", "gallery rail", "window shutters", "ladder rails", "ladder rungs", "rattan lashing",
            "hearth"} <= words


def test_the_tall_house_stands_on_its_grid_of_stilts_with_windows_on_every_floor():
    key = "melanau_tall_house"
    for L, D, F in ((40.0, 12.0, 3), (15.0, 8.0, 1), (80.0, 16.0, 2)):
        v = ds.design(key).values({"length": L, "depth": D, "floors": F})
        nx, ny = l8.tall_grid(v)
        parts = _parts(key, v)
        assert _pieces(_part(key, parts, "stilts")) == nx * ny
        front, back = l8.tall_windows(v)
        assert len(front) > len(back) > 0
        assert _pieces(_part(key, parts, "window shutters")) == 3 * (len(front) + len(back))
    counts = [sum(map(len, l8.tall_windows(ds.design(key).values({"floors": f})))) for f in (1, 2, 3)]
    assert counts[0] < counts[1] < counts[2]


def _wall_bits(key, vals=None):
    v = ds.design(key).values(vals)
    parts = _parts(key, v)
    planks = _components(_part(key, parts, "sago planks"))
    bl = v["length"] - 1.6
    yf = -v["depth"] / 2 + 2.6
    _, ze, _ = l8._tall_heights(v)
    across = [P for P in planks if np.ptp(P[:, 1]) < 0.1 < np.ptp(P[:, 0])]  # boards of the long walls
    front = [P for P in across if abs(P[:, 1].mean() - (yf - 0.03)) < 0.05]
    back = [P for P in across if abs(P[:, 1].mean() - (v["depth"] / 2 + 0.03)) < 0.05]
    ends = [P for P in planks if np.ptp(P[:, 0]) < 0.1 < np.ptp(P[:, 1]) and abs(P[:, 0].mean()) > bl / 2 - 0.1]
    return v, parts, front, back, ends, yf, ze


def test_the_tall_house_walls_close_at_the_corners_and_the_gable_sits_on_the_wall():
    key = "melanau_tall_house"
    for vals in (None, {"length": 15.0, "depth": 8.0, "floors": 1}):
        v, parts, front, back, ends, yf, ze = _wall_bits(key, vals)
        assert front and back and ends
        xo = max(np.abs(P[:, 0]).max() for P in ends)  # the end walls' outer face
        for wall in (front, back):
            assert min(P[:, 0].min() for P in wall) <= -xo + 0.01
            assert max(P[:, 0].max() for P in wall) >= xo - 0.01
        low = [P for P in ends if P[:, 2].max() < ze]
        gable = [P for P in ends if P[:, 2].max() > ze + 0.1]
        assert low and gable
        for sgn in (-1, 1):
            side = [P for P in low if np.sign(P[:, 0].mean()) == sgn]
            assert min(P[:, 1].min() for P in side) <= min(P[:, 1].min() for P in front) + 0.01
            assert max(P[:, 1].max() for P in side) >= max(P[:, 1].max() for P in back) - 0.01
        assert min(P[:, 2].min() for P in gable) >= ze - 0.025  # no overlap of the two plank layers
        assert {"corner posts", "wall plates"} <= _words(key, parts)


def test_the_tall_house_has_a_door_over_its_ladder():
    key = "melanau_tall_house"
    for vals in (None, {"length": 15.0, "floors": 1}, {"length": 18.0}):
        v, parts, front, back, ends, yf, ze = _wall_bits(key, vals)
        S = v["stilts"]
        assert {"door frame", "door", "threshold"} <= _words(key, parts)
        frame = np.asarray(_part(key, parts, "door frame").vertices)
        rails = np.asarray(_part(key, parts, "ladder rails").vertices)
        assert abs(frame[:, 0].mean() - rails[:, 0].mean()) < 0.1  # the doorway is over the ladder
        assert 0.85 <= np.ptp(frame[:, 0]) <= 1.3 and 1.9 <= np.ptp(frame[:, 2]) <= 2.4
        # the opening is clear of wall planks
        P = np.vstack(front)
        hole = (np.abs(P[:, 0]) < 0.4) & (P[:, 2] > S + 0.3) & (P[:, 2] < S + 1.8)
        assert not hole.any()
        # no window in the doorway
        front_w, _ = l8.tall_windows(v)
        assert all(w[1] < -0.6 or w[0] > 0.6 or w[2] > S + 2.2 for w in front_w)


def test_the_tall_house_ladder_has_odd_rungs_and_reaches_the_gallery():
    key = "melanau_tall_house"
    for S in (4.0, 8.0, 11.0, 12.0):
        n = _pieces(_part(key, _parts(key, {"stilts": S}), "ladder rungs"))
        assert n % 2 == 1, (S, n)
        rails = np.asarray(_part(key, _parts(key, {"stilts": S}), "ladder rails").vertices)
        assert rails[:, 2].max() == pytest.approx(S, abs=0.15)


# ------------------------------------------------------------------ the tall two-rail entry ladder
def test_the_tall_ladder_leans_to_its_height_with_an_odd_number_of_rungs():
    key = "melanau_tall_ladder"
    for H, A, W, s in ((8.0, 70, 0.6, 0.35), (3.0, 55, 0.4, 0.25), (12.0, 80, 0.9, 0.5), (5.3, 63, 0.5, 0.31)):
        parts = _parts(key, {"height": H, "angle": A, "width": W, "spacing": s})
        lo, hi = _box(parts)
        assert hi[2] == pytest.approx(H, abs=0.01)
        rails = np.asarray(_part(key, parts, "rails").vertices)
        reach = np.ptp(rails[:, 1])
        assert reach == pytest.approx(H / np.tan(np.radians(A)), abs=0.15)
        n = _pieces(_part(key, parts, "rungs"))
        assert n % 2 == 1
        length = H / np.sin(np.radians(A))
        assert abs(n - length / s) <= 2.5
        assert np.ptp(np.asarray(_part(key, parts, "rungs").vertices)[:, 0]) == pytest.approx(W, rel=0.15)
    words = _words(key, _parts(key))
    assert {"rails", "rungs", "rattan lashing", "handrail", "foot stones", "pull rope", "door sill"} <= words
    assert not {"landing", "landing joists"} & words  # no floating deck: the ladder leans on the user's house
    sill = np.asarray(_part(key, _parts(key), "door sill").vertices)
    assert sill[:, 2].max() == pytest.approx(8.0, abs=0.01)  # the ladder's top hooks over a short sill
    assert np.ptp(sill[:, 0]) <= 0.6 + 0.12
    # the whole ladder is as wide as its Width slider (plus its rails' and handrail's thickness)
    for W in (0.4, 0.6, 0.9):
        for rail in (0, 1):
            parts = _parts(key, {"width": W, "handrail": rail})
            sx = _size(parts)[0]
            assert W <= sx <= W + 0.35, (W, rail, sx)
            sill = np.asarray(_part(key, parts, "door sill").vertices)
            assert np.ptp(sill[:, 0]) <= W + 0.12
    assert "handrail" not in _words(key, _parts(key, {"handrail": 0}))


# ------------------------------------------------------------------ the panel
def test_the_designs_panel_shows_every_piece(qapp):
    from postterra_sketchmapper.ui.designs_panel import ICON, _draw_design, tile_text

    shown = [d.key for d in ds.in_category("Longhouse")]
    for key in KEYS:
        assert key in shown
        assert all(len(line) <= 16 for line in tile_text(ds.design(key).name).split("\n")), key
        t0 = time.perf_counter()
        img = _draw_design(key, ICON, 2.0)
        assert time.perf_counter() - t0 < 3.0, key
        alpha = np.array([img.pixelColor(x, y).alpha() for x in range(0, img.width(), 4)
                          for y in range(0, img.height(), 4)])
        assert (alpha > 0).mean() > 0.04, key  # something is drawn
