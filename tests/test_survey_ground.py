"""Survey Task 3: ground from points and from a height map (postterra_sketchmapper/survey/ground.py)."""
import time

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from postterra_sketchmapper.survey import ground
from postterra_sketchmapper.survey.ground import Dem


def _edges(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, n = np.unique(e, axis=0, return_counts=True)
    return u, n


def _areas(V, F):
    a, b, c = V[F[:, 0], :2], V[F[:, 1], :2], V[F[:, 2], :2]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


# ---------------------------------------------------------------------------------------------- points
def test_grid_of_points_gives_two_triangles_per_cell():
    n = 11
    gx, gy = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    xyz = np.column_stack([gx.ravel() + 500000.0, gy.ravel() + 4000000.0, np.sin(gx.ravel())])
    V, F = ground.ground_from_points(xyz)
    assert V.dtype == np.float64 and V.shape == (n * n, 3)
    assert len(F) == 2 * (n - 1) ** 2
    assert (_areas(V, F) > 0).all()  # all facing up


def test_max_edge_drops_a_bridge_across_a_gap():
    a = np.array([[x, y, 0.0] for x in range(4) for y in range(4)], float)
    b = a + [20.0, 0.0, 0.0]
    xyz = np.vstack([a, b])
    _, F_all = ground.ground_from_points(xyz)
    V, F = ground.ground_from_points(xyz, max_edge=2.0)
    assert len(F) == 2 * 2 * 9 and len(F_all) > len(F)
    left = V[F, 0] < 10
    assert (left.all(axis=1) | (~left).all(axis=1)).all()  # no triangle spans the gap


def test_five_thousand_points_fast():
    rng = np.random.default_rng(1)
    xyz = rng.uniform(0, 1000, (5000, 3))
    t = time.perf_counter()
    V, F = ground.ground_from_points(xyz, max_edge=100.0)
    assert time.perf_counter() - t < 2.0
    assert len(F) > 9000


# ---------------------------------------------------------------------------------------------- reading
def test_asc_with_no_data_reads_and_leaves_holes(tmp_path):
    p = tmp_path / "dem.asc"
    rows = [[1, 2, 3, 4], [5, -9999, 7, 8], [9, 10, 11, 12]]
    p.write_text("ncols 4\nnrows 3\nxllcorner 1000\nyllcorner 2000\ncellsize 2\nNODATA_value -9999\n"
                 + "\n".join(" ".join(str(v) for v in r) for r in rows) + "\n")
    (tmp_path / "dem.prj").write_text("EPSG:32649")
    assert ground.is_height_map(p)
    dem = ground.read_dem(p)
    assert dem.z.dtype == np.float32 and dem.z.shape == (3, 4)
    assert np.isnan(dem.z[1, 1]) and dem.z[0, 0] == 1 and dem.z[2, 3] == 12
    assert dem.transform == pytest.approx((1001.0, 2.0, 2005.0, -2.0))  # top-left cell centre, rows go south
    assert dem.epsg == 32649
    V, F = ground.dem_ground(dem, 1000, None)
    # the 4 cells touching the no-data cell are left out: 6 cells - 4 = 2 cells
    assert len(F) == 2 * 2
    assert np.isfinite(V).all()
    assert V[:, 2].max() == pytest.approx(12)


def test_asc_center_header(tmp_path):
    p = tmp_path / "c.asc"
    p.write_text("ncols 2\nnrows 2\nxllcenter 10\nyllcenter 20\ncellsize 1\n1 2\n3 4\n")
    dem = ground.read_dem(p)
    assert dem.transform == pytest.approx((10.0, 1.0, 21.0, -1.0))
    assert dem.epsg is None


def _float_geotiff(path, z, x=500000.0, y=4000000.0, pixel=2.0, nodata=None, epsg=32649):
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = (pixel, pixel, 0.0)
    ifd.tagtype[33550] = 12
    ifd[33922] = (0.0, 0.0, 0.0, x, y, 0.0)
    ifd.tagtype[33922] = 12
    ifd[34735] = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg)
    ifd.tagtype[34735] = 3
    if nodata is not None:
        ifd[42113] = str(nodata)
        ifd.tagtype[42113] = 2
    Image.fromarray(np.asarray(z, np.float32)).save(path, tiffinfo=ifd)
    return path


def test_float_geotiff_round_trips(tmp_path):
    z = np.arange(30, dtype=np.float32).reshape(5, 6) + 100
    z[2, 3] = -32768
    p = _float_geotiff(tmp_path / "h.tif", z, nodata=-32768)
    assert ground.is_height_map(p)
    dem = ground.read_dem(p)
    assert dem.z.shape == (5, 6) and dem.epsg == 32649
    assert np.isnan(dem.z[2, 3]) and dem.z[0, 0] == 100 and dem.z[4, 5] == 129
    assert dem.transform == pytest.approx((500001.0, 2.0, 3999999.0, -2.0))
    V, F = ground.dem_ground(dem, 10000, None)
    assert V[:, 0].min() == pytest.approx(500001.0) and V[:, 1].max() == pytest.approx(3999999.0)


def test_colour_photo_is_not_a_height_map(tmp_path):
    p = tmp_path / "photo.tif"
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(p)
    assert not ground.is_height_map(p)


# ---------------------------------------------------------------------------------------------- thinning
def test_flat_dem_thinned_has_no_holes():
    rows, cols = 300, 410  # not whole blocks
    dem = Dem(z=np.zeros((rows, cols), np.float32), transform=(0.0, 1.0, float(rows - 1), -1.0), epsg=None)
    V, F = ground.dem_ground(dem, 20000, (50.0, 50.0))
    assert len(F) <= 20000
    area = _areas(V, F)
    assert (area > 0).all()
    assert area.sum() == pytest.approx((rows - 1) * (cols - 1))
    edges, n = _edges(F)
    assert n.max() == 2  # no overlaps
    once = edges[n == 1]  # only the outer rim is open
    p, q = V[once[:, 0], :2], V[once[:, 1], :2]
    on_rim = lambda a: (np.isclose(a[:, 0], 0) | np.isclose(a[:, 0], cols - 1)
                        | np.isclose(a[:, 1], 0) | np.isclose(a[:, 1], rows - 1))
    same_side = (np.isclose(p[:, 0], q[:, 0]) | np.isclose(p[:, 1], q[:, 1]))
    assert (on_rim(p) & on_rim(q) & same_side).all()
    # finest near the centre, coarser far away
    near = np.hypot(V[:, 0] - 50, V[:, 1] - 50) < 30
    far = np.hypot(V[:, 0] - 380, V[:, 1] - 20) < 30
    assert near.sum() > far.sum()


def test_small_dem_within_budget_is_kept_whole():
    z = np.random.default_rng(0).uniform(0, 5, (20, 30)).astype(np.float32)
    dem = Dem(z=z, transform=(0.0, 1.0, 19.0, -1.0), epsg=None)
    V, F = ground.dem_ground(dem, 10_000, None)
    assert len(V) == 600 and len(F) == 2 * 19 * 29


def test_big_dem_within_budget_and_time():
    n = 4000
    x = np.linspace(0, 20, n, dtype=np.float32)
    z = (np.sin(x)[None, :] * np.cos(x)[:, None] * 10).astype(np.float32)
    dem = Dem(z=z, transform=(500000.0, 1.0, 4000000.0, -1.0), epsg=32649)
    budget = ground.budget_for_level("balanced")
    t = time.perf_counter()
    V, F = ground.dem_ground(dem, budget, (502000.0, 3998000.0))
    took = time.perf_counter() - t
    assert len(F) <= budget and len(F) > budget // 4
    assert took < 15.0, took


def test_budget_for_level():
    assert ground.budget_for_level("low") == 500_000
    assert ground.budget_for_level("balanced") == 1_000_000
    assert ground.budget_for_level("high") == 2_000_000
    assert ground.budget_for_level("auto") in (500_000, 1_000_000, 2_000_000)


# ---------------------------------------------------------------------------------------------- no-data is never bridged
def _covers_no_data(dem, V, F):
    """True when some triangle's footprint (in cells) holds a no-data node."""
    x0, dx, y0, dy = dem.transform
    c = np.rint((V[:, 0] - x0) / dx).astype(int)
    r = np.rint((V[:, 1] - y0) / dy).astype(int)
    nan = np.isnan(dem.z)
    P = np.zeros((nan.shape[0] + 1, nan.shape[1] + 1), int)
    P[1:, 1:] = nan.cumsum(0).cumsum(1)
    ra, rb = r[F].min(1), r[F].max(1) + 1
    ca, cb = c[F].min(1), c[F].max(1) + 1
    return bool(((P[rb, cb] - P[ra, cb] - P[rb, ca] + P[ra, ca]) > 0).any())


@pytest.mark.parametrize("budget", [5000, 100_000])
def test_no_data_square_is_not_covered(budget):
    n = 1025
    z = np.zeros((n, n), np.float32)
    z[900:960, 900:960] = np.nan
    dem = Dem(z=z, transform=(0.0, 1.0, float(n - 1), -1.0), epsg=None)
    V, F = ground.dem_ground(dem, budget, (0.0, float(n - 1)))  # centre at the top left
    assert len(F) <= budget
    assert not _covers_no_data(dem, V, F)
    assert _edges(F)[1].max() == 2
    if budget == 100_000:  # room to keep the blocks with no-data whole: only the cells touching it go (plus at
        # most a sliver where a seam to a coarser block meets the hole's edge)
        kept, whole = _areas(V, F).sum(), (n - 1) ** 2 - 61 ** 2
        assert whole - 64 <= kept <= whole + 1e-6


def test_no_data_column_next_to_a_stripe_is_not_bridged():
    n = 1025
    z = np.zeros((n, n), np.float32)
    z[:, 700:] = np.nan
    z[:, 701:705] = 5.0  # a thin strip of data beyond a no-data column
    dem = Dem(z=z, transform=(0.0, 1.0, float(n - 1), -1.0), epsg=None)
    for budget in (5000, 200_000):
        V, F = ground.dem_ground(dem, budget, (0.0, float(n - 1)))
        assert not _covers_no_data(dem, V, F)
        assert len(F) <= budget


def test_budget_is_a_hard_cap_even_at_the_centre():
    z = np.zeros((513, 513), np.float32)
    dem = Dem(z=z, transform=(0.0, 1.0, 512.0, -1.0), epsg=None)
    V, F = ground.dem_ground(dem, 3000, (256.0, 256.0))  # the centre touches 4 blocks of 8192 triangles each
    assert 0 < len(F) <= 3000


# ---------------------------------------------------------------------------------------------- more reading
def test_int16_geotiff_reads(tmp_path):
    z = (np.arange(20, dtype=np.uint16).reshape(4, 5) + 1000)
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = (1.0, 1.0, 0.0)
    ifd.tagtype[33550] = 12
    ifd[33922] = (0.0, 0.0, 0.0, 10.0, 20.0, 0.0)
    ifd.tagtype[33922] = 12
    p = tmp_path / "i16.tif"
    Image.fromarray(z).save(p, tiffinfo=ifd)
    assert ground.is_height_map(p)
    dem = ground.read_dem(p)
    assert dem.z.dtype == np.float32 and dem.z[3, 4] == 1019
    assert dem.transform == pytest.approx((10.5, 1.0, 19.5, -1.0))


def test_world_file_beside_wins_and_prj_gives_epsg(tmp_path):
    z = np.ones((4, 4), np.float32)
    p = _float_geotiff(tmp_path / "w.tif", z, epsg=32767)  # user-defined system in the keys
    (tmp_path / "w.tfw").write_text("3\n0\n0\n-3\n700001.5\n5000001.5\n")
    (tmp_path / "w.prj").write_text("EPSG:32650")
    dem = ground.read_dem(p)
    assert dem.transform == pytest.approx((700001.5, 3.0, 5000001.5, -3.0))
    assert dem.epsg == 32650


def test_turned_geotiff_is_refused(tmp_path):
    p = _float_geotiff(tmp_path / "t.tif", np.ones((3, 3), np.float32))
    (tmp_path / "t.tfw").write_text("1\n0.5\n0.5\n-1\n0\n0\n")
    with pytest.raises(ValueError):
        ground.read_dem(p)


def test_asc_first_row_nan_and_bad_header(tmp_path):
    p = tmp_path / "n.asc"
    p.write_text("ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nnan 2\n3 4\n")
    dem = ground.read_dem(p)
    assert np.isnan(dem.z[0, 0]) and dem.z[1, 1] == 4
    q = tmp_path / "bad.asc"
    q.write_text("ncols 2\nnrows 2\n1 2\n3 4\n")
    with pytest.raises(ValueError):
        ground.read_dem(q)


def test_budget_auto_follows_graphics(monkeypatch):
    from types import SimpleNamespace

    from postterra_sketchmapper.ui import graphics

    monkeypatch.setattr(graphics, "_current", SimpleNamespace(level="low"))
    assert ground.budget_for_level("auto") == 500_000
    monkeypatch.setattr(graphics, "_current", None)
    assert ground.budget_for_level("auto") == 1_000_000


def _no_data_inside(dem, V, F):
    """How many no-data nodes lie inside (or on) some triangle (exact point-in-triangle over nearby triangles)."""
    x0, dx, y0, dy = dem.transform
    r, c = np.nonzero(np.isnan(dem.z))
    P = np.column_stack([x0 + c * dx, y0 + r * dy])
    if not len(P) or not len(F):
        return 0
    A, B, C = V[F[:, 0], :2], V[F[:, 1], :2], V[F[:, 2], :2]
    lo, hi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C)
    near = ((lo[:, None, :] <= P.max(0)) & (hi[:, None, :] >= P.min(0))).all(-1).ravel()
    hits = 0
    for t in np.nonzero(near)[0]:
        inb = ((P >= lo[t] - 1e-9) & (P <= hi[t] + 1e-9)).all(1)
        if not inb.any():
            continue
        Q = P[inb]
        cross = lambda u, v: (v[0] - u[0]) * (Q[:, 1] - u[1]) - (v[1] - u[1]) * (Q[:, 0] - u[0])
        d1, d2, d3 = cross(A[t], B[t]), cross(B[t], C[t]), cross(C[t], A[t])
        hits += int(((d1 >= -1e-9) & (d2 >= -1e-9) & (d3 >= -1e-9)).sum())
    return hits


@pytest.mark.parametrize("budget", [2000, 3000, 5000, 8000, 12_000, 20_000, 50_000, 100_000])
@pytest.mark.parametrize("case", ["square", "column", "probe"])
def test_no_no_data_node_inside_any_triangle(case, budget):
    n = 513
    z = np.zeros((n, n), np.float32)
    if case == "square":
        z[300:360, 300:360] = np.nan
    elif case == "column":
        z[:, 350:] = np.nan
        z[:, 351:355] = 5.0
    else:  # the reviewer's probe: lone no-data points next to block seams
        z[139, 126] = np.nan
        z[200:203, 127] = np.nan
        z[63, 64:70] = np.nan
    dem = Dem(z=z, transform=(0.0, 1.0, float(n - 1), -1.0), epsg=None)
    for centre in [(0.0, float(n - 1)), (256.0, 256.0), (500.0, 10.0)]:
        V, F = ground.dem_ground(dem, budget, centre)
        assert len(F) <= budget
        assert _no_data_inside(dem, V, F) == 0
        assert not _covers_no_data(dem, V, F)
