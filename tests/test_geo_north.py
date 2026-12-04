"""A design placed by latitude / longitude can be turned on the map (Location.north)."""
import numpy as np
import pytest

pytest.importorskip("pyproj")

from postterra_sketchmapper.geo import GeoFrame, Location, norm_north, turn_xy, unturn_xy  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402


def test_a_turn_is_kept_only_when_there_is_one_so_old_projects_still_load():
    plain = Location(lat=1.55, lon=110.34, elevation=8.0)
    assert "north" not in plain.to_dict()
    turned = Location(lat=1.55, lon=110.34, elevation=8.0, north=32.5)
    assert turned.to_dict()["north"] == 32.5
    assert Location.from_dict(turned.to_dict()) == turned
    assert Location.from_dict({"lat": 1.55, "lon": 110.34, "elevation": 8.0}) == plain
    assert "turned 32.5°" in turned.describe() and "turned" not in plain.describe()


def test_turns_wrap_to_a_half_circle_either_way():
    assert norm_north(0) == 0 and norm_north(180) == 180 and norm_north(181) == -179
    assert norm_north(-190) == 170 and norm_north(720 + 45) == 45


def test_turning_and_turning_back_gives_the_same_point():
    x, y = np.array([3.0, -7.0, 120.0]), np.array([4.0, 11.0, -60.0])
    for north in (0, 30, -75, 180):
        e, n = turn_xy(x, y, north)
        bx, by = unturn_xy(e, n, north)
        assert bx == pytest.approx(x) and by == pytest.approx(y)
    e, n = turn_xy(0.0, 100.0, 90)  # +Y turned a quarter clockwise points east
    assert e == pytest.approx(100) and n == pytest.approx(0, abs=1e-9)


def test_the_map_exports_see_the_drawing_turned():
    straight = GeoFrame(Location(lat=51.5, lon=-0.1, elevation=12.0))
    turned = GeoFrame(Location(lat=51.5, lon=-0.1, elevation=12.0, north=30.0))
    assert turned.north_azimuth((0, 0)) == pytest.approx(30.0, abs=0.01)
    assert turned.north_azimuth((250, -80)) == pytest.approx(30.0, abs=0.05)
    assert turned.lonlat([[0, 0, 0]])[0] == pytest.approx(straight.lonlat([[0, 0, 0]])[0])  # the origin stays put
    a, b = straight.projected([[0, 0, 0], [0, 100, 0]]), turned.projected([[0, 0, 0], [0, 100, 0]])
    assert np.linalg.norm(b[1] - b[0]) == pytest.approx(np.linalg.norm(a[1] - a[0]), rel=1e-3)  # same size
    da, db = a[1] - a[0], b[1] - b[0]  # on the UTM grid +Y is now 30° further clockwise
    turn = np.degrees(np.arctan2(db[0], db[1]) - np.arctan2(da[0], da[1]))
    assert turn == pytest.approx(30.0, abs=0.01)


def test_a_coordinate_system_is_never_turned():
    frame = GeoFrame(Location(epsg=32633, north=45.0), offset=(500000.0, 5000000.0, 0.0))
    assert frame.projected([[10, 20, 0]])[0][:2] == pytest.approx([500010.0, 5000020.0])


def test_the_project_keeps_the_turn():
    prj = Project()
    prj.new_scene()
    loc = prj.set_location(lat=1.5583, lon=110.3441, elevation=5.0, north=-200)
    assert loc.north == pytest.approx(160.0)
    assert prj.geo_frame().north_azimuth((0, 0)) == pytest.approx(160.0, abs=0.05)
