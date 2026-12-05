"""A design placed by latitude / longitude can be turned: its +Y need not point north."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.geo import GeoFrame, Location
from postterra_sketchmapper.project import Project


def test_a_turned_location_turns_the_north_arrow():
    assert GeoFrame(Location(lat=3.1, lon=101.7, north=30)).north_azimuth((0, 0)) == pytest.approx(30, abs=0.01)


def test_turned_90_degrees_the_design_y_points_east():
    plain = GeoFrame(Location(lat=3.1, lon=101.7))
    turned = GeoFrame(Location(lat=3.1, lon=101.7, north=90))
    assert np.allclose(turned.lonlat([[0, 10, 0]]), plain.lonlat([[10, 0, 0]]), atol=1e-9)
    assert np.allclose(turned.lonlat([[10, 0, 0]]), plain.lonlat([[0, -10, 0]]), atol=1e-9)
    assert np.allclose(turned.lonlat([[0, 0, 0]]), plain.lonlat([[0, 0, 0]]), atol=1e-12)  # turned about the origin
    assert np.allclose(turned.projected([[0, 10, 0]]), plain.projected([[10, 0, 0]]), atol=1e-6)


def test_north_is_saved_only_when_set_and_old_files_still_load():
    assert "north" not in Location(lat=1, lon=2).to_dict()
    assert Location(lat=1, lon=2, north=5).to_dict()["north"] == 5
    assert Location.from_dict({"lat": 1, "lon": 2}).north == 0.0
    assert Location.from_dict({"lat": 1, "lon": 2, "north": 12.5}).north == 12.5
    assert "turned 12.5°" in Location(lat=1, lon=2, north=12.5).describe()


def test_an_epsg_location_ignores_north():
    a = GeoFrame(Location(epsg=32647), offset=(500000.0, 300000.0, 0.0))
    b = GeoFrame(Location(epsg=32647, north=30), offset=(500000.0, 300000.0, 0.0))
    assert np.allclose(a.lonlat([[10, 20, 0]]), b.lonlat([[10, 20, 0]]))
    assert "north" not in Location(epsg=32647, north=30).to_dict()


def test_a_turned_location_survives_save_and_open(tmp_path):
    from postterra_sketchmapper.project import PROJECT_EXT

    prj = Project()
    prj.add_building(box(0, 0, 10, 10), height=5.0)
    prj.set_location(lat=3.1, lon=101.7, north=-15.0)
    path = tmp_path / ("turned" + PROJECT_EXT)
    prj.save(path)
    assert Project.open(path).location.north == pytest.approx(-15.0)


def test_undo_never_moves_the_design_on_the_map():
    """As the Location window and the imports work: the place (and the offset) is not part of undo."""
    prj = Project()
    prj.set_location(lat=3.1, lon=101.7, north=10)
    prj.add_building(box(0, 0, 10, 10), height=5.0)
    prj.offset = np.array([5.0, 6.0, 0.0])
    assert prj.undo() is not False and not prj.buildings
    assert (prj.location.lat, prj.location.north) == (3.1, 10) and np.allclose(prj.offset, [5, 6, 0])


@pytest.mark.parametrize("loc", [Location(epsg=32649), Location(lat=3.1, lon=101.7, elevation=25.0, north=20)])
def test_to_local_undoes_projected_and_lonlat(loc):
    frame = GeoFrame(loc, offset=(450000.0, 170000.0, 10.0) if loc.epsg else (0.0, 0.0, 0.0), ground_z=2.0)
    pts = np.random.default_rng(7).uniform([-300, -300, -5], [300, 300, 60], (40, 3))
    assert np.allclose(frame.to_local(frame.lonlat(pts)), pts, atol=1e-3)
    assert np.allclose(frame.to_local(frame.projected(pts), crs=f"EPSG:{frame.epsg}"), pts, atol=1e-3)


def test_to_local_takes_another_coordinate_system():
    # a point given in UTM 49N lands where its own lat/lon says, in a design placed by lat/lon
    frame = GeoFrame(Location(lat=1.55, lon=110.35, north=-12.0))
    utm = GeoFrame(Location(epsg=32649)).projected  # identity: the design's metres are UTM metres
    real = utm([[450000.0, 171000.0, 30.0]])
    local = frame.to_local(real, crs="EPSG:32649")
    back = GeoFrame(Location(epsg=32649)).lonlat(real)
    assert np.allclose(frame.lonlat(local)[:, :2], back[:, :2], atol=1e-8)
