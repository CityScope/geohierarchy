import numpy as np
import pytest

from geohierarchy.sphere import sphere_xyz


@pytest.mark.parametrize("lat", [0.0, 28.0, 40.0, 60.0, 69.0, -36.8])
def test_distance_east_and_north(lat):
    geod = pytest.importorskip("pyproj").Geod(ellps="WGS84")
    for dlat, dlon in ((0.0, 0.01), (0.01, 0.0), (0.007, -0.01)):
        p = sphere_xyz([lat, lat + dlat], [10.0, 10.0 + dlon])
        true = geod.inv(10.0, lat, 10.0 + dlon, lat + dlat)[2]
        assert np.linalg.norm(p[0] - p[1]) == pytest.approx(true, rel=0.007)   # sphere against ellipsoid


def test_across_the_date_line():
    p = sphere_xyz([-17.0, -17.0], [179.999, -179.999])
    assert np.linalg.norm(p[0] - p[1]) < 250
