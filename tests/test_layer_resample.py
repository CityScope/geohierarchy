"""Resampling between polygons, H3 cells and raster pixels without polygons."""
import geopandas as gpd
import h3
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from geohierarchy import connections as cn
from geohierarchy import layer_resample as lr

CRS = "EPSG:4326"


def squares():
    return cn.PolygonLayer(gpd.GeoDataFrame(geometry=[box(-3.1, 40.0, -3.0, 40.1), box(-3.0, 40.0, -2.9, 40.1)], crs=CRS))


def pixels():
    return cn.RasterLayer(from_origin(-3.1, 40.1, 0.01, 0.01), (10, 20), CRS)      # covers both squares


def test_split_keeps_each_total_and_weights_the_share():
    pix, sq = pixels(), squares()
    w = np.ones(200); w[:10] = 3.0                                                  # first row weighs three times
    out = lr.split([100.0, 50.0], sq, pix, w)
    at = lr.assign(pix, sq)
    assert out[at == 0].sum() == pytest.approx(100.0) and out[at == 1].sum() == pytest.approx(50.0)
    assert out[0] == pytest.approx(3 * out[20])


def test_aggregate_sum_and_weighted_mean_between_raster_and_h3():
    pix = pixels()
    cells = np.unique(np.array([int(h3.latlng_to_cell(40.05, -3.05 + 0.1 * i, 6), 16) for i in range(2)], np.uint64))
    coarse = cn.H3Layer(cells, 6)
    s = lr.aggregate(np.ones(200), pix, coarse, "sum")
    assert s.sum() <= 200 and s.sum() > 0
    m = lr.aggregate(np.full(200, 4.0), pix, coarse, "mean", weights=np.linspace(1, 2, 200))
    assert np.nanmax(m) == pytest.approx(4.0)


def test_assign_marks_units_outside_with_minus_one_and_lost_share():
    pix = pixels()
    one = cn.PolygonLayer(gpd.GeoDataFrame(geometry=[box(-3.1, 40.0, -3.0, 40.1), box(5, 5, 6, 6)], crs=CRS))
    at = lr.assign(pix, one)
    assert (at == 0).sum() == 100 and (at == 1).sum() == 0 and (at == -1).sum() == 100
    assert lr.lost([10.0, 30.0], one, pix) == pytest.approx(0.75)


def test_h3_to_h3_other_resolution_and_polygon_roundtrip():
    parent = h3.latlng_to_cell(40.0, -3.0, 7)
    kids = np.array([int(c, 16) for c in h3.cell_to_children(parent, 8)], np.uint64)
    fine, coarse = cn.H3Layer(kids, 8), cn.H3Layer(np.array([int(parent, 16)], np.uint64), 7)
    assert lr.aggregate(np.ones(len(kids)), fine, coarse)[0] == len(kids)
    assert lr.split([70.0], coarse, fine).sum() == pytest.approx(70.0)
