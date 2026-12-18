"""Connections between levels: polygons, H3 cells and raster pixels."""
import geopandas as gpd
import h3
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

from geohierarchy import connections as cn

CRS = "EPSG:5070"


def grid(x0, y0, nx, ny, w, h):
    return gpd.GeoDataFrame(geometry=[box(x0 + i * w, y0 + j * h, x0 + (i + 1) * w, y0 + (j + 1) * h) for i in range(nx) for j in range(ny)], crs=CRS)


def test_polygons_nested_tiling_is_complete():
    rep = cn.connection_report(cn.PolygonLayer(grid(0, 0, 8, 8, 2_500, 2_500)), cn.PolygonLayer(grid(0, 0, 2, 2, 10_000, 10_000)))
    assert rep == {"contained": pytest.approx(1.0), "crossing": 0.0, "ratio_min": pytest.approx(1.0), "ratio_max": pytest.approx(1.0)}
    assert cn.is_complete(rep)


def test_polygons_boundary_tolerance_and_crossing():
    coarse = cn.PolygonLayer(grid(0, 0, 2, 2, 10_000, 10_000))
    assert cn.is_complete(cn.connection_report(cn.PolygonLayer(grid(50, 0, 8, 8, 2_500, 2_500)), coarse))        # 50 m off
    assert not cn.is_complete(cn.connection_report(cn.PolygonLayer(grid(600, 0, 8, 8, 2_500, 2_500)), coarse))   # 600 m off: crosses


def test_polygons_gap_and_two_percent():
    coarse = cn.PolygonLayer(grid(0, 0, 2, 1, 10_000, 10_000))
    short = gpd.GeoDataFrame(geometry=[box(0, 0, 10_000, 9_850), box(10_000, 0, 20_000, 10_000)], crs=CRS)
    rep = cn.connection_report(cn.PolygonLayer(short), coarse)
    assert rep["ratio_min"] == pytest.approx(0.985) and cn.is_complete(rep) and not cn.is_complete(rep, max_diff=0.01)
    missing = grid(0, 0, 8, 4, 2_500, 2_500).iloc[1:]
    assert not cn.is_complete(cn.connection_report(cn.PolygonLayer(missing), coarse))


def test_h3_children_in_h3_parents():
    parent = h3.latlng_to_cell(40.0, -3.0, 7)
    kids = [int(c, 16) for c in h3.cell_to_children(parent, 8)]
    rep = cn.connection_report(cn.H3Layer(np.array(kids, np.uint64), 8), cn.H3Layer(np.array([int(parent, 16)], np.uint64), 7))
    assert rep["contained"] == 1.0 and rep["ratio_min"] == pytest.approx(1.0) and cn.is_complete(rep)
    rep = cn.connection_report(cn.H3Layer(np.array(kids[:5], np.uint64), 8), cn.H3Layer(np.array([int(parent, 16)], np.uint64), 7))
    assert rep["ratio_min"] == pytest.approx(5 / 7) and not cn.is_complete(rep)


def test_h3_cells_in_polygons_use_cell_centres():
    import pyproj
    cells = [int(c, 16) for c in h3.grid_disk(h3.latlng_to_cell(40.4, -3.7, 9), 20)]
    x, y = pyproj.Transformer.from_crs(4326, CRS, always_xy=True).transform(-3.7, 40.4)
    county = gpd.GeoDataFrame(geometry=[box(x - 1_500, y - 1_500, x + 1_500, y + 1_500)], crs=CRS)
    rep = cn.connection_report(cn.H3Layer(np.array(cells, np.uint64), 9), cn.PolygonLayer(county))
    assert 0 < rep["ratio_min"] <= 1.05 and rep["crossing"] == 0.0 and 0 < rep["contained"] < 1


def test_raster_pixels_in_polygons():
    t = Affine(100, 0, 0, 0, -100, 10_000)
    rep = cn.connection_report(cn.RasterLayer(t, (100, 100), CRS), cn.PolygonLayer(grid(0, 0, 2, 2, 5_000, 5_000)))
    assert rep["ratio_min"] == pytest.approx(1.0) and rep["ratio_max"] == pytest.approx(1.0) and cn.is_complete(rep)


def test_raster_in_raster_aligned_grids():
    fine = cn.RasterLayer(Affine(100, 0, 0, 0, -100, 10_000), (100, 100), CRS)
    coarse = cn.RasterLayer(Affine(1_000, 0, 0, 0, -1_000, 10_000), (10, 10), CRS)
    assert cn.is_complete(cn.connection_report(fine, coarse))


def test_uncovered_fraction_in_an_aoi():
    county = cn.PolygonLayer(grid(0, 0, 1, 1, 10_000, 10_000))
    place = cn.PolygonLayer(gpd.GeoDataFrame(geometry=[box(6_000, 0, 10_000, 10_000)], crs=CRS))
    assert cn.uncovered_fraction(county, place) == pytest.approx(0.6)
    assert cn.uncovered_fraction(county, place, gpd.GeoDataFrame(geometry=[box(6_000, 0, 10_000, 10_000)], crs=CRS)) == pytest.approx(0.0)


def test_hierarchy_detects_kinds_and_caches():
    import h3ronpy.vector as hv
    import numpy as np
    from rasterio.transform import from_origin
    from geohierarchy import GeoHierarchy
    from geohierarchy import connections as cn
    cells = np.asarray(hv.coordinates_to_cells(np.array([40.0, 40.01]), np.array([-3.0, -3.01]), 9), np.uint64)
    h = GeoHierarchy("EPSG:4326")
    h.add_level("cells", cells)
    assert isinstance(h.layer("cells"), cn.H3Layer)
    h.add_level("pix", cn.RasterLayer(from_origin(-3.1, 40.1, 0.01, 0.01), (20, 20), "EPSG:4326"))
    assert isinstance(h.layer("pix"), cn.RasterLayer)
    a = h.connection("cells", "pix")
    assert a is h.connection("cells", "pix")           # cached
    assert a["contained"] > 0.99


def test_polygon_free_pairs():
    import h3ronpy.vector as hv
    import numpy as np
    from rasterio.transform import from_origin
    from geohierarchy import connections as cn
    c = np.asarray(hv.coordinates_to_cells(np.array([40.0]), np.array([-3.0]), 7), np.uint64)
    assert cn.detect_layer(c).resolution == 7
    r = cn.RasterLayer(from_origin(-3.1, 40.1, 0.01, 0.01), (20, 20), "EPSG:4326")
    assert cn.uncovered_fraction(r, cn.H3Layer(c, 7)) > 0.9
    assert cn.uncovered_fraction(r, r) == 0.0
