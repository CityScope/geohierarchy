"""Centroid or exact intersection when assigning fine units to coarse units."""
import geopandas as gpd
import numpy as np
from shapely.geometry import box

from geohierarchy.assignment import assign, centroid_error, choose_method


def grid(n, size, x0=0.0, y0=0.0):
    return gpd.GeoDataFrame(geometry=[box(x0 + i * size, y0 + j * size, x0 + (i + 1) * size, y0 + (j + 1) * size) for i in range(n) for j in range(n)], crs=32630)


def test_nested_levels_need_the_centroid():
    fine, coarse = grid(8, 100.0), grid(2, 400.0)                  # every coarse box holds whole fine boxes
    assert centroid_error(fine, coarse) < 1e-9
    r = choose_method(fine, coarse)
    assert r["method"] == "centroid" and r["error"] < 1e-9
    a = assign(fine, coarse)
    assert len(a) == 64 and (a["fraction"] == 1.0).all()


def test_coarse_boundaries_that_cut_the_fine_units_need_the_intersection():
    fine, coarse = grid(4, 100.0), grid(2, 150.0)                  # the 150 m coarse boxes cut the 100 m fine ones: 200 m fine units straddle the 150 m boundary
    r = choose_method(fine, coarse)
    assert r["method"] == "intersection" and r["error"] > 0.02
    a = assign(fine, coarse, method="intersection")
    assert np.allclose(a.groupby("fine")["fraction"].sum(), 1.0)  # a fine unit's fractions add up to 1: counts are split, none lost
    assert (a.groupby("fine").size() == 2).sum() > 0               # some fine units go to two coarse units


def test_small_fine_units_use_the_centroid_within_the_tolerance():
    fine, coarse = grid(60, 10.0), grid(2, 305.0)                  # 10 m units cut by 305 m coarse boundaries: few straddle, little weight misplaced
    r = choose_method(fine, coarse)
    assert r["method"] == "centroid" and "smallest coarse" in r["reason"]   # decided by the areas: the largest fine unit is 0.1 % of the smallest coarse one
    assert 0 < centroid_error(fine, coarse) <= 0.02                          # and the exact error agrees


def test_h3_cells_and_buildings_go_through_the_same_area_test():
    import h3

    tracts = grid(2, 1000.0)                                              # 1 km2 coarse units
    r10 = h3.average_hexagon_area(10, unit="m^2")                         # about 15,000 m2: 1.5 % of the smallest coarse unit
    assert choose_method(10, tracts)["method"] == "centroid"              # an H3 resolution, the areas decide
    assert choose_method(8, tracts)["method"] == "intersection"           # res 8 cells (0.7 km2) are about as large as the coarse units
    buildings = gpd.GeoDataFrame(geometry=[box(i * 20.0, j * 20.0, i * 20.0 + 12.0, j * 20.0 + 12.0) for i in range(40) for j in range(40)], crs=32630)   # 144 m2 footprints
    assert choose_method(buildings, tracts)["method"] == "centroid" and r10 > 0
    assert choose_method(nested=True, fine=buildings, coarse=tracts)["method"] == "centroid"


def test_h3_cell_ids_are_a_layer_too():
    import h3

    cells = list(h3.grid_disk(h3.latlng_to_cell(43.3, -1.98, 9), 4))
    stats = __import__("geohierarchy.assignment", fromlist=["area_stats"]).area_stats(cells)
    assert 0.9 * stats["max"] < stats["min"] <= stats["max"]              # hexagons of one resolution have almost the same area


def test_the_area_statistics_decide_the_clear_cases_without_the_exact_error():
    from geohierarchy.assignment import area_stats

    assert area_stats(grid(2, 100.0)) == {"median": 10000.0, "max": 10000.0, "min": 10000.0}
    small = choose_method(grid(40, 5.0), grid(2, 1000.0))              # 25 m2 units in 1 km2 units: 0.0025 % of the smallest coarse unit
    assert small["method"] == "centroid" and small["error"] is None and "smallest coarse" in small["reason"]
    large = choose_method(grid(4, 100.0), grid(2, 150.0))              # fine units 44 % of the coarse ones: in the gray zone, the exact error decides
    assert large["method"] == "intersection" and large["error"] is not None
    huge = choose_method(grid(2, 400.0), grid(2, 450.0))               # as large as the coarse units: intersection without computing the error
    assert huge["method"] == "intersection" and huge["error"] is None and "typical fine unit" in huge["reason"]


def test_centroid_assignment_of_many_cells_is_fast():
    import time

    import h3
    from shapely.geometry import box

    g = gpd.GeoDataFrame(geometry=[box(-3 + i * 0.01, 40 + j * 0.01, -3 + (i + 1) * 0.01, 40 + (j + 1) * 0.01) for i in range(60) for j in range(60)], crs=4326)
    ids = list(h3.geo_to_cells(box(-3, 40, -2.4, 40.6), 9))
    t = time.time()
    out = assign(ids, g, method="centroid")
    assert len(out) > 0.9 * len(ids) and time.time() - t < 5.0


def test_cell_resolution_takes_the_label_of_the_polygon():
    import h3
    from geohierarchy import resolution as rs
    from geohierarchy.cell_resample import cell_resolution
    from shapely.geometry import box

    polys = gpd.GeoDataFrame(geometry=[box(0, 0, 0.1, 0.1), box(0.1, 0, 0.2, 0.1)], crs=4326)
    cells = np.array([int(h3.latlng_to_cell(0.05, 0.05, 9), 16), int(h3.latlng_to_cell(0.05, 0.15, 9), 16), int(h3.latlng_to_cell(0.5, 0.5, 9), 16)], np.uint64)
    assert cell_resolution(polys, cells, [rs.HIGH, rs.LOW]).tolist() == [rs.HIGH, rs.LOW, -1]
