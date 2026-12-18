"""Adding vector, raster, H3 and line data; the real-file pipeline."""
from pathlib import Path

import numpy as np
import geopandas as gpd
import pytest
from affine import Affine
from shapely.geometry import box, Point, LineString
from geohierarchy.core import GeoHierarchy
from geohierarchy.aggregation import (
    Sum,
    Mean,
    Max,
)
from geohierarchy.utils import h3_cells

TEST_FILES = Path(__file__).parent / "test_files"



# ============================================================
# VECTOR (NON-LAYER) INGESTION
# ============================================================


def test_from_vector_upscale_sum(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    points = gpd.GeoDataFrame(
        {
            "population": [100, 100, 100, 100],
            "geometry": [
                Point(0.1, 0.1),
                Point(0.1, 0.6),
                Point(0.6, 0.1),
                Point(0.6, 0.6),
            ],
        },
        crs="EPSG:4326",
    )

    gh.add_vector_data(points, level="city", columns="population", agg=Sum())
    gh.propagate()

    assert gh.levels["city"]["population"].to_list() == [200, 200]


def test_from_vector_downscale_broadcast(region_gdf, city_gdf):
    """Injecting a coarser dataset than the target level should downscale."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    coarse = gpd.GeoDataFrame(
        {"rate": [42.0], "geometry": [box(-1, -1, 2, 2)]},
        crs="EPSG:4326",
    )

    gh.add_vector_data(coarse, level="city", columns="rate", agg=Mean(), upscale=False)

    assert "rate" in gh.levels["city"].columns


# ============================================================
# RASTER (NON-LAYER) INGESTION
# ============================================================


def test_from_raster_mean(region_gdf, raster_path):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")

    gh.add_raster_data(raster=raster_path, column="temp", level="region", agg=Mean())
    gh.propagate()

    assert gh.levels["region"]["temp"][0] == pytest.approx(5.0)


def test_from_raster_array_input(city_gdf):
    gh = GeoHierarchy()
    gh.add_level("city", city_gdf, id_col="city_id")

    data = np.ones((10, 10), dtype=np.float32)
    transform = Affine.translation(1, 2) * Affine.scale(0.1, -0.1)

    gh.add_raster_data(
        raster=data,
        column="temp",
        level="city",
        agg=Mean(),
        transform=transform,
        crs=4326,
    )
    gh.propagate()

    assert "temp" in gh.levels["city"].columns


def test_from_raster_requires_transform_and_crs():
    gh = GeoHierarchy()
    with pytest.raises(ValueError):
        gh.add_raster_data(
            raster=np.ones((2, 2), dtype=np.float32),
            column="temp",
            level="whatever",
            agg=Mean(),
        )


# ============================================================
# H3 AND LINESTRING AS CORE LAYERS, SYNTHETIC RASTER INJECTION
# ============================================================


def test_h3_cells_helper_covers_geometry():
    region = gpd.GeoDataFrame(
        {"id": ["R"], "geometry": [box(0, 0, 1, 1)]}, crs="EPSG:4326"
    )

    cells = h3_cells(region, resolution=6)

    assert "h3" in cells.columns
    assert len(cells) > 0
    assert cells.crs.to_epsg() == 4326
    # every generated cell's centroid should fall within the covered box
    assert cells.geometry.centroid.within(region.geometry.iloc[0]).all()


def test_h3_level_as_core_layer():
    """H3 cells vectorized with h3_cells() work as an ordinary polygon level."""
    region = gpd.GeoDataFrame(
        {"id": ["R"], "geometry": [box(0, 0, 1, 1)]}, crs="EPSG:4326"
    )
    h3_gdf = h3_cells(region, resolution=6)
    h3_gdf["demand"] = 1

    gh = GeoHierarchy()
    gh.add_level("region", region, id_col="id")
    gh.add_level("h3", h3_gdf, id_col="h3", agg=Sum(), parent="region")

    # every cell's centroid is inside the region, so the sum must be exact.
    assert gh.levels["region"]["demand"][0] == len(h3_gdf)


def test_linestring_level_downscale_from_polygon_parent():
    """A LineString level (e.g. streets) can sit as a child of a polygon level.

    ``city``'s native ``population_total`` should split across the street
    segments beneath it, length-weighted, with the total preserved.
    """
    city = gpd.GeoDataFrame(
        {
            "city_id": ["A", "B"],
            "population_total": [100.0, 50.0],
            "geometry": [box(0, 0, 0.5, 1), box(0.5, 0, 1, 1)],
        },
        crs="EPSG:4326",
    )
    streets = gpd.GeoDataFrame(
        {
            "street_id": ["s1", "s2", "s3"],
            "geometry": [
                LineString([(0.1, 0.1), (0.1, 0.9)]),  # in city A
                LineString([(0.3, 0.1), (0.3, 0.9)]),  # in city A, same length as s1
                LineString([(0.7, 0.1), (0.7, 0.9)]),  # in city B
            ],
        },
        crs="EPSG:4326",
    )

    gh = GeoHierarchy()
    gh.add_level("city", city, id_col="city_id", agg=Sum(geoweighted=True))
    gh.add_level("streets", streets, id_col="street_id", parent="city")

    vals = dict(
        zip(
            gh.levels["streets"]["street_id"].to_list(),
            gh.levels["streets"]["population_total"].to_list(),
        )
    )
    assert vals["s1"] == pytest.approx(50.0)
    assert vals["s2"] == pytest.approx(50.0)
    assert vals["s3"] == pytest.approx(50.0)
    assert sum(vals.values()) == pytest.approx(150.0)


def test_synthetic_raster_gradient_injection():
    """A non-uniform synthetic raster injects plausible (bounded) values."""
    region = gpd.GeoDataFrame(
        {"id": ["R"], "geometry": [box(0, 0, 1, 1)]}, crs="EPSG:4326"
    )

    size = 20
    gradient = np.linspace(0.0, 10.0, size, dtype=np.float32)
    data = np.tile(gradient, (size, 1))  # increases west -> east
    transform = Affine.translation(0, 1) * Affine.scale(1 / size, -1 / size)

    gh = GeoHierarchy()
    gh.add_level("region", region, id_col="id")
    gh.add_raster_data(
        raster=data,
        column="value",
        level="region",
        agg=Mean(),
        transform=transform,
        crs=4326,
    )

    mean_val = gh.levels["region"]["value"][0]
    assert 0.0 <= mean_val <= 10.0
    assert mean_val == pytest.approx(gradient.mean(), abs=0.5)


# ============================================================
# FULL PIPELINE (REAL-FILE INTEGRATION TEST)
# ============================================================


@pytest.mark.skipif(
    not (TEST_FILES / "county.gpkg").exists(),
    reason="integration test fixture files are not present",
)
def test_real_pipeline():
    if not (TEST_FILES / "block.gpkg").is_file():
        pytest.skip("the real test files (tests/test_files) are not in the repository")
    county = gpd.read_file(TEST_FILES / "county.gpkg")
    tract = gpd.read_file(TEST_FILES / "tract.gpkg")
    blockgroup = (
        gpd.read_file(TEST_FILES / "blockgroup.gpkg")
        if (TEST_FILES / "blockgroup.gpkg").exists()
        else None
    )
    block = (
        gpd.read_file(TEST_FILES / "block.gpkg")
        if (TEST_FILES / "block.gpkg").exists()
        else None
    )
    if (TEST_FILES / "accessibility_streets.gpkg").exists():
        streets = gpd.read_file(TEST_FILES / "accessibility_streets.gpkg")
        buffer = 10
    else:
        streets = gpd.read_file(TEST_FILES / "accessibility_place.gpkg")
        buffer = 0

    gh = GeoHierarchy()
    gh.add_level("county", county[["population_total", "geometry"]], agg=Sum())
    gh.add_level(
        "tract", tract[["vehicles_total", "geometry"]], agg=Sum(), parent="county"
    )
    if blockgroup is not None:
        gh.add_level(
            "blockgroup",
            blockgroup[["population_total", "geometry"]],
            agg=Sum(),
            parent="tract",
        )
    if block is not None:
        gh.add_level(
            "block",
            block[["population_total", "geometry"]],
            agg=Sum(),
            parent="blockgroup",
        )

    # The streets dataset itself has no population column to weight by, so
    # inject with a simple Max, then register a population-weighted Mean
    # for how this column should move between hierarchy levels afterward.
    gh.add_vector_data(
        streets[["accessibility", "geometry"]],
        level="block",
        agg=Max(),
        buffer=buffer,
        fill_null=None,
    )
    gh.set_aggregation(
        "accessibility", Mean(weight_column="population_total"), level="block"
    )
    gh.propagate()

    streets_min = streets["accessibility"].min()
    streets_max = streets["accessibility"].max()
    for df in gh.levels.values():
        if "accessibility" in df.columns:
            assert df["accessibility"].max() <= streets_max
            assert df["accessibility"].min() >= streets_min

    tract_pop = gh.levels["tract"]["population_total"].sum()
    county_pop = gh.levels["county"]["population_total"].sum()
    blockgroup_pop = gh.levels["blockgroup"]["population_total"].sum()
    assert (abs(tract_pop - county_pop) / (county_pop + 1e-9) < 0.01) or (
        abs(tract_pop - blockgroup_pop) / (blockgroup_pop + 1e-9) < 0.01
    )

    tract_veh = gh.levels["tract"]["vehicles_total"].sum()
    county_veh = gh.levels["county"]["vehicles_total"].sum()
    blockgroup_veh = gh.levels["blockgroup"]["vehicles_total"].sum()
    block_veh = gh.levels["block"]["vehicles_total"].sum()

    assert abs(tract_veh - county_veh) / (county_veh + 1e-9) < 0.01
    assert abs(tract_veh - blockgroup_veh) / (blockgroup_veh + 1e-9) < 0.01
    assert abs(tract_veh - block_veh) / (block_veh + 1e-9) < 0.01
