"""Shared fixtures of the geohierarchy tests."""
from pathlib import Path
import numpy as np
import geopandas as gpd
import pytest
import rasterio
from affine import Affine
from shapely.geometry import box


TEST_FILES = Path(__file__).parent / "test_files"

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def region_gdf():
    return gpd.GeoDataFrame(
        {"reg_id": ["R1"], "geometry": [box(0, 0, 1, 1)]},
        crs="EPSG:4326",
    )


@pytest.fixture
def city_gdf():
    return gpd.GeoDataFrame(
        {
            "city_id": ["A", "B"],
            "geometry": [box(0, 0, 0.5, 1), box(0.5, 0, 1, 1)],
        },
        crs="EPSG:4326",
    )


@pytest.fixture
def hood_gdf():
    return gpd.GeoDataFrame(
        {
            "hood_id": ["n1", "n2", "n3", "n4"],
            "geometry": [
                box(0, 0, 0.5, 0.5),
                box(0, 0.5, 0.5, 1),
                box(0.5, 0, 1, 0.5),
                box(0.5, 0.5, 1, 1),
            ],
        },
        crs="EPSG:4326",
    )


@pytest.fixture
def raster_path(tmp_path):
    path = tmp_path / "test_raster.tif"
    data = np.ones((1, 10, 10), dtype=np.float32) * 5.0
    transform = Affine.translation(0, 1) * Affine.scale(0.1, -0.1)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)

    return str(path)


# ============================================================
# SMOOTHMEAN (KNN-BLENDED DOWNSCALE)
# ============================================================


@pytest.fixture
def two_source_gdf():
    """Two side-by-side coarse cells, centroids at x=5 and x=15."""
    return gpd.GeoDataFrame(
        {"id": ["L", "R"], "value": [100.0, 0.0]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)],
        crs="EPSG:4326",
    )


@pytest.fixture
def between_fine_gdf():
    """Ten fine cells strictly between the two coarse centroids (x in [5, 15))."""
    return gpd.GeoDataFrame(
        {"fid": [f"f{i:02d}" for i in range(10)]},
        geometry=[box(5 + i, 0, 6 + i, 10) for i in range(10)],
        crs="EPSG:4326",
    )
