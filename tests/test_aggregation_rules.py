"""Aggregation strategies, exclusions and total preservation."""
import geopandas as gpd
import polars as pl
import pytest
from shapely.geometry import box
from geohierarchy.core import GeoHierarchy
from geohierarchy.aggregation import (
    Sum,
    Mean,
    Max,
    Min,
    SmoothMean,
    aggregation_strategy,
)



def test_set_aggregation_requires_column_or_level():
    gh = GeoHierarchy()
    with pytest.raises(Exception):
        gh.set_aggregation(None, Sum())


def test_set_aggregation_with_separate_upscale_and_downscale(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [10.0, 40.0]))

    gh.set_aggregation("val", upscale=Max(), downscale=Sum())
    gh.propagate()

    # upscale used Max: region gets the max of city's values.
    assert gh.levels["region"]["val"][0] == 40.0


# ============================================================
# PROPAGATION COLUMN LIST (exclude/include)
# ============================================================


def test_exclude_column_drops_derived_values_and_stops_propagation(
    region_gdf, city_gdf
):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))
    gh.set_aggregation("val", Sum())
    gh.propagate()

    assert "val" in gh.levels["region"].columns

    gh.exclude_column("val")

    assert "val" not in gh.levels["region"].columns
    assert "val" in gh.levels["city"].columns  # native value untouched
    assert "val" not in gh.propagation_columns

    # propagate() must not try (and fail) to re-derive an excluded column.
    gh.propagate()
    assert "val" not in gh.levels["region"].columns


def test_include_column_resumes_propagation(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))
    gh.set_aggregation("val", Sum())
    gh.propagate()

    gh.exclude_column("val")
    gh.include_column("val")
    gh.propagate()

    assert gh.levels["region"]["val"][0] == 3


def test_exclude_unknown_column_raises():
    gh = GeoHierarchy()
    with pytest.raises(KeyError):
        gh.exclude_column("nope")


# ============================================================
# PRESERVE_TOTAL (RESAMPLING TOTALS VS. RELATIVE COLUMNS)
# ============================================================


def test_sum_marks_preserve_total_true():
    assert Sum().preserve_total is True


def test_mean_max_min_default_preserve_total_false():
    assert Mean().preserve_total is False
    assert Max().preserve_total is False
    assert Min().preserve_total is False


def test_aggregation_strategy_carries_preserve_total_from_downscale():
    combined = aggregation_strategy(upscale=Mean(), downscale=SmoothMean(density=True))
    assert combined.preserve_total is True

    combined2 = aggregation_strategy(upscale=Sum(), downscale=SmoothMean(density=False))
    assert combined2.preserve_total is False


def test_relative_column_total_is_not_forced_to_match(two_source_gdf, between_fine_gdf):
    """A relative/intensive column (SmoothMean with density=False) is left un-rescaled."""
    gh = GeoHierarchy()
    gh.add_level(
        "coarse", two_source_gdf, id_col="id", agg=SmoothMean(k=2, density=False)
    )
    gh.add_level("fine", between_fine_gdf, id_col="fid", parent="coarse")

    values = gh.levels["fine"]["value"].to_list()
    coarse_total = two_source_gdf["value"].sum()  # 100.0
    # An income-like column has no meaningful "total" to preserve -- summing
    # ten blended medians must NOT be forced to equal the two sources' sum.
    assert sum(values) != pytest.approx(coarse_total, rel=0.05)


def test_count_column_total_is_forced_to_match_even_when_blend_alone_would_drift():
    """An absolute count column (SmoothMean with density=True) always matches its source total."""
    coarse = gpd.GeoDataFrame(
        {"id": ["L", "R"], "workplaces": [300.0, 150.0]},
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)],
        crs="EPSG:4326",
    )
    fine = gpd.GeoDataFrame(
        {"fid": [f"f{i:02d}" for i in range(20)]},
        geometry=[box(i, 0, i + 1, 10) for i in range(20)],
        crs="EPSG:4326",
    )

    gh = GeoHierarchy()
    gh.add_level("coarse", coarse, id_col="id", agg=SmoothMean(k=2, density=True))
    gh.add_level("fine", fine, id_col="fid", parent="coarse")

    assert gh.levels["fine"]["workplaces"].sum() == pytest.approx(450.0, rel=0.01)


def test_backfill_gives_nulls_only_the_residual_over_the_uncovered_area():
    """Parent total 1000, one cell already carries 600; a null cell covering a tenth of the parent gets a tenth of the residual 400 (not of 1000)."""
    parent = gpd.GeoDataFrame({"pid": ["P"], "pop": [1000.0]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:4326")
    cells = gpd.GeoDataFrame({"cid": ["a", "b"], "pop": [600.0, None]}, geometry=[box(0, 0, 5, 10), box(5, 0, 6, 10)], crs="EPSG:4326")
    gh = GeoHierarchy()
    gh.add_level("parent", parent, id_col="pid")
    gh.add_level("cell", cells, id_col="cid", parent="parent")
    gh.set_aggregation("pop", Sum(geoweighted=True))
    got = gh.levels["cell"].sort("cid")["pop"].to_list()
    assert got[0] == 600.0
    assert got[1] == pytest.approx(400.0 * 10 / 50, rel=3e-2)   # residual 400 over the 50 area still uncovered; the null cell is 10 of it
