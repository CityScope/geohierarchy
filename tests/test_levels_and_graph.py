"""Levels, parent-child links and non-linear hierarchy graphs."""
import geopandas as gpd
import polars as pl
import pytest
from geohierarchy.core import GeoHierarchy
from geohierarchy.aggregation import (
    Sum,
)



# ============================================================
# LEVEL CREATION
# ============================================================


def test_add_level_auto_id(region_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf)
    gh.propagate()

    assert "region" in gh.levels
    assert "region" in gh.geometries
    assert gh.id_cols["region"] == "_region_id"


def test_add_level_custom_id(region_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.propagate()

    assert gh.id_cols["region"] == "_region_reg_id"


def test_get_level_returns_geodataframe(region_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.propagate()

    out = gh.get_level("region")
    assert isinstance(out, gpd.GeoDataFrame)
    assert "geometry" in out.columns
    assert gh["region"].equals(out)


# ============================================================
# GRAPH RELATIONS
# ============================================================


def test_parent_child_linking(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id", child="city")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.propagate()

    assert gh.children["region"] == {"city"}
    assert gh.parents["city"] == {"region"}


def test_multiple_children_share_a_parent(region_gdf, city_gdf):
    """Two levels declaring the same parent is a normal tree shape, not a conflict."""
    other_gdf = city_gdf.copy()
    other_gdf["city_id"] = ["C", "D"]

    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.add_level("city2", other_gdf, id_col="city_id", parent="region")

    assert gh.children["region"] == {"city", "city2"}
    assert gh.parents["city"] == {"region"}
    assert gh.parents["city2"] == {"region"}


def test_level_can_have_multiple_parents(region_gdf, city_gdf, hood_gdf):
    """A level may have more than one parent in a non-linear graph."""
    other_region = region_gdf.copy()
    other_region["reg_id"] = ["R2"]

    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("region2", other_region, id_col="reg_id")
    gh.add_level("hood", hood_gdf, id_col="hood_id", parent=["region", "region2"])

    assert gh.parents["hood"] == {"region", "region2"}
    assert "hood" in gh.children["region"]
    assert "hood" in gh.children["region2"]


def test_non_linear_graph_diamond(region_gdf, city_gdf, hood_gdf):
    """A column should propagate correctly through a non-linear (diamond) graph.

    region -> city -> hood, and hood also links back to region directly,
    forming multiple paths between the same two levels.
    """
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.add_level("hood", hood_gdf, id_col="hood_id", parent="city")

    gh.levels["hood"] = gh.levels["hood"].with_columns(pl.Series("val", [1, 2, 3, 4]))
    gh.set_aggregation("val", Sum())
    gh.propagate()

    assert gh.levels["city"]["val"].sum() == 10
    assert gh.levels["region"]["val"].sum() == 10


def test_child_wins_over_parent_on_conflict(region_gdf, city_gdf, hood_gdf):
    """If a level could get a column from either its child or its parent, the child wins.

    ``city`` sits between ``region`` (its parent, with a native value) and
    ``hood`` (its child, with native values). ``city`` itself is missing
    the column, so it could be filled either by downscaling from
    ``region`` or by upscaling from ``hood`` -- the upscale (child) pass
    always resolves first.
    """
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.add_level("hood", hood_gdf, id_col="hood_id", parent="city")

    gh.levels["region"] = gh.levels["region"].with_columns(pl.Series("val", [1000.0]))
    gh.levels["hood"] = gh.levels["hood"].with_columns(
        pl.Series("val", [10.0, 20.0, 30.0, 40.0])
    )
    gh.set_aggregation("val", Sum())
    gh.propagate()

    # city must equal the sum from its child (100), not a downscaled share of region's 1000.
    assert gh.levels["city"]["val"].sum() == pytest.approx(100.0)


def test_child_priority_holds_with_incremental_auto_propagation(
    region_gdf, city_gdf, hood_gdf
):
    """Adding a higher-priority child later must invalidate and replace a stale downscaled value.

    ``city`` first only has ``region`` as a neighbor, so it picks up a
    downscaled share of region's native value. Once ``hood`` is added
    underneath it with its own native value, city must switch to the
    upscaled (child) value instead of keeping the stale downscaled one.
    """
    region_gdf = region_gdf.copy()
    region_gdf["val"] = [1000.0]
    hood_gdf = hood_gdf.copy()
    hood_gdf["val"] = [10.0, 20.0, 30.0, 40.0]

    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id", agg=Sum())
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    assert gh.levels["city"]["val"].sum() == pytest.approx(1000.0)

    gh.add_level("hood", hood_gdf, id_col="hood_id", agg=Sum(), parent="city")

    assert gh.levels["city"]["val"].sum() == pytest.approx(100.0)
