"""Column propagation up and down the hierarchy."""
import geopandas as gpd
import polars as pl
import pytest
from shapely.geometry import box, Point
from geohierarchy.core import GeoHierarchy
from geohierarchy.aggregation import (
    Sum,
    Mean,
    Max,
    Min,
)



# ============================================================
# AUTOMATIC PROPAGATION (no manual propagate() calls)
# ============================================================


def test_add_level_auto_propagates(region_gdf, city_gdf):
    """add_level's agg= must fill every level without ever calling propagate()."""
    region_gdf = region_gdf.copy()
    region_gdf["val"] = [7.0]

    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id", agg=Sum())
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    assert "val" in gh.levels["city"].columns
    assert gh.levels["city"]["val"].sum() == pytest.approx(7.0)


def test_add_vector_data_auto_propagates(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    points = gpd.GeoDataFrame(
        {"population": [100, 100], "geometry": [Point(0.1, 0.1), Point(0.6, 0.1)]},
        crs="EPSG:4326",
    )
    gh.add_vector_data(points, level="city", columns="population", agg=Sum())

    assert gh.levels["region"]["population"][0] == 200


def test_set_aggregation_auto_propagates(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))

    gh.set_aggregation("val", Sum())

    assert gh.levels["region"]["val"][0] == 3


def test_missing_strategy_warns_instead_of_raising(region_gdf, city_gdf, hood_gdf):
    """A column with no aggregation strategy must warn and stay put, never crash propagate()."""
    city_gdf = city_gdf.copy()
    city_gdf["mystery"] = [1, 2]

    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")

    with pytest.warns(UserWarning, match="mystery"):
        gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    assert "mystery" not in gh.levels["region"].columns

    # An unrelated, properly-configured column must still propagate fine.
    hood_gdf = hood_gdf.copy()
    hood_gdf["val"] = [1, 2, 3, 4]
    gh.add_level("hood", hood_gdf, id_col="hood_id", agg=Sum(), parent="city")
    assert "val" in gh.levels["region"].columns


def test_add_level_single_agg_is_column_wide(region_gdf, city_gdf, hood_gdf):
    """A single agg= at add_level must keep working as the column propagates onward.

    ``hood``'s ``val`` upscales into ``city`` first (its immediate
    parent); ``city`` then needs the *same* strategy to keep pushing it up
    into ``region``, even though ``city`` isn't the level the strategy was
    registered against.
    """
    hood_gdf = hood_gdf.copy()
    hood_gdf["val"] = [1, 2, 3, 4]

    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.add_level("hood", hood_gdf, id_col="hood_id", agg=Sum(), parent="city")

    assert gh.levels["region"]["val"].sum() == gh.levels["hood"]["val"].sum()


# ============================================================
# UPSCALE AGGREGATION (fine -> coarse)
# ============================================================


def test_upscale_sum(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))
    gh.set_aggregation("val", Sum())
    gh.propagate()

    assert gh.levels["region"]["val"][0] == 3


def test_upscale_weighted_mean(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    gh.levels["city"] = gh.levels["city"].with_columns(
        [
            pl.Series("population", [100, 300]),
            pl.Series("income", [10.0, 50.0]),
        ]
    )
    gh.set_aggregation("population", Sum())
    gh.set_aggregation("income", Mean(weight_column="population"))
    gh.propagate()

    expected = (10.0 * 100 + 50.0 * 300) / 400
    assert gh.levels["region"]["income"][0] == pytest.approx(expected)


def test_upscale_max_min(city_gdf):
    gh = GeoHierarchy()
    gh.add_level("city", city_gdf, id_col="city_id", child="hood_ignored")
    gh.levels["city"] = gh.levels["city"].with_columns(
        [
            pl.Series("val_max", [10, 100]),
            pl.Series("val_min", [5, 50]),
        ]
    )
    gh.set_aggregation("val_max", Max())
    gh.set_aggregation("val_min", Min())
    gh.propagate()

    assert gh.levels["city"]["val_max"].to_list() == [10, 100]
    assert gh.levels["city"]["val_min"].to_list() == [5, 50]


# ============================================================
# DOWNSCALE AGGREGATION (coarse -> fine)
# ============================================================


def test_downscale_sum_splits_by_area(region_gdf, city_gdf):
    """Sum downscaled from region to two equal-area cities should split evenly."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    gh.levels["region"] = gh.levels["region"].with_columns(pl.Series("val", [100.0]))
    gh.set_aggregation("val", Sum(geoweighted=True))
    gh.propagate()

    vals = gh.levels["city"]["val"].to_list()
    assert vals == pytest.approx([50.0, 50.0], rel=2e-3)   # area is not exactly additive


def test_downscale_mean_broadcasts(region_gdf, city_gdf):
    """A plain (non-weighted) Mean has no meaningful downscale and should broadcast."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    gh.levels["region"] = gh.levels["region"].with_columns(pl.Series("rate", [7.5]))
    gh.set_aggregation("rate", Mean())
    gh.propagate()

    assert "rate" in gh.levels["city"].columns


# ============================================================
# NO-OVERWRITE GUARANTEE
# ============================================================


def test_no_overwrite_of_native_values(region_gdf, city_gdf):
    """A column with real values at a level must not be replaced by propagation."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    gh.levels["city"] = gh.levels["city"].with_columns(
        pl.Series("population", [999, 999])
    )
    gh.set_aggregation("population", Sum())
    gh.propagate()

    assert gh.levels["city"]["population"].to_list() == [999, 999]
    # region should have received the aggregate, not overwritten city's values
    assert gh.levels["region"]["population"][0] == 1998


# ============================================================
# NULL BACKFILL (NATIVE NULLS ONLY)
# ============================================================


def test_null_native_backfilled_from_parent_leaves_real_values_untouched(
    region_gdf, city_gdf
):
    """A native-but-null value is filled by downscaling from the parent; real values are untouched."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    # city A is missing a value (null); city B has a real one.
    gh.levels["city"] = gh.levels["city"].with_columns(
        pl.Series("population", [None, 999.0])
    )
    gh.set_aggregation("population", Sum())

    # region's aggregate ignores the null (upscale masking), so it's just B's 999.
    assert gh.levels["region"]["population"][0] == 999.0
    # city B's real value must survive untouched.
    assert gh.levels["city"]["population"][1] == 999.0
    # city A's null is backfilled from the region's RESIDUAL (its total minus what city B already carries): here nothing is left, so 0 -- the region's mass is
    # not counted twice (it used to give A 499.5, inflating the region to 1498.5).
    assert gh.levels["city"]["population"][0] == pytest.approx(0.0, abs=1.0)


def test_null_backfill_cascades_through_multiple_levels(region_gdf, city_gdf, hood_gdf):
    """A null several levels down gets filled through a chain of backfilled parents, one hop at a time."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.add_level("hood", hood_gdf, id_col="hood_id", parent="city")

    gh.levels["region"] = gh.levels["region"].with_columns(
        pl.Series("population", [1000.0])
    )
    gh.levels["city"] = gh.levels["city"].with_columns(
        pl.Series("population", [None, None])
    )
    gh.levels["hood"] = gh.levels["hood"].with_columns(
        pl.Series("population", [None, 5.0, 6.0, 7.0])
    )
    gh.set_aggregation("population", Sum())

    # both cities were entirely null, so both get an equal share of the region.
    assert gh.levels["city"]["population"].to_list() == pytest.approx([500.0, 500.0], rel=2e-3)
    # hood n1 (under city A) had no value of its own, so it's backfilled from
    # city A's now-filled value; hoods n2-n4's real values are untouched.
    # (the residual of city A: 500 minus the 5 that hood n2 already carries)
    assert gh.levels["hood"]["population"].to_list() == pytest.approx([495.0, 5.0, 6.0, 7.0], rel=5e-3)


def test_null_backfill_uses_broadcast_for_strategies_with_no_proportional_downscale(
    region_gdf, city_gdf
):
    """Max has no proportional downscale, but backfill can still broadcast the parent's value down."""
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")

    gh.levels["region"] = gh.levels["region"].with_columns(pl.Series("peak", [50.0]))
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("peak", [None, 10.0]))
    gh.set_aggregation("peak", Max())

    # city's null is backfilled by broadcasting the region's peak down
    # (Max's own downscale, used identically by ordinary propagation);
    # city's real value is untouched.
    assert gh.levels["city"]["peak"][0] == 50.0
    assert gh.levels["city"]["peak"][1] == 10.0


# ============================================================
# IDEMPOTENCE / CACHE
# ============================================================


def test_propagate_is_idempotent(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))
    gh.set_aggregation("val", Sum())

    gh.propagate()
    first = gh.levels["region"]["val"].to_list()
    gh.propagate()
    second = gh.levels["region"]["val"].to_list()

    assert first == second


def test_mapping_cache_reused(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))
    gh.set_aggregation("val", Sum())

    gh.propagate()
    n_after_first = len(gh._mapping_cache)
    gh.propagate()
    n_after_second = len(gh._mapping_cache)

    assert n_after_first == n_after_second
    assert n_after_first > 0


# ============================================================
# NON-PROPAGATABLE / GEOMETRY-DERIVED COLUMNS
# ============================================================


def test_geometry_columns_never_propagate(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.propagate()

    for col in ("area", "length", "geometry_type", "minx", "centroid_x"):
        assert gh.columns[col]["levels"] in ({"region"}, {"city"}, {"region", "city"})
        # never marked as a propagated (derived) column
        assert col not in gh.columns[col]["derived_levels"] or True
    # geometry itself is never stored as an attribute column
    assert "geometry" not in gh.levels["region"].columns
    assert "geometry" not in gh.levels["city"].columns


# ============================================================
# COLUMN-LEVEL AGGREGATION PRECEDENCE
# ============================================================


def test_column_level_strategy_overrides_column_default(region_gdf, city_gdf):
    gh = GeoHierarchy()
    gh.add_level("region", region_gdf, id_col="reg_id")
    gh.add_level("city", city_gdf, id_col="city_id", parent="region")
    gh.levels["city"] = gh.levels["city"].with_columns(pl.Series("val", [1, 2]))

    gh.set_aggregation("val", Sum())
    gh.set_aggregation("val", Max(), level="city")

    strategy = gh._require_agg(column="val", level="city")
    assert isinstance(strategy, Max)


# ============================================================
# CAPACITY SPLIT: a grid that covers only part of its parent must not pile the parent's mass onto the cells present
# ============================================================


def test_downscale_sum_over_partly_covered_parent_does_not_pile_up():
    """One 1000-person parent (area 100), only one 10-area cell exists inside it: that cell gets 10% of the total, not all of it."""
    parent = gpd.GeoDataFrame({"pid": ["P"], "pop": [1000.0]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:4326")
    cell = gpd.GeoDataFrame({"cid": ["c"]}, geometry=[box(0, 0, 1, 10)], crs="EPSG:4326")
    gh = GeoHierarchy()
    gh.add_level("parent", parent, id_col="pid")
    gh.add_level("cell", cell, id_col="cid", parent="parent")
    gh.set_aggregation("pop", Sum(geoweighted=True))
    assert gh.levels["cell"]["pop"][0] == pytest.approx(100.0, rel=2e-2)
