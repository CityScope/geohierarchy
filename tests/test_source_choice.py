"""Which level a column is resampled from: native, finer first, complete connection, least uncovered."""
import geopandas as gpd
from shapely.geometry import box

from geohierarchy import GeoHierarchy
from geohierarchy.source_choice import rank_sources

CRS = "EPSG:5070"


def grid(nx, ny, w, x0=0.0):
    return gpd.GeoDataFrame({"id": range(nx * ny)}, geometry=[box(x0 + i * w, j * w, x0 + (i + 1) * w, (j + 1) * w) for i in range(nx) for j in range(ny)], crs=CRS)


def hierarchy():
    h = GeoHierarchy(CRS)
    h.add_level("county", grid(2, 2, 10_000))
    h.add_level("district", grid(4, 4, 5_000))
    h.add_level("block", grid(8, 8, 2_500))
    h.add_level("section", grid(5, 5, 4_000))                    # crosses the district borders
    h.add_level("partial", grid(2, 4, 5_000))                    # covers half of the area
    return h


def put(h, column, natives):
    h.columns[column] = {"native_levels": set(natives), "levels": set(natives), "derived_levels": set()}


def test_rule_0_and_1_existing_or_native_column_is_kept():
    h = hierarchy()
    put(h, "pop", ["district", "county"])
    assert rank_sources(h, "pop", "district") == ["district"]
    assert rank_sources(h, "missing", "district") == []


def test_rule_2_finer_sources_come_before_coarser_ones():
    h = hierarchy()
    put(h, "pop", ["county", "block"])
    assert rank_sources(h, "pop", "district") == ["block", "county"]


def test_rule_3_complete_connection_before_incomplete():
    h = hierarchy()
    put(h, "pop", ["block", "section"])
    got = rank_sources(h, "pop", "county")                       # both finer: the nested block level is complete, the crossing section level is not
    assert got[0] == "block"


def test_rule_4_least_uncovered_decides_between_equal_sources():
    h = hierarchy()
    put(h, "pop", ["partial", "district"])
    assert rank_sources(h, "pop", "county")[0] == "district"
    assert h.sources_for("pop", "county") == rank_sources(h, "pop", "county")
