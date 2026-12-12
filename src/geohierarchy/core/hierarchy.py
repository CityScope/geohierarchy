"""``GeoHierarchy``: the graph of levels."""
from __future__ import annotations

from typing import Dict, Any, Set
import geopandas as gpd
import polars as pl
from pyproj import CRS
from ..aggregation import AggregationStrategy

from .columns import (
    _GeoHierarchyColumnsMixin,
)
from .data import (
    _GeoHierarchyDataMixin,
)
from .levels import (
    _GeoHierarchyLevelsMixin,
)
from .propagation import (
    _GeoHierarchyPropagationMixin,
)




# ================================================================
# CONSTANTS: NEVER PROPAGATE THESE
# ================================================================
NON_PROPAGATABLE_COLS: Set[str] = {
    "area",
    "length",
    "minx",
    "miny",
    "maxx",
    "maxy",
    "centroid_x",
    "centroid_y",
    "geometry_type",
    "geometry",
}


class GeoHierarchy(_GeoHierarchyLevelsMixin, _GeoHierarchyColumnsMixin, _GeoHierarchyPropagationMixin, _GeoHierarchyDataMixin):
    """A graph of spatial levels with controlled, direction-aware column propagation.

    A :class:`GeoHierarchy` holds a set of named "levels", each backed by a
    geometry (polygons, lines, points, H3 cells, ...) and a table of
    attribute columns. Levels are wired into a graph by passing ``parent``
    and/or ``child`` level names to :meth:`add_level`. The graph does not
    need to be a tree: a level can have several parents and several
    children (e.g. two levels can both be a parent of the same child, or
    one level can feed into two unrelated hierarchy branches).

    Every attribute column that should be shared across levels needs
    exactly one :class:`~geohierarchy.aggregation.AggregationStrategy`,
    registered with :meth:`set_aggregation` (or passed directly to
    :meth:`add_level`). :meth:`propagate` then walks the graph and fills
    in that column everywhere it is missing: values move from a level to
    its parents by aggregation ("upscaling") and from a level to its
    children by disaggregation ("downscaling"). A level's own native
    values -- whether provided at creation or injected later with
    :meth:`add_vector_data` / :meth:`add_raster_data` -- are never
    overwritten by propagated values.

    Example:
        >>> gh = GeoHierarchy()
        >>> gh.add_level("county", county_gdf, id_col="geoid", agg=Sum())
        >>> gh.add_level("tract", tract_gdf, id_col="geoid", agg=Sum(), parent="county")
        >>> gh.add_vector_data(streets_gdf, level="tract", agg=Mean())
        >>> gh.propagate()
        >>> gh["county"]  # GeoDataFrame with columns filled in at every level

    Attributes:
        crs: Common coordinate reference system all level geometries are
            reprojected to.
        levels: Mapping of level name to its Polars attribute table
            (geometry excluded).
        geometries: Mapping of level name to a GeoDataFrame with just the
            id column, geometry, and geoweighting column.
        id_cols: Mapping of level name to the name of its unique id column.
        geoweight_by: Mapping of level name to whether area or length is
            used to weight overlaps involving that level.
        parents: Mapping of level name to the set of its parent level
            names in the level graph.
        children: Mapping of level name to the set of its child level
            names in the level graph.
        columns: Mapping of column name to bookkeeping about which levels
            hold native values, which hold values derived through
            propagation, and which levels currently have the column at all.
        aggregations: Registry of aggregation strategies, keyed by
            ``"column"``, ``"level"``, and ``"column_level"``.
        non_propagable_cols: Column names (geometry-derived metadata, id
            columns, ...) that are always excluded from propagation and
            can never be re-enabled.
        excluded_columns: Column names that would otherwise be eligible
            for propagation but have been opted out with
            :meth:`exclude_column`. Unlike ``non_propagable_cols``, this
            is meant to be toggled at runtime with :meth:`exclude_column`
            / :meth:`include_column`.
    """

    # ================================================================
    # INIT
    # ================================================================

    def __init__(self, crs: Any = "EPSG:4326", capacity_split: bool = True) -> None:
        """Initialize an empty hierarchy.

        Args:
            crs: Coordinate reference system (anything accepted by
                :class:`pyproj.CRS`) that every level's geometry is
                reprojected to when added.
        """
        self.crs = CRS(crs)

        self.levels: Dict[str, pl.DataFrame] = {}
        self.geometries: Dict[str, gpd.GeoDataFrame] = {}
        self.id_cols: Dict[str, str] = {}
        self.capacity_split = capacity_split   # additive downscales share a parent by AREA covered, not by the cells present (see _capacity_share)
        self.geoweight_by: Dict[str, str] = {}

        self.parents: Dict[str, Set[str]] = {}
        self.children: Dict[str, Set[str]] = {}

        self.columns: Dict[str, Dict[str, Set[str]]] = {}

        self.aggregations: Dict[str, Dict[str, AggregationStrategy]] = {
            "column": {},
            "level": {},
            "column_level": {},
        }

        self._mapping_cache: Dict[str, pl.DataFrame] = {}

        self.non_propagable_cols: Set[str] = set(NON_PROPAGATABLE_COLS)
        self.excluded_columns: Set[str] = set()
