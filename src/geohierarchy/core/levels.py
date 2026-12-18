"""Adding and reading levels."""
from __future__ import annotations

from typing import Dict, Optional, Union, Literal, Sequence
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import polars as pl
from ..utils import (
    pandas_to_polars,
    area,
    length,
)
from ..aggregation import AggregationStrategy

from .. import connections as _cn
from .base import (
    _LevelNames,
    _as_list,
)




def _aoi_key(aoi) -> Optional[str]:
    """Hashable key of an AOI (WKB of its union).

    Args:
        aoi: GeoDataFrame or None.

    Returns:
        Hex string or None.
    """
    return None if aoi is None else aoi.union_all().wkb_hex


def _layer_to_gdf(layer, original) -> gpd.GeoDataFrame:
    """Polygons for a level the hierarchy has to store (H3 cells and pixels become boxes or hexagons in one vectorised call).

    Args:
        layer: Detected layer.
        original: What the caller passed.

    Returns:
        A GeoDataFrame (the original when already polygons).
    """
    import shapely
    if isinstance(layer, _cn.PolygonLayer):
        return original
    if isinstance(layer, _cn.H3Layer):
        import h3ronpy.vector as hv
        geom = shapely.from_wkb(np.asarray(hv.cells_to_wkb_polygons(layer.cells).to_pylist() if hasattr(hv.cells_to_wkb_polygons(layer.cells), "to_pylist") else hv.cells_to_wkb_polygons(layer.cells)))
        return gpd.GeoDataFrame({"h3": layer.cells}, geometry=geom, crs=4326)
    t = layer.transform
    rows, cols = layer.shape
    x0, y0 = _cn._pixel_centres(layer)
    hw, hh = abs(t.a) / 2, abs(t.e) / 2
    return gpd.GeoDataFrame({"pixel": np.arange(rows * cols)}, geometry=shapely.box(x0 - hw, y0 - hh, x0 + hw, y0 + hh), crs=layer.crs)


class _GeoHierarchyLevelsMixin:
    """Adding and reading levels."""

    # ================================================================
    # INTERNAL HELPERS
    # ================================================================

    def _init_level(self, name: str) -> None:
        """Ensure a level has an entry in the level graph.

        Args:
            name: Level name to register if not already present.
        """
        self.parents.setdefault(name, set())
        self.children.setdefault(name, set())

    def _link(
        self,
        name: str,
        parent: Optional[_LevelNames] = None,
        child: Optional[_LevelNames] = None,
    ) -> None:
        """Wire a level to its parent(s) and/or child(ren) in the level graph.

        Links are always recorded on both endpoints, so a level's parents
        and children can be read from either side of the graph.

        Args:
            name: Level being linked.
            parent: Name or list of names of ``name``'s parent level(s).
            child: Name or list of names of ``name``'s child level(s).
        """
        for p in _as_list(parent):
            self._init_level(p)
            self.parents[name].add(p)
            self.children[p].add(name)

        for c in _as_list(child):
            self._init_level(c)
            self.children[name].add(c)
            self.parents[c].add(name)

    # ================================================================
    # LEVEL CREATION
    # ================================================================

    def add_level(
        self,
        name: str,
        gdf: gpd.GeoDataFrame,
        id_col: Optional[str] = None,
        agg: Optional[
            Union[AggregationStrategy, Dict[str, AggregationStrategy]]
        ] = None,
        parent: Optional[_LevelNames] = None,
        child: Optional[_LevelNames] = None,
        geoweight_by: Optional[Literal["area", "length"]] = None,
    ) -> None:
        """Add a spatial level (a hierarchy layer) built from a GeoDataFrame.

        The geometry is reprojected to the hierarchy's CRS, and derived
        geometry metadata (area, length, bounds, centroid, geometry type)
        is computed and stored as non-propagable columns. The remaining
        columns become candidate propagation columns and must each resolve
        to an aggregation strategy, either supplied here via ``agg`` or
        registered separately with :meth:`set_aggregation`.

        This triggers :meth:`propagate` itself, so there's no need to call
        it manually afterward. If ``parent``/``child`` connects this level
        to levels that already hold propagated (non-native) values, those
        values are dropped first and recomputed, since the new edge might
        now offer a higher-priority source (a child always outranks a
        parent -- see :meth:`propagate`).

        Args:
            name: Unique name for the level.
            gdf: Source geometries and attributes for the level.
            id_col: Name of an existing column in ``gdf`` to use as the
                unique id. If ``None``, a positional id is generated.
            agg: Aggregation strategy applied to every propagatable column
                in ``gdf`` if a single :class:`AggregationStrategy` is
                given, or a per-column mapping if a dict is given. Either
                way it's registered column-wide (via
                :meth:`set_aggregation`), so it keeps applying to that
                column at every level it later propagates from, not just
                this one. If ``None``, a strategy must already be
                registered for each column (a warning is emitted
                otherwise).
            parent: Name or list of names of this level's parent(s) in the
                level graph. A level may have any number of parents.
            child: Name or list of names of this level's child(ren) in the
                level graph. A level may have any number of children.
            geoweight_by: Whether to weight spatial overlaps by ``"area"``
                or ``"length"`` when this level acts as the source of a
                geoweighted aggregation. Defaults to ``"area"`` for
                polygonal geometries and ``"length"`` otherwise.
        """

        self._init_level(name)
        layer = _cn.detect_layer(gdf)
        gdf = _layer_to_gdf(layer, gdf)
        self.non_propagable_cols.update({"h3", "pixel"} & set(gdf.columns) if not isinstance(layer, _cn.PolygonLayer) else set())
        if not hasattr(self, "layers"):
            self.layers, self._connection_cache = {}, {}
        self.layers[name] = layer if not isinstance(layer, _cn.PolygonLayer) else None   # polygon layers are read from the stored geometry
        self._connection_cache = {k: v for k, v in self._connection_cache.items() if name not in k[:2]}

        # ---------------- ID ----------------
        if id_col is None:
            gdf[f"_{name}_id"] = np.arange(len(gdf))
            id_col = f"_{name}_id"
            self.non_propagable_cols.add(id_col)
        else:
            self.non_propagable_cols.add(id_col)
            gdf[f"_{name}_{id_col}"] = gdf[id_col]
            id_col = f"_{name}_{id_col}"
            self.non_propagable_cols.add(id_col)

        gdf = gdf.to_crs(self.crs)

        # ---------------- geometry features ----------------
        gdf["area"] = area(gdf)
        gdf["length"] = length(gdf)
        gdf[["minx", "miny", "maxx", "maxy"]] = gdf.geometry.bounds

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gdf["centroid_x"] = gdf.geometry.centroid.x
            gdf["centroid_y"] = gdf.geometry.centroid.y

        gdf["geometry_type"] = gdf.geometry.geom_type.str.replace(
            "^Multi", "", regex=True
        )

        # ---------------- geoweight ----------------
        if geoweight_by is None:
            geom_types = gdf["geometry_type"].drop_duplicates().to_list()
            geoweight_by = "area" if "Polygon" in geom_types else "length"

        self.geoweight_by[name] = geoweight_by

        # ---------------- store geometry ----------------
        self.id_cols[name] = id_col
        self.geometries[name] = gdf[[id_col, gdf.geometry.name, geoweight_by]]

        # ---------------- store attributes ----------------
        df = pandas_to_polars(pd.DataFrame(gdf.drop(columns=[gdf.geometry.name])))
        self.levels[name] = df

        # ---------------- column registry ----------------
        for col in df.columns:
            self._init_column(col)
            self.columns[col]["native_levels"].add(name)
            self.columns[col]["levels"].add(name)

            if col in self.non_propagable_cols:
                continue

            if agg is None:
                self._require_agg(column=col, level=name, _raise=False)
            elif isinstance(agg, dict):
                # Registered column-wide (not tied to this level as
                # source), so it keeps working as the column moves on to
                # further levels. Use set_aggregation(col, agg, level=...)
                # afterward for a level-specific override instead.
                self.set_aggregation(col, agg[col], _auto_propagate=False)
            else:
                self.set_aggregation(col, agg, _auto_propagate=False)

        # ---------------- graph ----------------
        had_links = bool(_as_list(parent)) or bool(_as_list(child))
        self._link(name, parent=parent, child=child)

        if had_links:
            # A new edge might offer a higher-priority (child) source for
            # a column some other level already derived from a parent.
            self._invalidate_derived()

        self.propagate()

    # ================================================================
    # CONNECTIONS
    # ================================================================

    def layer(self, name: str) -> "_cn.Layer":
        """Level as a measuring layer (polygons, H3 cells or raster grid).

        Args:
            name: Level name.

        Returns:
            The layer used by :mod:`geohierarchy.connections`.
        """
        kept = getattr(self, "layers", {}).get(name)
        return kept if kept is not None else _cn.PolygonLayer(self.geometries[name])

    def connection(self, fine: str, coarse: str, aoi: Optional[gpd.GeoDataFrame] = None, tol_m: float = 100.0) -> dict:
        """Measure how a level connects to a coarser one (cached per pair and AOI).

        Args:
            fine: Finer level name.
            coarse: Coarser level name.
            aoi: Area of interest; None uses the fine level's extent.
            tol_m: Boundary tolerance, metres.

        Returns:
            Report of :func:`geohierarchy.connections.connection_report` plus ``complete`` (bool).
        """
        key = (fine, coarse, _aoi_key(aoi), tol_m)
        if key not in self._connection_cache:
            rep = _cn.connection_report(self.layer(fine), self.layer(coarse), tol_m, aoi)
            self._connection_cache[key] = {**rep, "complete": _cn.is_complete(rep)}
        return self._connection_cache[key]

    def uncovered(self, target: str, source: str, aoi: Optional[gpd.GeoDataFrame] = None) -> float:
        """Share of the target's area (inside the AOI) the source level does not cover (cached).

        Args:
            target: Level to fill.
            source: Candidate source level.
            aoi: Area of interest; None uses the whole target.

        Returns:
            A number from 0 to 1.
        """
        key = (target, source, _aoi_key(aoi), "uncovered")
        if key not in self._connection_cache:
            self._connection_cache[key] = _cn.uncovered_fraction(self.layer(target), self.layer(source), aoi)
        return self._connection_cache[key]

    def sources_for(self, column: str, target: str, aoi: Optional[gpd.GeoDataFrame] = None) -> list:
        """Levels to resample a column from for a target level, best first (:func:`geohierarchy.source_choice.rank_sources`).

        Args:
            column: Column name.
            target: Level to fill.
            aoi: Area of interest; None uses the target's extent.

        Returns:
            Level names, best first.
        """
        from geohierarchy.source_choice import rank_sources

        return rank_sources(self, column, target, aoi)

    # ================================================================
    # ACCESS
    # ================================================================

    def get_level(
        self, name: str, columns: Optional[Sequence[str]] = None
    ) -> gpd.GeoDataFrame:
        """Return a level's geometry joined with its attribute table.

        Args:
            name: Name of the level to retrieve.
            columns: If given, only these attribute columns (plus the id
                column, always included) are pulled from the level's Polars
                attribute table before the pandas merge/`.to_pandas()`
                conversion -- e.g. a metro-scale H3 level can carry 100+
                census/derived columns even though a given consumer (e.g.
                vector-tile generation, which only needs `popup_fields` +
                the active style column) uses only a handful. Selecting
                first avoids materializing every column's full-length
                pandas Series just to drop most of them a moment later.
                `None` (default) keeps prior behavior: every stored
                attribute column.

        Returns:
            A GeoDataFrame combining the level's geometry with the
            requested attribute columns (or all of them, if `columns` is
            `None`).
        """
        id_col = self.id_cols[name]
        attrs = self.levels[name]
        if columns is not None:
            keep = [id_col] + [
                c for c in dict.fromkeys(columns) if c in attrs.columns and c != id_col
            ]
            attrs = attrs.select(keep)
        return self.geometries[name][[id_col, "geometry"]].merge(
            attrs.to_pandas(),
            on=id_col,
        )

    def level_bounds(self, name: str) -> tuple:
        """Return a level's ``(minx, miny, maxx, maxy)`` extent, without materializing it.

        :meth:`add_level` already stores per-feature ``minx``/``miny``/
        ``maxx``/``maxy`` columns, so the level's extent is four Polars
        aggregations over columns already in memory. Callers that only need
        an extent (e.g. centering a map) previously went through
        :meth:`get_level`, which re-joins geometry with the full attribute
        table row by row -- gigabytes of work for four numbers on a
        metro-scale level.

        Args:
            name: Name of the level.

        Returns:
            ``(minx, miny, maxx, maxy)`` in the hierarchy's CRS.
        """
        df = self.levels[name]
        if all(c in df.columns for c in ("minx", "miny", "maxx", "maxy")):
            return (
                df["minx"].min(),
                df["miny"].min(),
                df["maxx"].max(),
                df["maxy"].max(),
            )
        return tuple(self.geometries[name].total_bounds)

    def __getitem__(self, key: str) -> gpd.GeoDataFrame:
        """Alias for :meth:`get_level`, e.g. ``hierarchy["city"]``.

        Args:
            key: Name of the level to retrieve.

        Returns:
            A GeoDataFrame combining the level's geometry with every
            attribute column currently stored for it.
        """
        return self.get_level(key)
