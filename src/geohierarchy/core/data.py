"""Adding outside data to a level."""
from __future__ import annotations
from typing import Any

from typing import Dict, Optional, Union, Literal, List, Tuple
import numpy as np
import geopandas as gpd
import polars as pl
from ..utils import (
    pandas_to_polars,
    vectorize_raster_polars,
    get_id_mapping,
    area,
    length,
)
from ..aggregation import AggregationStrategy
import rasterio


def _add_geoweight(gdf: gpd.GeoDataFrame, geoweight_by: Optional[Literal["area", "length"]]) -> Literal["area", "length"]:
    """Add the ``area`` or ``length`` weight column to ``gdf`` in place and return its name."""
    if geoweight_by is None:
        geom_types = (
            gdf.geometry.geom_type.str.replace("^Multi", "", regex=True)
            .drop_duplicates()
            .to_list()
        )
        geoweight_by = "area" if "Polygon" in geom_types else "length"

    if geoweight_by == "area":
        gdf["area"] = area(gdf)
    else:
        gdf["length"] = length(gdf)
    return geoweight_by


def _buffered(gdf: gpd.GeoDataFrame, buffer: float, crs: object, outline: bool) -> gpd.GeoDataFrame:
    """``gdf`` buffered in UTM, back in ``crs`` without ``geometry_type``; ``outline`` reduces polygons to the buffered ring."""
    if "geometry_type" not in gdf.columns:
        gdf["geometry_type"] = gdf.geometry.geom_type.str.replace(
            "^Multi", "", regex=True
        )
    mask = gdf["geometry_type"] == "Polygon"
    gdf = gdf.to_crs(gdf.estimate_utm_crs())
    gdf.geometry = gdf.geometry.buffer(buffer, resolution=2)
    if outline:
        gdf.loc[mask, "geometry"] = gdf.loc[mask, "geometry"].boundary
    return gdf.to_crs(crs).drop(columns=["geometry_type"])


def _resample_joined(
    joined: pl.DataFrame,
    agg: Union[AggregationStrategy, Dict[str, AggregationStrategy]],
    columns: List[str],
    id_col: str,
    tid: str,
    upscale: bool,
) -> Tuple[pl.DataFrame, List[str]]:
    """Aggregate the joined mapping per destination id; return it and the columns it holds."""
    if upscale:
        if isinstance(agg, dict):
            columns = [c for c in columns if c in agg]
            exprs = [e for c in columns for e in agg[c].upscale_aggs([c])]
            return joined.group_by(id_col).agg(exprs), columns
        return agg.upscale(joined, id_col, columns), columns

    if isinstance(agg, dict):
        columns = [c for c in columns if c in agg]
        exprs = [e for c in columns for e in agg[c].downscale_exprs([c], tid)]
        result = joined.with_columns(exprs) if exprs else joined
        consolidate_exprs = [
            e for c in columns for e in agg[c].consolidate_downscale([c])
        ]
    else:
        result = agg.downscale(joined, tid, columns)
        consolidate_exprs = agg.consolidate_downscale(columns)
    # A destination row can overlap several source rows: merge the fragments so ids stay unique.
    if consolidate_exprs:
        result = result.group_by(id_col).agg(consolidate_exprs)
    return result, columns


class _GeoHierarchyDataMixin:
    """Adding outside vector and raster data to a level."""

    # ================================================================
    # VECTOR INPUT (NON-LAYER DATA)
    # ================================================================

    def add_vector_data(
        self,
        gdf: gpd.GeoDataFrame,
        level: str,
        columns: Optional[Union[str, List[str]]] = None,
        agg: Union[AggregationStrategy, Dict[str, AggregationStrategy], None] = None,
        geoweight_by: Optional[Literal["area", "length"]] = None,
        upscale: Optional[bool] = None,
        buffer: float = 0,
        fill_null: Union[int, float, Dict[str, Union[int, float]], None] = 0,
        intersection_mode: Optional[
            Literal["centroid", "touches", "exact", "intersects"]
        ] = None,
    ) -> None:
        """Resample columns of an outside GeoDataFrame into a level and propagate them.

        ``gdf`` does not join the hierarchy graph.

        Args:
            gdf: External geometries and attributes.
            level: Level receiving the columns.
            columns: Columns of ``gdf``; default all propagable ones.
            agg: Strategy or per-column mapping; also registered for propagation.
            geoweight_by: ``"area"`` or ``"length"``; default from the geometry type.
            upscale: Force the direction; default compares median geoweights.
            buffer: Buffer in metres on the coarser side; when upscaling, polygons become their outline.
            fill_null: Scalar or per-column value for nulls; ``None`` keeps them.
            intersection_mode: Forwarded to :func:`get_id_mapping`.

        Raises:
            Exception: If ``agg`` is not given.
        """
        if isinstance(columns, str):
            columns = [columns]

        if agg is None:
            raise Exception("The 'agg' keyword is required")

        gdf = gdf.copy()
        if gdf.geometry.name != "geometry":
            gdf = gdf.rename(columns={gdf.geometry.name: "geometry"})
            gdf = gdf.set_geometry("geometry")

        if columns is None:
            columns = [
                col for col in gdf.columns if col not in self.non_propagable_cols
            ]

        gdf = gdf.to_crs(self.crs)

        if isinstance(agg, dict):
            is_geoweighted = any(getattr(a, "geoweighted", False) for a in agg.values())
        else:
            is_geoweighted = getattr(agg, "geoweighted", False)

        if is_geoweighted or upscale is None:
            geoweight_by = _add_geoweight(gdf, geoweight_by)

        tid = "_tid"
        gdf[tid] = np.arange(len(gdf))

        if upscale is None:
            source_median = gdf[geoweight_by].median()
            level_median = (
                self.levels[level].select(pl.col(geoweight_by).median()).item()
            )
            upscale = source_median < level_median

        mapping, gdf = self._outside_mapping(
            gdf, level, tid, upscale, buffer, is_geoweighted, geoweight_by, intersection_mode
        )

        # Injected columns restart from their native levels, so propagate() recomputes them.
        for col in columns:
            if col in self.columns:
                self.columns[col]["derived_levels"].clear()
                self.columns[col]["levels"].clear()
                self.columns[col]["levels"].update(self.columns[col]["native_levels"])

        col_selection = [c for c in gdf.columns if c not in self.non_propagable_cols]
        df_pl = pandas_to_polars(gdf[col_selection])
        if tid in mapping.columns and mapping[tid].dtype != df_pl[tid].dtype:   # an empty mapping (nothing meets) has no integer id dtype
            mapping = mapping.with_columns(mapping[tid].cast(df_pl[tid].dtype))
        joined = mapping.join(df_pl, on=tid)

        result, columns = _resample_joined(joined, agg, columns, self.id_cols[level], tid, upscale)
        self._store_outside_columns(level, result, columns, fill_null)
        self._register_outside_columns(level, columns, agg)

    def _outside_mapping(
        self,
        gdf: gpd.GeoDataFrame,
        level: str,
        tid: str,
        upscale: bool,
        buffer: float,
        is_geoweighted: bool,
        geoweight_by: Optional[Literal["area", "length"]],
        intersection_mode: Optional[Literal["centroid", "touches", "exact", "intersects"]],
    ) -> Tuple[pl.DataFrame, gpd.GeoDataFrame]:
        """Id mapping between ``gdf`` and the level (buffering the coarser side) and ``gdf`` as used.

        Upscaling matches against the level's buffered outlines, downscaling against the whole buffered areas.
        """
        if buffer > 0:
            if upscale:
                dst_gdf = _buffered(self.geometries[level].copy(), buffer, self.crs, outline=True)
            else:
                gdf = _buffered(gdf, buffer, self.crs, outline=False)
                dst_gdf = self.geometries[level]
        else:
            dst_gdf = self.geometries[level]

        if upscale:
            src, dst, src_id, dst_id = gdf, dst_gdf, tid, self.id_cols[level]
        else:
            src, dst, src_id, dst_id = dst_gdf, gdf, self.id_cols[level], tid
        mapping = get_id_mapping(
            src,
            dst,
            src_id,
            dst_id,
            geoweighted=is_geoweighted,
            how=geoweight_by,
            intersection_mode=intersection_mode,
        )
        return mapping, gdf

    def _store_outside_columns(
        self,
        level: str,
        result: pl.DataFrame,
        columns: List[str],
        fill_null: Union[int, float, Dict[str, Union[int, float]], None],
    ) -> None:
        """Join the resampled columns onto the level table and fill its nulls."""
        _idc = self.id_cols[level]
        if _idc in result.columns and result[_idc].dtype != self.levels[level][_idc].dtype:   # nothing met (empty result): its id column has no integer dtype
            result = result.with_columns(result[_idc].cast(self.levels[level][_idc].dtype))
        self.levels[level] = (
            self.levels[level]
            .drop(columns, strict=False)
            .join(
                result.select([self.id_cols[level], *columns]),
                on=self.id_cols[level],
                how="left",
            )
        )

        self.levels[level] = self.levels[level].with_columns(
            [pl.col(col).fill_nan(None) for col in columns]
        )

        if isinstance(fill_null, (float, int)):
            self.levels[level] = self.levels[level].with_columns(
                [pl.col(col).fill_null(fill_null) for col in columns]
            )
        elif isinstance(fill_null, dict):
            self.levels[level] = self.levels[level].with_columns(
                [pl.col(col).fill_null(fill) for col, fill in fill_null.items()]
            )

    def _register_outside_columns(
        self,
        level: str,
        columns: List[str],
        agg: Union[AggregationStrategy, Dict[str, AggregationStrategy]],
    ) -> None:
        """Mark the columns native at ``level`` and register their strategies."""
        # Register all columns first: set_aggregation propagates, and propagate() drops
        # the values of columns not yet registered at this level.
        for col in columns:
            self._init_column(col)
            self.columns[col]["native_levels"].add(level)
            self.columns[col]["levels"].add(level)

        for col in columns:
            if col in self.non_propagable_cols:
                continue

            if isinstance(agg, dict):
                if col in agg:
                    self.set_aggregation(col, agg[col])
            else:
                self.set_aggregation(col, agg)

    # ================================================================
    # RASTER INPUT (NON-LAYER DATA)
    # ================================================================

    def add_raster_data(
        self,
        raster: Union[np.ndarray, str],
        column: str,
        level: str,
        agg: Union[AggregationStrategy, Dict[str, AggregationStrategy], None] = None,
        upscale: bool = True,
        transform: Optional[rasterio.Affine] = None,
        crs: Any = None,
    ) -> None:
        """Inject a raster band's values into a level as pixel-centroid points.

        The raster is vectorized into point geometries at each pixel
        centroid (non-null cells only), then delegated to
        :meth:`add_vector_data` with ``geoweight_by="area"``.

        Args:
            raster: Either a path to a raster file (opened with
                ``rasterio``) or an in-memory 2D array of values. If an
                array, ``transform`` and ``crs`` must be supplied.
            column: Name to give the injected column.
            level: Name of the level to inject the column into.
            agg: Aggregation strategy (or per-column mapping) used for
                this injection and registered for future propagation. See
                :meth:`add_vector_data`.
            upscale: Whether to aggregate pixels into level polygons
                (``True``) or disaggregate level values onto pixels
                (``False``).
            transform: Affine transform for ``raster`` when given as an
                array. Required if ``raster`` is not a file path.
            crs: Coordinate reference system for ``raster`` when given as
                an array. Required if ``raster`` is not a file path.

        Raises:
            ValueError: If ``raster`` is an array and either ``transform``
                or ``crs`` is missing.
        """

        if isinstance(raster, str):
            import rasterio as rio

            with rio.open(raster) as src:
                raster = src.read(1)
                transform = src.transform
                crs = src.crs

        if transform is None or crs is None:
            raise ValueError(
                "Raster metadata incomplete: 'transform' and 'crs' are required."
            )

        df = vectorize_raster_polars(raster, transform)

        gdf = gpd.GeoDataFrame(
            df.select(pl.col("value").alias(column)).to_pandas(),
            geometry=gpd.points_from_xy(df["x"], df["y"]),
            crs=crs,
        ).to_crs(self.crs)

        self.add_vector_data(
            gdf,
            level=level,
            columns=[column],
            agg=agg,
            geoweight_by="area",
            upscale=upscale,
        )
