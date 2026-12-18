"""Adding outside data to a level."""
from __future__ import annotations

from typing import Dict, Optional, Union, Literal, List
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
        """Inject columns from an external (non-layer) vector dataset into a level.

        Unlike :meth:`add_level`, ``gdf`` does not become part of the
        hierarchy graph -- it is only used as a one-off source of column
        values for ``level``. The direction of resampling is auto-detected
        (a finer source upscales into ``level``, a coarser source
        downscales) unless ``upscale`` is given explicitly. The strategy
        passed in ``agg`` is also registered for the injected columns
        going forward, so it is what :meth:`propagate` later uses to move
        them to every other level -- which happens automatically as part
        of this call, so there's no need to call :meth:`propagate`
        manually afterward.

        Args:
            gdf: External geometries and attributes to inject from.
            level: Name of the level to inject the columns into.
            columns: Column name or list of column names in ``gdf`` to
                inject. If ``None``, every propagatable column is used.
            agg: Aggregation strategy (or per-column mapping) used both
                for this injection and registered for future propagation
                of the column.
            geoweight_by: Whether to weight overlaps by ``"area"`` or
                ``"length"``. Auto-detected from ``gdf``'s geometry type
                if not given.
            upscale: Force the resampling direction. If ``None``, it is
                inferred by comparing the median geoweight of ``gdf`` to
                that of ``level``.
            buffer: Optional buffer distance (in the hierarchy CRS'
                units) applied to whichever side is polygonal, useful for
                capturing near-miss overlaps (e.g. streets near block
                boundaries).
            fill_null: Value(s) used to fill nulls left after injection --
                a scalar applied to every injected column, a per-column
                mapping, or ``None`` to leave nulls as-is.
            intersection_mode: Forwarded to :func:`get_id_mapping` --
                overrides the legacy ``geoweighted``-derived default
                ("exact" if geoweighted else "centroid"). Pass
                ``"intersects"`` for a real geometry-touches test without
                either the "centroid" mode's centroid-substitution
                near-miss risk or "exact"'s much more expensive area-overlay
                computation.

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

        tid = "_tid"
        gdf[tid] = np.arange(len(gdf))

        if upscale is None:
            source_median = gdf[geoweight_by].median()
            level_median = (
                self.levels[level].select(pl.col(geoweight_by).median()).item()
            )
            upscale = source_median < level_median

        if buffer > 0:
            if upscale:
                dst_gdf = self.geometries[level].copy()
                if "geometry_type" not in dst_gdf.columns:
                    dst_gdf["geometry_type"] = dst_gdf.geometry.geom_type.str.replace(
                        "^Multi", "", regex=True
                    )
                mask = dst_gdf["geometry_type"] == "Polygon"
                dst_gdf = dst_gdf.to_crs(dst_gdf.estimate_utm_crs())
                dst_gdf.geometry = dst_gdf.geometry.buffer(buffer, resolution=2)
                dst_gdf.loc[mask, "geometry"] = dst_gdf.loc[mask, "geometry"].boundary
                dst_gdf = dst_gdf.to_crs(self.crs).drop(columns=["geometry_type"])
            else:
                if "geometry_type" not in gdf.columns:
                    gdf["geometry_type"] = gdf.geometry.geom_type.str.replace(
                        "^Multi", "", regex=True
                    )
                mask = gdf["geometry_type"] == "Polygon"
                gdf = gdf.to_crs(gdf.estimate_utm_crs())
                gdf.geometry = gdf.geometry.buffer(buffer, resolution=2)
                gdf.loc[mask, "geometry"] = gdf.loc[mask, "geometry"].boundary
                gdf = gdf.to_crs(self.crs).drop(columns=["geometry_type"])
        else:
            dst_gdf = self.geometries[level]

        if upscale:
            mapping = get_id_mapping(
                gdf,
                dst_gdf,
                tid,
                self.id_cols[level],
                geoweighted=is_geoweighted,
                how=geoweight_by,
                intersection_mode=intersection_mode,
            )
        else:
            mapping = get_id_mapping(
                dst_gdf,
                gdf,
                self.id_cols[level],
                tid,
                geoweighted=is_geoweighted,
                how=geoweight_by,
                intersection_mode=intersection_mode,
            )

        # Injecting a column resets its propagation state to just this level,
        # so it gets recomputed everywhere else on the next propagate().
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

        if upscale:
            if isinstance(agg, dict):
                columns = [c for c in columns if c in agg]
                exprs = [e for c in columns for e in agg[c].upscale_aggs([c])]
                result = joined.group_by(self.id_cols[level]).agg(exprs)
            else:
                result = agg.upscale(joined, self.id_cols[level], columns)
        else:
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
            # 2026-09-06 bug fix (live report -- Hamburg's Zensus grid
            # population replacement silently failing with "Reindexing only
            # valid with uniquely valued Index objects"): a destination row
            # in `level` can overlap more than one source row (e.g. an H3
            # cell straddling two 100m Zensus grid squares), which leaves
            # one FRAGMENT row per overlap in `result`, still keyed by the
            # source id (`tid`), not consolidated by destination id at all.
            # Without this group_by, the final `.join(..., on=self.id_cols[level])`
            # below duplicates every such destination row once per fragment
            # -- exactly the caller-facing symptom (a "population" column
            # whose id index is no longer unique). `consolidate_downscale`
            # exists specifically for this (e.g. `Sum` sums the fragments
            # back together, since its downscaled shares are built to sum
            # back to the source total) but was never actually being
            # invoked here.
            if consolidate_exprs:
                result = result.group_by(self.id_cols[level]).agg(consolidate_exprs)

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

        # ---------------- column registry ----------------
        for col in columns:
            self._init_column(col)
            self.columns[col]["native_levels"].add(level)
            self.columns[col]["levels"].add(level)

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
        transform=None,
        crs=None,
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
