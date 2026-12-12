"""Rasters to H3 cells by nearest pixel and point resampling."""
from __future__ import annotations

from typing import List, Optional
import numpy as np
import polars as pl
import rasterio as rio






def resample_points_to_h3(
    lat: np.ndarray,
    lng: np.ndarray,
    value: np.ndarray,
    resolution: int,
    is_count: bool = True,
    point_area_m2: Optional[np.ndarray] = None,
    h3_col: str = "h3_cell",
    value_col: str = "value",
) -> pl.DataFrame:
    """Fast, approximate-but-mass-conserving point/pixel -> H3 resample.

    2026-09-04, explicit user request/spec: a much cheaper alternative to
    :func:`raster_to_polygons`'s exact area-weighted overlay, for the common
    case of a dense point/pixel cloud (raster pixel centers, or a real
    gridded census source like Germany's Zensus 100m grid) being resampled
    onto H3 cells noticeably LARGER than the source spacing -- exact overlay
    is real work this doesn't need to pay for at that scale. Pure polars +
    ``h3ronpy`` vector ops, no per-point geometry/STRtree at all:

    1. (``is_count=True`` only) convert each point's ``value`` to a density
       by dividing by ``point_area_m2`` -- skip this for a source that's
       already a mean/rate/density/relative quantity (``is_count=False``,
       e.g. a `pop_density`-shaped raster), which starts directly at step 2
       on the raw ``value`` array.
    2. assign each point to its containing H3 cell at ``resolution``
       (``h3ronpy.vector.coordinates_to_cells`` -- for a hexagonal grid,
       "the cell whose lattice point is nearest" and "the cell containing
       this coordinate" are the same cell by construction, so this needs no
       separate nearest-neighbor search against a target grid), then take
       the MEAN density of every point assigned to the same cell.
    3. (``is_count=True`` only) multiply each cell's mean density by that
       cell's own real geodesic area (``h3ronpy.cells_area_m2``) to recover
       a count.
    4. (``is_count=True`` only) rescale every cell's count by a single
       global factor so ``sum(output value)`` exactly equals ``sum(value)``
       over every point that got assigned a cell (in practice every valid
       point, since H3 tiles the whole globe -- there is no "too far"
       case at the point-assignment step itself; the rescale still exists
       because step 2's per-cell MEAN-of-densities is only an
       approximation of the true within-cell distribution, unlike
       :func:`raster_to_polygons`'s exact overlay, so a global correction
       is needed to keep the total exactly right even though individual
       cells are only approximately right).

    For ``is_count=False``, the output is simply each cell's mean of
    ``value`` over its assigned points -- no area multiply, no rescale (a
    global sum of a rate/density column isn't a meaningful conserved
    quantity to correct against).

    Args:
        lat: Point latitudes (degrees, EPSG:4326).
        lng: Point longitudes (degrees, EPSG:4326).
        value: Point values -- a count (``is_count=True``) or an
            already-relative quantity (``is_count=False``).
        resolution: Target H3 resolution.
        is_count: Whether ``value`` is an absolute count needing the
            density-conversion + area-recovery + conservation-rescale
            treatment (``True``, default) or is already a mean/rate/density
            (``False``, in which case ``point_area_m2`` is not needed).
        point_area_m2: Each point's own represented area in m^2 (e.g. a
            raster pixel's real geodesic footprint, or a gridded census
            cell's known cell size). Required when ``is_count=True``.
        h3_col: Output H3 cell-id column name (hex string, matching this
            codebase's `h3_cell` convention).
        value_col: Output value column name.

    Returns:
        Polars DataFrame with ``h3_col`` and ``value_col`` -- one row per
        H3 cell touched by at least one input point.
    """
    import h3ronpy
    import h3ronpy.vector as h3v

    lat = np.asarray(lat, dtype=np.float64)
    lng = np.asarray(lng, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    valid = np.isfinite(lat) & np.isfinite(lng) & np.isfinite(value)
    if is_count:
        if point_area_m2 is None:
            raise ValueError("point_area_m2 is required when is_count=True")
        point_area_m2 = np.asarray(point_area_m2, dtype=np.float64)
        valid = valid & np.isfinite(point_area_m2) & (point_area_m2 > 0)

    lat, lng, value = lat[valid], lng[valid], value[valid]
    if lat.size == 0:
        return pl.DataFrame(
            {h3_col: [], value_col: []}, schema={h3_col: pl.Utf8, value_col: pl.Float64}
        )

    cell_ids = h3v.coordinates_to_cells(lat, lng, resolution)
    cell_strings = h3ronpy.cells_to_string(cell_ids)

    if is_count:
        density = value / point_area_m2[valid]
        df = pl.DataFrame({h3_col: cell_strings, "_density": density, "_value": value})
        grouped = df.group_by(h3_col).agg(
            pl.col("_density").mean().alias("_mean_density"),
        )
        unique_cells = grouped[h3_col].to_list()
        cell_area_m2 = np.asarray(
            h3ronpy.cells_area_m2(h3ronpy.cells_parse(unique_cells))
        )
        grouped = grouped.with_columns(pl.Series("_cell_area_m2", cell_area_m2))
        grouped = grouped.with_columns(
            (pl.col("_mean_density") * pl.col("_cell_area_m2")).alias(value_col)
        )
        raster_total = float(df["_value"].sum())
        h3_total = float(grouped[value_col].sum())
        if h3_total > 0:
            scale = raster_total / h3_total
            grouped = grouped.with_columns((pl.col(value_col) * scale).alias(value_col))
        return grouped.select([h3_col, value_col])

    df = pl.DataFrame({h3_col: cell_strings, value_col: value})
    grouped = df.group_by(h3_col).agg(pl.col(value_col).mean())
    # 2026-09-04, explicit user spec (`is_count=False`, an already
    # relative/density/mean raster): rescale so the mean of the assigned
    # RASTER points (every point that got an h3 cell, point-weighted) and
    # the mean of the output H3 CELLS (one value per cell, cell-weighted --
    # deliberately NOT point-weighted, cells with more assigned points
    # don't count more) agree. These two means differ whenever cells get
    # unequal numbers of assigned points, which is the common case -- this
    # rescale corrects the point-count-driven skew the same way the
    # `is_count=True` branch's step-4 rescale corrects for its own
    # approximation, applied here to a MEAN target instead of a SUM target.
    raster_mean_of_assigned = float(df[value_col].mean())
    h3_mean = float(grouped[value_col].mean())
    if h3_mean != 0:
        scale = raster_mean_of_assigned / h3_mean
        grouped = grouped.with_columns((pl.col(value_col) * scale).alias(value_col))
    return grouped


def raster_to_h3_nearest(
    tif_path: str,
    resolution: int,
    value_col: str = "value",
    h3_col: str = "h3_cell",
    nodata: Optional[float] = None,
    is_count: bool = True,
    row_chunk: int = 4096,
) -> pl.DataFrame:
    """Fast raster -> H3 resample via :func:`resample_points_to_h3` (pixel centers, not exact overlay).

    Reads the raster in horizontal row-block windows (bounded by
    ``row_chunk``, default 4096 rows) so peak memory scales with one
    chunk's pixel count, not the whole raster -- each chunk's valid
    (non-nodata) pixel centers/values/areas are extracted and accumulated;
    the actual H3 assignment + mean + rescale happens once, over the full
    accumulated point set, in :func:`resample_points_to_h3`.

    Pixel area (needed for ``is_count=True``'s density conversion): for a
    geographic (degree) CRS -- WorldPop's real shipping CRS -- uses the
    standard equirectangular approximation (``R = 6,371,000m``, pixel
    width scaled by ``cos(latitude)``), accurate to well under 0.1% at
    typical WorldPop pixel sizes (~100m) and normal (non-polar) latitudes.
    For a projected (metric) CRS, pixel area is simply
    ``abs(transform.a * transform.e)`` (already in real m^2), and pixel
    centers are reprojected to EPSG:4326 for the H3 assignment step (via
    ``pyproj``) since ``coordinates_to_cells`` needs real lat/lng.

    Args:
        tif_path: Path to a single-band GeoTIFF.
        resolution: Target H3 resolution.
        value_col: Output value column name.
        h3_col: Output H3 cell-id column name.
        nodata: Nodata sentinel to exclude (default: read from the file
            itself).
        is_count: See :func:`resample_points_to_h3`.
        row_chunk: Rows per read window.

    Returns:
        Polars DataFrame with ``h3_col`` and ``value_col``.
    """
    lat_parts: List[np.ndarray] = []
    lng_parts: List[np.ndarray] = []
    value_parts: List[np.ndarray] = []
    area_parts: List[np.ndarray] = []

    with rio.open(tif_path) as src:
        nodata = src.nodata if nodata is None else nodata
        transform = src.transform
        is_geographic = src.crs is not None and src.crs.is_geographic
        to_wgs84 = None
        if not is_geographic:
            import pyproj

            to_wgs84 = pyproj.Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)

        px_w = abs(transform.a)
        px_h = abs(transform.e)
        earth_r = 6_371_000.0

        for row_start in range(0, src.height, row_chunk):
            n_rows = min(row_chunk, src.height - row_start)
            window = rio.windows.Window(0, row_start, src.width, n_rows)
            array = src.read(1, window=window).astype(np.float64)
            if nodata is not None:
                array = np.where(array == nodata, np.nan, array)
            valid_mask = np.isfinite(array)
            if not valid_mask.any():
                continue
            rows_idx, cols_idx = np.nonzero(valid_mask)
            vals = array[valid_mask]
            # Pixel-center coordinates via the window's own affine transform.
            window_transform = rio.windows.transform(window, transform)
            xs = (
                window_transform.c
                + (cols_idx + 0.5) * window_transform.a
                + (rows_idx + 0.5) * window_transform.b
            )
            ys = (
                window_transform.f
                + (cols_idx + 0.5) * window_transform.d
                + (rows_idx + 0.5) * window_transform.e
            )

            if is_geographic:
                lng_chunk, lat_chunk = xs, ys
                if is_count:
                    lat_rad = np.radians(lat_chunk)
                    width_m = px_w * (np.pi / 180.0) * earth_r * np.cos(lat_rad)
                    height_m = px_h * (np.pi / 180.0) * earth_r
                    area_chunk = np.abs(width_m * height_m)
                else:
                    area_chunk = None
            else:
                if to_wgs84 is not None:
                    lng_chunk, lat_chunk = to_wgs84.transform(xs, ys)
                    lng_chunk = np.asarray(lng_chunk)
                    lat_chunk = np.asarray(lat_chunk)
                else:
                    lng_chunk, lat_chunk = xs, ys
                area_chunk = (
                    np.full(vals.shape, px_w * px_h, dtype=np.float64)
                    if is_count
                    else None
                )

            lat_parts.append(lat_chunk)
            lng_parts.append(lng_chunk)
            value_parts.append(vals)
            if is_count:
                area_parts.append(area_chunk)

    if not lat_parts:
        return pl.DataFrame(
            {h3_col: [], value_col: []}, schema={h3_col: pl.Utf8, value_col: pl.Float64}
        )

    lat_all = np.concatenate(lat_parts)
    lng_all = np.concatenate(lng_parts)
    value_all = np.concatenate(value_parts)
    area_all = np.concatenate(area_parts) if is_count else None

    return resample_points_to_h3(
        lat_all,
        lng_all,
        value_all,
        resolution,
        is_count=is_count,
        point_area_m2=area_all,
        h3_col=h3_col,
        value_col=value_col,
    )
