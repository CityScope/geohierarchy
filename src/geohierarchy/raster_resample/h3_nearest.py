"""Rasters to H3 cells by nearest pixel and point resampling."""
from __future__ import annotations

from typing import Iterator, Optional, Tuple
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
    """Assign points to their H3 cell; counts keep their total, other values their mean.

    Counts: mean point density per cell times cell area, rescaled to the input total.
    Otherwise: mean per cell, rescaled so the cell mean equals the point mean.

    Args:
        lat: Latitudes (EPSG:4326).
        lng: Longitudes (EPSG:4326).
        value: Counts (``is_count=True``) or densities/rates.
        resolution: Target H3 resolution.
        is_count: Whether ``value`` is an absolute count.
        point_area_m2: Area each point represents; required for counts.
        h3_col: Output cell-id column.
        value_col: Output value column.

    Returns:
        DataFrame [h3_col, value_col], one row per cell with a point.

    Raises:
        ValueError: If ``is_count`` and ``point_area_m2`` is missing.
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
        return _counts_per_cell(df, h3_col, value_col)

    df = pl.DataFrame({h3_col: cell_strings, value_col: value})
    grouped = df.group_by(h3_col).agg(pl.col(value_col).mean())
    raster_mean_of_assigned = float(df[value_col].mean())
    h3_mean = float(grouped[value_col].mean())
    if h3_mean != 0:
        scale = raster_mean_of_assigned / h3_mean
        grouped = grouped.with_columns((pl.col(value_col) * scale).alias(value_col))
    return grouped


def _counts_per_cell(df: pl.DataFrame, h3_col: str, value_col: str) -> pl.DataFrame:
    """Mean ``_density`` per cell times cell area, rescaled to the sum of ``_value``."""
    import h3ronpy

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


def _pixel_centres(
    src: rio.DatasetReader, nodata: Optional[float], is_count: bool, row_chunk: int
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Per row block, the valid pixels' (lat, lng, value, area m^2 if ``is_count``)."""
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

        area_chunk = None
        if is_geographic:
            lng_chunk, lat_chunk = xs, ys
            if is_count:
                lat_rad = np.radians(lat_chunk)
                width_m = px_w * (np.pi / 180.0) * earth_r * np.cos(lat_rad)
                height_m = px_h * (np.pi / 180.0) * earth_r
                area_chunk = np.abs(width_m * height_m)
        else:
            lng_chunk, lat_chunk = to_wgs84.transform(xs, ys)
            lng_chunk = np.asarray(lng_chunk)
            lat_chunk = np.asarray(lat_chunk)
            if is_count:
                area_chunk = np.full(vals.shape, px_w * px_h, dtype=np.float64)

        yield lat_chunk, lng_chunk, vals, area_chunk


def raster_to_h3_nearest(
    tif_path: str,
    resolution: int,
    value_col: str = "value",
    h3_col: str = "h3_cell",
    nodata: Optional[float] = None,
    is_count: bool = True,
    row_chunk: int = 4096,
) -> pl.DataFrame:
    """Raster to H3 by pixel centres through :func:`resample_points_to_h3`.

    Args:
        tif_path: Single-band GeoTIFF.
        resolution: Target H3 resolution.
        value_col: Output value column.
        h3_col: Output cell-id column.
        nodata: Missing-value sentinel; default the file's.
        is_count: True for absolute counts, False for densities or rates.
        row_chunk: Rows read at a time.

    Returns:
        DataFrame [h3_col, value_col].
    """
    with rio.open(tif_path) as src:
        nodata = src.nodata if nodata is None else nodata
        chunks = list(_pixel_centres(src, nodata, is_count, row_chunk))

    if not chunks:
        return pl.DataFrame(
            {h3_col: [], value_col: []}, schema={h3_col: pl.Utf8, value_col: pl.Float64}
        )

    lat_parts, lng_parts, value_parts, area_parts = zip(*chunks)
    return resample_points_to_h3(
        np.concatenate(lat_parts),
        np.concatenate(lng_parts),
        np.concatenate(value_parts),
        resolution,
        is_count=is_count,
        point_area_m2=np.concatenate(area_parts) if is_count else None,
        h3_col=h3_col,
        value_col=value_col,
    )
