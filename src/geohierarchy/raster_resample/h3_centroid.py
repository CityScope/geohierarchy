"""Rasters to H3 cells by the pixels whose centre falls in the cell."""
from __future__ import annotations

from typing import Optional
import numpy as np
import polars as pl
import rasterio as rio






def _sum_valid_raster(
    tif_path: str, nodata: Optional[float], row_chunk: int = 4096
) -> float:
    """Sum of every non-nodata pixel value in the raster, read in bounded row-block windows."""
    total = 0.0
    with rio.open(tif_path) as src:
        nodata = src.nodata if nodata is None else nodata
        for row_start in range(0, src.height, row_chunk):
            n_rows = min(row_chunk, src.height - row_start)
            window = rio.windows.Window(0, row_start, src.width, n_rows)
            array = src.read(1, window=window).astype(np.float64)
            if nodata is not None:
                array = np.where(array == nodata, np.nan, array)
            valid = np.isfinite(array)
            if valid.any():
                total += float(array[valid].sum())
    return total


def _mean_valid_raster(
    tif_path: str, nodata: Optional[float], row_chunk: int = 4096
) -> Optional[float]:
    """Mean of every non-nodata pixel value in the raster, read in bounded row-block windows."""
    total = 0.0
    count = 0
    with rio.open(tif_path) as src:
        nodata = src.nodata if nodata is None else nodata
        for row_start in range(0, src.height, row_chunk):
            n_rows = min(row_chunk, src.height - row_start)
            window = rio.windows.Window(0, row_start, src.width, n_rows)
            array = src.read(1, window=window).astype(np.float64)
            if nodata is not None:
                array = np.where(array == nodata, np.nan, array)
            valid = np.isfinite(array)
            if valid.any():
                total += float(array[valid].sum())
                count += int(valid.sum())
    return total / count if count else None


def raster_to_h3_by_centroid(
    tif_path: str,
    resolution: int,
    value_col: str = "value",
    h3_col: str = "h3_cell",
    nodata: Optional[float] = None,
    is_count: bool = True,
) -> pl.DataFrame:
    """Raster -> H3 resample by sampling the raster AT each H3 cell's own centroid.

    The inverse direction of :func:`raster_to_h3_nearest` -- for use when
    the target H3 resolution is FINER than the raster's own pixel spacing
    (see :func:`raster_to_h3_auto`'s docstring for when this applies).
    Aggregating sparse pixel centers into a denser H3 grid (as
    `raster_to_h3_nearest`/`resample_points_to_h3` do) leaves most cells
    with zero assigned pixels in that regime -- most H3 cells simply don't
    contain any pixel center. Sampling the raster's own value at each H3
    cell's centroid instead guarantees a value for every cell whose
    centroid falls within the raster's valid-data extent, at the cost of
    point-sampling noise (a cell's density is exactly its centroid's pixel
    value, not a true area-weighted average over the cell) -- corrected for
    in aggregate by the same global conservation rescale step 4 uses.

    Steps (matching :func:`resample_points_to_h3`'s spec, applied in the
    other direction):
    1. Generate every H3 cell at `resolution` whose centroid falls within
       the raster's bounding-box footprint (`h3ronpy.vector.geometry_to_cells`).
    2. Sample the raster's value at each cell's own centroid (nearest
       pixel, `rasterio.DatasetReader.sample`).
    3. (`is_count=True`) convert each sampled value to a density (divide by
       that pixel's own real area), multiply by the H3 CELL's own area to
       recover a count.
    4. (`is_count=True`) rescale every cell's count by a single global
       factor so `sum(output value)` matches the TRUE sum of every valid
       pixel in the raster (not just the sampled ones) -- this is what
       corrects for the point-sampling approximation in aggregate, exactly
       as `resample_points_to_h3`'s own rescale corrects for its
       mean-of-densities approximation.

    Args:
        tif_path: Path to a single-band GeoTIFF.
        resolution: Target H3 resolution.
        value_col: Output value column name.
        h3_col: Output H3 cell-id column name.
        nodata: Nodata sentinel to exclude (default: read from the file).
        is_count: See :func:`resample_points_to_h3`.

    Returns:
        Polars DataFrame with `h3_col` and `value_col` -- one row per H3
        cell whose centroid sampled a valid (non-nodata) pixel.
    """
    import h3ronpy
    import h3ronpy.vector as h3v
    from shapely.geometry import box

    with rio.open(tif_path) as src:
        nodata_val = src.nodata if nodata is None else nodata
        bounds = src.bounds
        is_geographic = src.crs is not None and src.crs.is_geographic
        if not is_geographic:
            import pyproj

            to_wgs84 = pyproj.Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            minx, miny = to_wgs84.transform(bounds.left, bounds.bottom)
            maxx, maxy = to_wgs84.transform(bounds.right, bounds.top)
        else:
            to_wgs84 = None
            minx, miny, maxx, maxy = (
                bounds.left,
                bounds.bottom,
                bounds.right,
                bounds.top,
            )

        footprint = box(minx, miny, maxx, maxy)
        cells = h3v.geometry_to_cells(footprint, resolution)
        if len(cells) == 0:
            return pl.DataFrame(
                {h3_col: [], value_col: []},
                schema={h3_col: pl.Utf8, value_col: pl.Float64},
            )
        cell_strings = np.asarray(h3ronpy.cells_to_string(cells))
        coords = h3v.cells_to_coordinates(cells)
        lat_arr = np.asarray(coords.column("lat"))
        lng_arr = np.asarray(coords.column("lng"))

        if to_wgs84 is not None:
            import pyproj

            to_native = pyproj.Transformer.from_crs(
                "EPSG:4326", src.crs, always_xy=True
            )
            xs, ys = to_native.transform(lng_arr, lat_arr)
            xs, ys = np.asarray(xs), np.asarray(ys)
        else:
            xs, ys = lng_arr, lat_arr

        # Vectorized inverse-affine indexing, not `src.sample()` -- that
        # iterates one point at a time in pure Python, real live measured
        # bottleneck (97.7s for ~370K centroids on Concepcion, SLOWER than
        # the exact overlay method it's meant to replace, 2026-09-04). The
        # whole raster is read once into an array (bounded by one city's
        # extent, same cost `raster_to_h3`'s single-shot path already
        # pays) and every centroid's row/col is computed with plain numpy
        # array ops against the inverse transform -- no per-point Python
        # call at all.
        full_array = src.read(1).astype(np.float64)
        inv_transform = ~src.transform
        cols_f, rows_f = inv_transform * (xs, ys)
        cols_i = np.floor(cols_f).astype(np.int64)
        rows_i = np.floor(rows_f).astype(np.int64)
        in_bounds = (
            (cols_i >= 0) & (cols_i < src.width) & (rows_i >= 0) & (rows_i < src.height)
        )
        sampled = np.full(xs.shape, np.nan, dtype=np.float64)
        sampled[in_bounds] = full_array[rows_i[in_bounds], cols_i[in_bounds]]
        del full_array
        if nodata_val is not None:
            sampled = np.where(sampled == nodata_val, np.nan, sampled)
        valid = np.isfinite(sampled)
        if not valid.any():
            return pl.DataFrame(
                {h3_col: [], value_col: []},
                schema={h3_col: pl.Utf8, value_col: pl.Float64},
            )

        cell_strings = cell_strings[valid]
        lat_valid = lat_arr[valid]
        sampled_valid = sampled[valid]

        if not is_count:
            # Same mean-conservation rescale as `resample_points_to_h3`'s
            # `is_count=False` branch, adapted to centroid sampling: most
            # raster pixels never get sampled here (only ones containing an
            # H3 centroid do), so the sampled set's mean can meaningfully
            # differ from the TRUE mean over every valid pixel in the
            # raster -- rescale the H3 output to match that true mean.
            true_mean = _mean_valid_raster(tif_path, nodata)
            sampled_mean = float(np.mean(sampled_valid)) if sampled_valid.size else 0.0
            out_values = sampled_valid
            if sampled_mean != 0 and true_mean is not None:
                out_values = sampled_valid * (true_mean / sampled_mean)
            return pl.DataFrame({h3_col: cell_strings, value_col: out_values})

        transform = src.transform
        px_w = abs(transform.a)
        px_h = abs(transform.e)
        if is_geographic:
            lat_rad = np.radians(lat_valid)
            earth_r = 6_371_000.0
            width_m = px_w * (np.pi / 180.0) * earth_r * np.cos(lat_rad)
            height_m = px_h * (np.pi / 180.0) * earth_r
            pixel_area = np.abs(width_m * height_m)
        else:
            pixel_area = np.full(sampled_valid.shape, px_w * px_h, dtype=np.float64)

        density = sampled_valid / pixel_area
        cell_area_m2 = np.asarray(
            h3ronpy.cells_area_m2(h3ronpy.cells_parse(list(cell_strings)))
        )
        counts = density * cell_area_m2

        raster_total = _sum_valid_raster(tif_path, nodata)
        h3_total = float(counts.sum())
        if h3_total > 0:
            counts = counts * (raster_total / h3_total)

    return pl.DataFrame({h3_col: cell_strings, value_col: counts})
