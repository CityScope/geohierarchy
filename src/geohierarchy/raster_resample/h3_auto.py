"""Choosing the raster to H3 method from the raster and the resolution."""
from __future__ import annotations

from typing import Optional
import numpy as np
import polars as pl
import rasterio as rio

from .h3_centroid import (
    raster_to_h3_by_centroid,
)
from .h3_nearest import (
    raster_to_h3_nearest,
)




def raster_to_h3_auto(
    tif_path: str,
    resolution: int,
    value_col: str = "value",
    h3_col: str = "h3_cell",
    nodata: Optional[float] = None,
    is_count: bool = True,
    row_chunk: int = 4096,
) -> pl.DataFrame:
    """Fast raster -> H3 resample, auto-picking the right direction for the resolution.

    2026-09-04, explicit user spec: "if the issue is that h3 cells are too
    small then better assign to each h3 cell the value of the raster at the
    h3 cell centroid and use the other method if the h3 res is higher than
    the raster size (use h3 cell diameter and pixel side)." Compares each
    H3 cell's real diameter at `resolution` (`h3.average_hexagon_edge_length
    * 2`) against the raster's own pixel side length (in real meters,
    geodesic-approximated for a degree CRS):

    - H3 cell diameter >= pixel side (the common case for a coarse-ish H3
      resolution over a fine raster, e.g. WorldPop 100m pixels onto H3 res
      9 or coarser, ~252 km^2+ per cell): :func:`raster_to_h3_nearest`
      (aggregate pixel centers per cell, mean density) -- every cell gets
      many pixels, a real local average.
    - H3 cell diameter < pixel side (H3 finer than the raster, e.g.
      WorldPop's 100m pixels onto this study's native H3 res 11, ~29m
      edge/58m diameter cells): :func:`raster_to_h3_by_centroid` (sample
      the raster directly at each cell's centroid) -- aggregation would
      leave most cells with zero assigned pixels in this regime (verified
      live: WorldPop res-11 aggregation covered only ~22% of the cells the
      exact area-weighted method covers), while centroid-sampling gives
      every cell within the raster's extent a value.

    Both branches are mass-conserving via the same global rescale (see
    each function's own docstring) -- `sum(output value)` matches the
    raster's real total either way when `is_count=True`.

    Args:
        tif_path: Path to a single-band GeoTIFF.
        resolution: Target H3 resolution.
        value_col: Output value column name.
        h3_col: Output H3 cell-id column name.
        nodata: Nodata sentinel to exclude (default: read from the file).
        is_count: See :func:`resample_points_to_h3`.
        row_chunk: Rows per read window, only used by the aggregation branch.

    Returns:
        Polars DataFrame with `h3_col` and `value_col`.
    """
    import h3

    with rio.open(tif_path) as src:
        transform = src.transform
        is_geographic = src.crs is not None and src.crs.is_geographic
        bounds = src.bounds
        px_w_native = abs(transform.a)
        px_h_native = abs(transform.e)
        if is_geographic:
            center_lat = (bounds.top + bounds.bottom) / 2.0
            earth_r = 6_371_000.0
            px_w_m = (
                px_w_native * (np.pi / 180.0) * earth_r * np.cos(np.radians(center_lat))
            )
            px_h_m = px_h_native * (np.pi / 180.0) * earth_r
        else:
            px_w_m, px_h_m = px_w_native, px_h_native
        pixel_side_m = (abs(px_w_m) + abs(px_h_m)) / 2.0

    h3_diameter_m = h3.average_hexagon_edge_length(resolution, unit="m") * 2.0

    if h3_diameter_m < pixel_side_m:
        return raster_to_h3_by_centroid(
            tif_path, resolution, value_col, h3_col, nodata, is_count
        )
    return raster_to_h3_nearest(
        tif_path, resolution, value_col, h3_col, nodata, is_count, row_chunk
    )
