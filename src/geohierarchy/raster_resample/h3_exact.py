"""Rasters to H3 cells by exact pixel overlap, whole or in tiles."""
from __future__ import annotations
from typing import Any

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable, Iterator, List, Optional
import numpy as np
import geopandas as gpd
import polars as pl
import rasterio as rio
import shapely

from .polygons import (
    raster_to_polygons,
)




def raster_to_h3(
    raster_array: np.ndarray,
    transform: rio.Affine,
    raster_crs: Any,
    resolution: int,
    value_col: str = "value",
    h3_col: str = "h3_cell",
    nodata: Optional[float] = None,
) -> pl.DataFrame:
    """Convenience wrapper: area-weighted, mass-conserving raster -> H3 grid resample.

    Builds an H3 cell grid covering the raster's own extent at ``resolution``
    (via :func:`~geohierarchy.utils.h3_cells`) and delegates to
    :func:`raster_to_polygons`. This is the generic primitive
    ``pycensus``'s WorldPop loader applies with WorldPop-specific knowledge
    (nodata handling, AOI cropping, CRS choice) layered on top -- see
    ``pycensus.demography.population.worldwide.worldpop.loader``.

    Args:
        raster_array: 2D array of pixel values.
        transform: Affine transform for ``raster_array``.
        raster_crs: CRS of ``raster_array``.
        resolution: H3 resolution for the output grid.
        value_col: Name to give the output value column.
        h3_col: Name to give the output H3 cell-id column.
        nodata: Sentinel value in ``raster_array`` treated as missing, in
            addition to NaN.

    Returns:
        Polars DataFrame with ``h3_col`` and ``value_col`` -- one row per
        H3 cell touched by at least one valid pixel.
    """
    from ..utils import h3_cells

    height, width = raster_array.shape[-2], raster_array.shape[-1]
    corners_x = [0, width, width, 0]
    corners_y = [0, 0, height, height]
    xs, ys = rio.transform.xy(transform, corners_y, corners_x, offset="ul")
    raster_extent = shapely.box(min(xs), min(ys), max(xs), max(ys))
    # `h3_cells` (via h3ronpy's `geometry_to_cells`) uses centroid-containment by
    # default, which can leave a thin rim of hexagons whose centroid falls just
    # outside the raster's exact rectangular extent -- even though those cells
    # still geometrically overlap edge pixels -- ungenerated, silently dropping
    # coverage right where boundary-crossing pixels most need a target cell.
    # Buffering the extent by one H3 cell's approximate "radius" before building
    # the grid guarantees every cell that could possibly intersect a raster pixel
    # is included; `raster_to_polygons` itself only ever assigns mass to cells
    # with real intersection area, so the buffer cannot manufacture spurious mass.
    import h3

    cell_radius_deg = h3.average_hexagon_edge_length(resolution, unit="km") * 2 / 111.0
    bounds_gdf = gpd.GeoDataFrame(geometry=[raster_extent], crs=raster_crs).to_crs(4326)
    buffered = bounds_gdf.geometry.iloc[0].buffer(cell_radius_deg)
    bounds_gdf = gpd.GeoDataFrame(geometry=[buffered], crs=4326)
    cells = h3_cells(bounds_gdf, resolution)
    result = raster_to_polygons(
        raster_array, transform, raster_crs, cells, id_col="h3", nodata=nodata
    )
    return result.rename({"h3": h3_col, "value": value_col})


def _raster_to_h3_tile_worker(
    tif_path: str,
    tile_id: str,
    resolution: int,
    value_col: str,
    h3_col: str,
    nodata: Optional[float],
) -> pl.DataFrame:
    """One tile's worth of work for :func:`raster_to_h3_tiled` -- runs in its own process.

    Takes only `tile_id` and expands its `resolution` children here, so the
    coordinating process holds O(tiles) ids, not O(cells) (large areas ran out
    of memory otherwise). Reads only this tile's raster window.

    Runs `raster_to_polygons` over the owned children plus a halo ring of
    neighbours, then drops the halo rows: a pixel on a tile boundary needs both
    cells present to be split correctly. The neighbouring tile computes the same
    split, so each cell is produced once with its correct share.

    Module-level so `ProcessPoolExecutor` can pickle it.
    """
    import h3

    from ..utils import h3_cells_from_ids

    # h3 rejects the numpy.str_ that arrives through spawn pickling.
    owned_ids = set(h3.cell_to_children(str(tile_id), resolution))
    if not owned_ids:
        return pl.DataFrame(
            {h3_col: [], value_col: []}, schema={h3_col: pl.Utf8, value_col: pl.Float64}
        )
    halo_ids: set = set()
    for cell in owned_ids:
        for neighbor in h3.grid_disk(cell, 1):
            if neighbor not in owned_ids:
                halo_ids.add(neighbor)
    all_ids = list(owned_ids | halo_ids)
    cells = h3_cells_from_ids(all_ids)
    if len(cells) == 0:
        return pl.DataFrame(
            {h3_col: [], value_col: []}, schema={h3_col: pl.Utf8, value_col: pl.Float64}
        )

    with rio.open(tif_path) as src:
        bounds_raster_crs = cells.to_crs(src.crs).total_bounds
        window = rio.windows.from_bounds(*bounds_raster_crs, transform=src.transform)
        window = window.round_lengths().round_offsets()
        # Clip to the raster's own extent -- a tile's buffered bounds
        # (owned cells plus halo) can extend past the raster edge for
        # AOI-boundary tiles, and a halo-only cell can fall entirely
        # outside the raster (no intersection at all -- `Window.intersection`
        # raises rather than returning empty in that case).
        full = rio.windows.Window(0, 0, src.width, src.height)
        if window.width <= 0 or window.height <= 0:
            window = None
        else:
            try:
                window = window.intersection(full)
            except rio.errors.WindowError:
                window = None
        if window is None or window.width <= 0 or window.height <= 0:
            return pl.DataFrame(
                {h3_col: [], value_col: []},
                schema={h3_col: pl.Utf8, value_col: pl.Float64},
            )
        array = src.read(1, window=window).astype("float64")
        window_transform = rio.windows.transform(window, src.transform)
        raster_crs = src.crs

    result = raster_to_polygons(
        array, window_transform, raster_crs, cells, id_col="h3", nodata=nodata
    )
    result = result.filter(pl.col("h3").is_in(list(owned_ids)))
    return result.rename({"h3": h3_col, "value": value_col})


def raster_to_h3_tiled(
    tif_path: str,
    resolution: int,
    value_col: str = "value",
    h3_col: str = "h3_cell",
    nodata: Optional[float] = None,
    tile_resolution: int = 5,
    max_workers: Optional[int] = None,
) -> pl.DataFrame:
    """:func:`raster_to_h3` processed tile by tile (optionally in parallel) to bound memory; same values.

    The cells are partitioned by their ancestor at ``tile_resolution``; each tile also sees
    a ring of neighbour cells so pixels on tile borders are split, not counted twice.

    Args:
        tif_path: Source GeoTIFF.
        resolution: Target H3 resolution.
        value_col: Output value column.
        h3_col: Output cell-id column.
        nodata: Missing-value sentinel; default the file's.
        tile_resolution: Resolution of the tiles; must be coarser than ``resolution``.
        max_workers: Processes (default CPU count); 1 runs serially.

    Returns:
        DataFrame [h3_col, value_col], one row per cell touched by a valid pixel.

    Raises:
        ValueError: If ``resolution <= tile_resolution``.
    """
    if resolution <= tile_resolution:
        raise ValueError(
            f"resolution ({resolution}) must be finer (numerically greater) than "
            f"tile_resolution ({tile_resolution})."
        )

    with rio.open(tif_path) as src:
        height, width = src.height, src.width
        transform = src.transform
        raster_crs = src.crs
        if nodata is None:
            nodata = src.nodata

    tile_ids = _tiles_of_raster(height, width, transform, raster_crs, tile_resolution)
    empty = pl.DataFrame(
        {h3_col: [], value_col: []}, schema={h3_col: pl.Utf8, value_col: pl.Float64}
    )
    if not tile_ids:
        return empty

    args = (resolution, value_col, h3_col, nodata)
    workers = max_workers if max_workers is not None else os.cpu_count()
    accumulated = _merge_in_batches(_tile_results(tif_path, tile_ids, args, workers))
    return empty if accumulated is None else accumulated


def _tiles_of_raster(height: int, width: int, transform: rio.Affine, raster_crs: object, tile_resolution: int) -> List[str]:
    """Ids of the ``tile_resolution`` cells covering the raster."""
    import h3

    from ..utils import h3_cells

    corners_x = [0, width, width, 0]
    corners_y = [0, 0, height, height]
    xs, ys = rio.transform.xy(transform, corners_y, corners_x, offset="ul")
    raster_extent = shapely.box(min(xs), min(ys), max(xs), max(ys))
    # Buffer by the tile cell's radius (not the fine one): tiles are found by centroid containment.
    tile_radius_deg = (
        h3.average_hexagon_edge_length(tile_resolution, unit="km") * 2 / 111.0
    )
    bounds_gdf = gpd.GeoDataFrame(geometry=[raster_extent], crs=raster_crs).to_crs(4326)
    buffered = bounds_gdf.geometry.iloc[0].buffer(tile_radius_deg)

    tile_cells_gdf = h3_cells(
        gpd.GeoDataFrame(geometry=[buffered], crs=4326), tile_resolution
    )
    return tile_cells_gdf["h3"].tolist()


def _tile_results(tif_path: str, tile_ids: List[str], args: tuple, workers: Optional[int]) -> Iterator[pl.DataFrame]:
    """Yield each tile's result in order, from a process pool when ``workers > 1``."""
    if workers and workers > 1 and len(tile_ids) > 1:
        # "spawn": forking with GDAL or test-runner threads active can deadlock.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [
                pool.submit(_raster_to_h3_tile_worker, tif_path, t, *args)
                for t in tile_ids
            ]
            for fut in futures:
                yield fut.result()
    else:
        for t in tile_ids:
            yield _raster_to_h3_tile_worker(tif_path, t, *args)


# Partial results are merged as they arrive: holding thousands of tile frames
# until one final concat runs out of memory on large areas.
def _merge_in_batches(results: Iterable[pl.DataFrame], merge_every: int = 50) -> Optional[pl.DataFrame]:
    """Concatenate non-empty results every ``merge_every`` so few unmerged frames coexist."""
    accumulated: Optional[pl.DataFrame] = None
    pending: List[pl.DataFrame] = []

    def _flush() -> None:
        nonlocal accumulated, pending
        parts = [p for p in pending if p.height > 0]
        pending = []
        if not parts:
            return
        accumulated = (
            pl.concat([accumulated, *parts])
            if accumulated is not None
            else pl.concat(parts)
        )

    for i, result in enumerate(results):
        pending.append(result)
        if (i + 1) % merge_every == 0:
            _flush()
    _flush()
    return accumulated
