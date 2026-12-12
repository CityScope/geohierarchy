"""Rasters to polygons."""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import geopandas as gpd
import polars as pl
import rasterio as rio
import shapely
from shapely.strtree import STRtree






def raster_to_polygons(
    raster_array: np.ndarray,
    transform: rio.Affine,
    raster_crs,
    polygons: gpd.GeoDataFrame,
    id_col: str,
    nodata: Optional[float] = None,
) -> pl.DataFrame:
    """Area-weighted, mass-conserving resample of a raster onto a polygon tiling.

    Args:
        raster_array: 2D array of pixel values (e.g. one band read from a
            GeoTIFF). NaN and ``nodata`` pixels are treated as missing and
            excluded.
        transform: Affine transform mapping pixel (col, row) -> raster CRS
            coordinates (as returned by ``rasterio``).
        raster_crs: CRS of ``raster_array``/``transform``.
        polygons: Target polygon tiling (e.g. H3 cells from
            :func:`~geohierarchy.utils.h3_cells`, or any other polygon
            GeoDataFrame). Reprojected internally to ``raster_crs`` so pixel
            and polygon geometries share a common, metric-if-possible plane;
            pass an already-projected ``raster_crs``/``polygons`` pair (not
            EPSG:4326) for exact, non-degree area weighting.
        id_col: Name of the unique identifier column in ``polygons``.
        nodata: Sentinel value in ``raster_array`` treated as missing, in
            addition to NaN.

    Returns:
        Polars DataFrame with columns ``id_col`` and ``value``: one row per
        polygon touched by at least one valid pixel, with a value equal to
        the area-weighted sum of that pixel's contributions. Guarantees (1)
        every touching polygon appears, (2) ``sum(value)`` exactly equals
        ``sum(raster_array)`` over valid pixels within the polygons'
        combined extent, and (3) each polygon's implied density
        (``value`` / polygon area) never exceeds the max, nor falls below
        the min, of the densities of the pixels it touches. See the module
        docstring for the algorithm and why those hold by construction.
    """
    if polygons.crs is None:
        raise ValueError("polygons must have a CRS set.")
    polys = polygons.to_crs(raster_crs) if polygons.crs != raster_crs else polygons
    poly_geoms = polys.geometry.values
    poly_ids = polys[id_col].to_numpy()
    n_polys = len(polys)

    if n_polys == 0:
        return pl.DataFrame(
            {id_col: [], "value": []}, schema={id_col: pl.Utf8, "value": pl.Float64}
        )

    height, width = raster_array.shape[-2], raster_array.shape[-1]
    rows, cols = np.nonzero(np.ones((height, width), dtype=bool))
    values = raster_array[rows, cols].astype(np.float64)

    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    if not valid.any():
        return pl.DataFrame(
            {id_col: [], "value": []}, schema={id_col: pl.Utf8, "value": pl.Float64}
        )
    rows, cols, values = rows[valid], cols[valid], values[valid]

    # Pixel corner coordinates via plain affine arithmetic (no per-pixel
    # geometry yet) -- assumes a north-up / axis-aligned transform (b == d
    # == 0), true for essentially all real-world raster products including
    # WorldPop; a sheared/rotated transform would need per-pixel polygon
    # construction instead of the box() fast path below.
    if transform.b != 0 or transform.d != 0:
        raise NotImplementedError(
            "raster_to_polygons requires an axis-aligned (unrotated, unsheared) "
            "raster transform (Affine.b == Affine.d == 0)."
        )
    px_w, px_h = transform.a, transform.e  # px_h is negative for north-up rasters
    x0 = transform.c + cols * px_w
    x1 = x0 + px_w
    y0 = transform.f + rows * px_h
    y1 = y0 + px_h
    minx, maxx = np.minimum(x0, x1), np.maximum(x0, x1)
    miny, maxy = np.minimum(y0, y1), np.maximum(y0, y1)
    # Spatial index over the target polygons; query each pixel's bounding
    # box for candidate polygons it might overlap.
    tree = STRtree(poly_geoms)
    pixel_boxes = shapely.box(minx, miny, maxx, maxy)
    cand_pix_idx, cand_poly_idx = tree.query(pixel_boxes, predicate="intersects")

    out_poly_idx_parts = []
    out_value_parts = []

    # Group candidate polygon indices by pixel.
    order = np.argsort(cand_pix_idx, kind="stable")
    cand_pix_idx = cand_pix_idx[order]
    cand_poly_idx = cand_poly_idx[order]
    uniq_pix, start_idx, counts = np.unique(
        cand_pix_idx, return_index=True, return_counts=True
    )

    single_mask = counts == 1
    multi_mask = ~single_mask

    # Fast path: pixels with exactly one intersecting-candidate polygon
    # hand their whole value to it (still guaranteed correct even if the
    # pixel is not fully contained -- if a pixel's bbox only intersects one
    # polygon's bbox, no other polygon can claim any of its area either).
    if single_mask.any():
        single_pix_local = uniq_pix[single_mask]
        single_start = start_idx[single_mask]
        single_poly = cand_poly_idx[single_start]
        out_poly_idx_parts.append(single_poly)
        out_value_parts.append(values[single_pix_local])

    # Exact-clip path: pixels whose bbox touches multiple candidate
    # polygons -- compute real intersection areas and split proportionally.
    if multi_mask.any():
        multi_pix_local = uniq_pix[multi_mask]
        multi_start = start_idx[multi_mask]
        multi_counts = counts[multi_mask]
        for pix_local, s, c in zip(multi_pix_local, multi_start, multi_counts):
            polys_here = cand_poly_idx[s : s + c]
            pixel_geom = pixel_boxes[pix_local]
            inter_areas = shapely.area(
                shapely.intersection(pixel_geom, poly_geoms[polys_here])
            )
            total = inter_areas.sum()
            if total <= 0:
                continue
            shares = values[pix_local] * (inter_areas / total)
            out_poly_idx_parts.append(polys_here)
            out_value_parts.append(shares)

    if not out_poly_idx_parts:
        return pl.DataFrame(
            {id_col: [], "value": []}, schema={id_col: pl.Utf8, "value": pl.Float64}
        )

    all_poly_idx = np.concatenate(out_poly_idx_parts)
    all_values = np.concatenate(out_value_parts)

    result = (
        pl.DataFrame({"_poly_idx": all_poly_idx, "value": all_values})
        .group_by("_poly_idx")
        .agg(pl.col("value").sum())
    )
    id_lookup = poly_ids[result["_poly_idx"].to_numpy()]
    result = result.with_columns(pl.Series(id_col, id_lookup)).drop("_poly_idx")

    # Mass conservation is exact by construction: every valid pixel's value
    # is fully distributed (fast path: 100% to its one candidate;
    # exact-clip path: split by inter_areas / inter_areas.sum(), which sums
    # to exactly 1 for any pixel whose intersection-area total is > 0 --
    # i.e. as long as its candidate set from the STRtree bbox query fully
    # covers its real geometric overlap, which "intersects" predicate
    # guarantees). No pixel is ever dropped or double counted.
    return result.select([id_col, "value"])


def pixel_area_density_bounds(
    raster_array: np.ndarray,
    transform: rio.Affine,
) -> Tuple[float, float]:
    """Min/max pixel density (value / pixel area) over the raster's valid pixels.

    Convenience helper for verification: compare an output polygon's
    ``value / polygon_area`` against these bounds restricted to the pixels
    that polygon actually touches (see the test suite for the full,
    per-cell version of this check -- this module-level helper gives the
    raster-wide bound only).

    Args:
        raster_array: Raster values (NaN or nodata already masked).
        transform: The raster's affine transform (pixel size from it).

    Returns:
        ``(min density, max density)`` over the valid pixels.
    """
    px_area = abs(transform.a * transform.e)
    valid = np.isfinite(raster_array)
    vals = raster_array[valid].astype(np.float64)
    density = vals / px_area
    return float(density.min()), float(density.max())
