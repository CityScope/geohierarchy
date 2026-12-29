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
    raster_crs: object,
    polygons: gpd.GeoDataFrame,
    id_col: str,
    nodata: Optional[float] = None,
) -> pl.DataFrame:
    """Split each pixel's value among the polygons it overlaps, by overlap area (total preserved).

    A pixel whose box meets one candidate only gives it its whole value.

    Args:
        raster_array: 2D pixel values; NaN and ``nodata`` are ignored.
        transform: Axis-aligned affine transform of the raster.
        raster_crs: CRS of the raster; polygons are reprojected to it.
        polygons: Target polygon tiling.
        id_col: Unique id column of ``polygons``.
        nodata: Missing-value sentinel.

    Returns:
        DataFrame [id_col, value] of polygons touching a valid pixel.

    Raises:
        ValueError: If ``polygons`` has no CRS.
        NotImplementedError: If the transform is rotated or sheared.
    """
    if polygons.crs is None:
        raise ValueError("polygons must have a CRS set.")
    polys = polygons.to_crs(raster_crs) if polygons.crs != raster_crs else polygons
    poly_geoms = polys.geometry.values
    poly_ids = polys[id_col].to_numpy()

    empty = pl.DataFrame(
        {id_col: [], "value": []}, schema={id_col: pl.Utf8, "value": pl.Float64}
    )
    if len(polys) == 0:
        return empty

    height, width = raster_array.shape[-2], raster_array.shape[-1]
    rows, cols = np.nonzero(np.ones((height, width), dtype=bool))
    values = raster_array[rows, cols].astype(np.float64)

    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    if not valid.any():
        return empty
    rows, cols, values = rows[valid], cols[valid], values[valid]

    pixel_boxes = _pixel_boxes(transform, rows, cols)
    out_poly_idx_parts, out_value_parts = _split_pixels(pixel_boxes, values, poly_geoms)

    if not out_poly_idx_parts:
        return empty

    all_poly_idx = np.concatenate(out_poly_idx_parts)
    all_values = np.concatenate(out_value_parts)

    result = (
        pl.DataFrame({"_poly_idx": all_poly_idx, "value": all_values})
        .group_by("_poly_idx")
        .agg(pl.col("value").sum())
    )
    id_lookup = poly_ids[result["_poly_idx"].to_numpy()]
    result = result.with_columns(pl.Series(id_col, id_lookup)).drop("_poly_idx")
    return result.select([id_col, "value"])


# Assumes an axis-aligned (north-up, unsheared) transform, as usual raster products have.
def _pixel_boxes(transform: rio.Affine, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Box polygon of each pixel, for an unrotated transform."""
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
    return shapely.box(minx, miny, maxx, maxy)


def _split_pixels(pixel_boxes: np.ndarray, values: np.ndarray, poly_geoms: np.ndarray) -> Tuple[list, list]:
    """Parts of (polygon index, value share) over all pixels."""
    # A pixel with one candidate polygon goes to it whole; others are split by
    # intersection area. Every value is distributed once, so mass is conserved.
    tree = STRtree(poly_geoms)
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

    if single_mask.any():
        out_poly_idx_parts.append(cand_poly_idx[start_idx[single_mask]])
        out_value_parts.append(values[uniq_pix[single_mask]])

    if multi_mask.any():
        for pix_local, s, c in zip(uniq_pix[multi_mask], start_idx[multi_mask], counts[multi_mask]):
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

    return out_poly_idx_parts, out_value_parts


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
