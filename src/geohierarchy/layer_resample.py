"""Resample values between two levels of any kind (polygons, H3 cells, raster pixels) without making polygons.

Every unit is placed by its **centre**: a fine unit belongs to the coarse unit that holds its centre (never to two). That is the same rule
:mod:`geohierarchy.connections` measures with, so a complete connection means these functions lose nothing. All steps are vectorised
(an index lookup per kind of layer, then ``numpy.bincount``), so rasters of millions of pixels and H3 sets of any resolution are cheap.

    from geohierarchy import layer_resample as lr
    pop_cells = lr.split(pop_county, county_layer, cell_layer, weights=built_area)     # counts: shared in proportion to the weights
    mean_county = lr.aggregate(cell_values, cell_layer, county_layer, how="mean", weights=pop)
    holder = lr.assign(raster_layer, polygon_layer)                                    # index of the polygon of every pixel (-1: none)

Layers are those of :func:`geohierarchy.connections.detect_layer`; a unit order is the layer's own (rasters: row by row).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from geohierarchy import connections as cn


def assign(fine: cn.Layer, coarse: cn.Layer) -> np.ndarray:
    """The coarse unit that holds the centre of each fine unit.

    Args:
        fine: Layer whose units are placed.
        coarse: Layer that holds them.

    Returns:
        Integer array, one entry per fine unit: index of the coarse unit, ``-1`` where none holds it.
    """
    crs = cn._crs_of(coarse)
    x, y, _ = cn._units(fine, crs)
    return cn._locate(coarse, x, y, crs)


def aggregate(values: np.ndarray, fine: cn.Layer, coarse: cn.Layer, how: str = "sum", weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Fine values to the coarse layer.

    Args:
        values: One value per fine unit.
        fine: The fine layer.
        coarse: The coarse layer.
        how: ``"sum"`` (counts) or ``"mean"`` (weighted mean; unweighted when ``weights`` is None).
        weights: One weight per fine unit for the mean.

    Returns:
        One value per coarse unit; ``NaN`` where no fine centre falls (``0`` for a sum with none).
    """
    v = np.asarray(values, float)
    n = len(cn._unit_area(coarse))
    at = assign(fine, coarse)
    ok = (at >= 0) & np.isfinite(v)
    if how == "sum":
        return np.bincount(at[ok], weights=v[ok], minlength=n)
    if how != "mean":
        raise ValueError("how is 'sum' or 'mean'")
    w = np.ones_like(v) if weights is None else np.asarray(weights, float)
    ok &= np.isfinite(w)
    tot = np.bincount(at[ok], weights=w[ok], minlength=n)
    num = np.bincount(at[ok], weights=(v * w)[ok], minlength=n)
    return np.where(tot > 0, num / np.where(tot > 0, tot, 1), np.nan)


def split(values: np.ndarray, coarse: cn.Layer, fine: cn.Layer, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Coarse counts shared among the fine units whose centres they hold, in proportion to ``weights``.

    The total of each coarse unit is kept: its fine units add up to it. A coarse unit that holds no fine centre is lost (see :func:`lost`).

    Args:
        values: One count per coarse unit.
        coarse: The coarse layer.
        fine: The fine layer.
        weights: One weight per fine unit (built area...); None or all-zero inside a coarse unit shares it equally.

    Returns:
        One value per fine unit (``0`` where no coarse unit holds it).
    """
    v = np.asarray(values, float)
    at = assign(fine, coarse)
    w = np.ones(len(at)) if weights is None else np.nan_to_num(np.asarray(weights, float))
    ok = at >= 0
    tot = np.bincount(at[ok], weights=w[ok], minlength=len(v))
    cnt = np.bincount(at[ok], minlength=len(v))
    out = np.zeros(len(at))
    a = at[ok]
    share = np.where(tot[a] > 0, w[ok] / np.where(tot[a] > 0, tot[a], 1), 1.0 / np.maximum(cnt[a], 1))
    out[ok] = v[a] * share
    return out


def lost(values: np.ndarray, coarse: cn.Layer, fine: cn.Layer) -> float:
    """The share of the total that :func:`split` cannot place (coarse units that hold no fine centre).

    Args:
        values: One count per coarse unit.
        coarse: The coarse layer.
        fine: The fine layer.

    Returns:
        A number from 0 to 1.
    """
    v = np.nan_to_num(np.asarray(values, float))
    held = np.bincount(assign(fine, coarse)[assign(fine, coarse) >= 0], minlength=len(v)) > 0
    return float(v[~held].sum() / v.sum()) if v.sum() else 0.0
