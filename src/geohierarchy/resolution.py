"""Resolution of the native polygons of a source, from the 1 km settlement grid, and how to combine sources of different resolution.

The label belongs to each polygon, not to a source: one source mixes labels (Spanish municipal data is high resolution in most of the country, but a
large city needs its districts). A value that is resampled to H3 cells keeps the label of the polygon it came from, so a study can ask for *high*
resolution only (a fit on res-10 cells) or accept less.

How big a polygon is, in settlement terms: every 1 km cell of the degree-of-urbanisation grid (GHSL SMOD) whose centroid lies in the polygon counts
rural-equivalent cells by its class: water and very low density rural 0, low density rural 0.75, rural cluster 1, suburban or peri-urban 2,
semi-dense urban cluster 2.5, dense urban cluster 3, urban centre 4. The sum is the polygon's rural-equivalent cells ``E`` and ``n`` is the number of
land cells of the grid in it, whatever their weight (water is not a cell). The grid exists worldwide, so no census or footprint data are needed.

    high      a polygon below 1.5 km2 with at most 2 cells (even urban-centre cells; 0 cells is a polygon too small to hold a cell centre), or 0 < E <= 4
    medium    E <= 16 (also a polygon with more cells whose cells all weigh 0: sparsely populated land)
    low       E <= 64
    very low  more than that

In addition no polygon is better than its area allows: high needs at most 5 km2, medium at most 20 km2, low at most 100 km2 (very low above); the label is
the worse of the two classes. All weights and limits are the defaults of ``ResolutionRules``; pass your own (``rules=ResolutionRules(...)`` or
``DEFAULT_RULES.replace(...)``) to change them.

    from geohierarchy import resolution as rs
    E, n = rs.equivalent_cells(polygon_of_cell, smod_code, n_polygons)    # 1 km cells -> per polygon
    lab = rs.polygon_resolution(E, n, area_km2)                            # HIGH / MEDIUM / LOW / VERY_LOW per native polygon
    cell_lab = rs.to_cells(lab, polygon_of_cell_of_h3)                     # each H3 cell takes the label of its polygon
    vals, src, res = rs.coalesce([ine, survey], [res_ine, res_survey], target=rs.HIGH, quality=[rs.SURVEY, rs.SURVEY])   # target, fewest sources, quality
    rs.at_least(res, rs.HIGH)                                              # cells a fit with detailed sources may use
    rs.share_high(res, weights)                                            # how much of the population has high-resolution data
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Optional, Sequence

import numpy as np

VERY_LOW, LOW, MEDIUM, HIGH = 0, 1, 2, 3
NAMES = {VERY_LOW: "very low", LOW: "low", MEDIUM: "medium", HIGH: "high"}


@dataclass(frozen=True)
class ResolutionRules:
    """The weights and limits of the resolution label; the defaults are the package's rules, every one can be changed.

    Attributes:
        weights: Rural-equivalent weight of a 1 km cell by GHSL SMOD code (a code that is not listed weighs 0): 10 water and 11 very low density rural 0,
            12 low density rural 0.75, 13 rural cluster 1, 21 suburban or peri-urban 2, 22 semi-dense urban cluster 2.5, 23 dense urban cluster 3, 30 urban centre 4.
        high_max: Rural-equivalent cells at most for ``HIGH``.
        medium_max: Rural-equivalent cells at most for ``MEDIUM``.
        low_max: Rural-equivalent cells at most for ``LOW`` (more is ``VERY_LOW``).
        high_max_cells: A polygon with at most this many land cells is ``HIGH`` whatever their weights (two urban-centre cells are tolerated; none = a polygon
            too small to hold a cell centre), but only if its area is below ``small_area_km2``.
        small_area_km2: Area (km2) below which a polygon with few cells is ``HIGH``.
        high_area_km2: Largest area (km2) of a ``HIGH`` polygon.
        medium_area_km2: Largest area of a ``MEDIUM`` polygon.
        low_area_km2: Largest area of a ``LOW`` polygon (larger is ``VERY_LOW``).
    """

    weights: Mapping[int, float] = field(default_factory=lambda: {12: 0.75, 13: 1.0, 21: 2.0, 22: 2.5, 23: 3.0, 30: 4.0})
    high_max: float = 4.0
    medium_max: float = 16.0
    low_max: float = 64.0
    high_max_cells: int = 2
    small_area_km2: float = 1.5
    high_area_km2: float = 5.0
    medium_area_km2: float = 20.0
    low_area_km2: float = 100.0

    def replace(self, **kw) -> "ResolutionRules":
        """A copy with some fields changed (``rules.replace(medium_max=25, weights={...})``)."""
        return replace(self, **kw)


DEFAULT_RULES = ResolutionRules()
#: SMOD codes of land cells (every class but 10 water)
LAND_CODES = (11, 12, 13, 21, 22, 23, 30)


def cell_weights(smod, rules: ResolutionRules = DEFAULT_RULES) -> np.ndarray:
    """Rural-equivalent weight of every 1 km cell from its SMOD code (``rules.weights``; any other code weighs 0)."""
    c = np.asarray(smod, np.int64)
    out = np.zeros(c.shape)
    for k, w in rules.weights.items():
        out[c == k] = w
    return out


def equivalent_cells(polygon_of_cell, smod, n_polygons: int, rules: ResolutionRules = DEFAULT_RULES):
    """Rural-equivalent cells and number of cells of every polygon.

    Args:
        polygon_of_cell: For every 1 km cell the index of the polygon its centroid lies in (negative = in none).
        smod: GHSL SMOD code of every cell.
        n_polygons: Number of polygons.
        rules: Weights of the cell classes.

    Returns:
        ``(E, n)``: rural-equivalent cells (float) and land cells (int) per polygon; water and no-data cells are not cells.
    """
    ix = np.asarray(polygon_of_cell, np.int64)
    w = cell_weights(smod, rules)
    land = (ix >= 0) & np.isin(np.asarray(smod, np.int64), LAND_CODES)
    return np.bincount(ix[land], weights=w[land], minlength=n_polygons), np.bincount(ix[land], minlength=n_polygons).astype(np.int64)


def polygon_resolution(equivalent, n_cells=None, area_km2=None, rules: ResolutionRules = DEFAULT_RULES) -> np.ndarray:
    """Resolution label of every native polygon (rules in the module docstring).

    Args:
        equivalent: Rural-equivalent cells ``E`` of each polygon (``equivalent_cells``).
        n_cells: Number of 1 km land cells in each polygon (``None``: only the ``E`` limits apply, and E = 0 is high).
        area_km2: Area of each polygon in km2 (``None``: the few-cells rule does not check the area and the area limits are not applied).
        rules: Limits of the classes.

    Returns:
        ``int8`` array of ``VERY_LOW`` / ``LOW`` / ``MEDIUM`` / ``HIGH``.
    """
    e = np.asarray(equivalent, float)
    if n_cells is None:
        high = e <= rules.high_max
    else:   # few cells: high whatever they weigh; many cells that all weigh 0 (E = 0): medium, not high
        small = np.ones(e.shape, bool) if area_km2 is None else np.asarray(area_km2, float) < rules.small_area_km2
        high = ((np.asarray(n_cells) <= rules.high_max_cells) & small) | ((e > 0) & (e <= rules.high_max))
    lab = np.where(high, HIGH, np.where(e <= rules.medium_max, MEDIUM, np.where(e <= rules.low_max, LOW, VERY_LOW)))
    if area_km2 is not None:   # no polygon is better than its area allows
        a = np.asarray(area_km2, float)
        by_area = np.where(a <= rules.high_area_km2, HIGH, np.where(a <= rules.medium_area_km2, MEDIUM, np.where(a <= rules.low_area_km2, LOW, VERY_LOW)))
        lab = np.minimum(lab, by_area)
    return lab.astype(np.int8)


def to_cells(polygon_label, polygon_of_cell) -> np.ndarray:
    """Label of every cell: the label of the native polygon it falls in (``-1`` where the cell has no polygon).

    Args:
        polygon_label: Label of each polygon (``polygon_resolution``).
        polygon_of_cell: Index of each cell's polygon in ``polygon_label`` (negative = none).
    """
    lab = np.asarray(polygon_label, np.int8)
    ix = np.asarray(polygon_of_cell, np.int64)
    return np.where(ix >= 0, lab[np.clip(ix, 0, max(len(lab) - 1, 0))], -1).astype(np.int8)


COUNT, SURVEY, MODEL = 2, 1, 0   # quality of a source: a count (census, register) is better than a survey, a survey better than a model


def coalesce(values: Sequence, resolutions: Sequence, target=None, quality: Optional[Sequence[int]] = None, priority: Optional[Sequence[int]] = None):
    """Combine several sources of one quantity into one column (the source-free, more global column): the best source for every cell.

    The priorities, in this order:

    1. *Target resolution or better.* A source is eligible for a cell if it has a value there and its resolution is at least ``target`` (the resolution of the
       layer being built: ``HIGH`` for H3 res 9 or census sections, the label of the municipalities for a municipal layer).
    2. *Fewest sources.* Among the eligible sources a smallest set that covers every cell that can be covered is chosen (greedily: the source that covers most
       cells first), so that a national source that meets the target is used everywhere it does and local sources only where they are needed.
    3. *Best quality.* In a cell several chosen sources can serve, the one of highest ``quality`` (``COUNT`` > ``SURVEY`` > ``MODEL``); equal quality: the order of ``priority``.

    A cell no source reaches the target in takes the finest available value (then quality). Without ``target`` every cell takes its finest source.

    Args:
        values: One array per source (NaN = no value there), all of the cells' length.
        resolutions: One array (or scalar) per source with the resolution label of each cell's value in that source.
        target: Resolution wanted for each cell (array or scalar of ``VERY_LOW`` ... ``HIGH``); ``None`` = the finest source.
        quality: Quality of each source (``COUNT`` / ``SURVEY`` / ``MODEL`` or any integers, higher is better); default: all equal.
        priority: Order of the sources when everything else is equal (default: the order given, earlier first).

    Returns:
        ``(value, source, resolution)``: the combined array, the index of the source each cell's value came from (``-1`` where no source has a value) and the
        resolution of that value.
    """
    n_src = len(values)
    order = list(priority) if priority is not None else list(range(n_src))
    pos = np.empty(n_src, np.int64)
    pos[order] = np.arange(n_src)
    v = np.stack([np.asarray(x, float) for x in values])
    n = v.shape[1]
    r = np.stack([np.broadcast_to(np.asarray(x, np.int16), (n,)) for x in resolutions]).astype(np.int16)
    q = np.zeros(n_src, np.int64) if quality is None else np.asarray(quality, np.int64)
    has = np.isfinite(v)
    chosen = np.full(n, -1, np.int64)

    def best(mask, by_resolution: bool):
        """Per cell the best source among those in ``mask``: highest (resolution if asked, quality), then the priority order."""
        score = (r.astype(np.int64) * 1000 if by_resolution else 0) + q[:, None] * 10 - pos[:, None] / (n_src + 1.0)
        score = np.where(mask, score, -np.inf)
        k = score.argmax(0)
        return np.where(mask.any(0), k, -1)

    if target is None:
        chosen = best(has, True)
    else:
        t = np.broadcast_to(np.asarray(target, np.int16), (n,))
        good = has & (r >= t)
        todo = good.any(0)
        used = np.zeros(n_src, bool)
        left = todo.copy()
        while left.any():   # fewest sources: greedy cover of the cells some eligible source can serve
            cover = (good & left).sum(1)
            top = np.flatnonzero(cover == cover.max())
            s = top[np.lexsort((pos[top], -q[top]))][0]
            used[s] = True
            left &= ~good[s]
        chosen = np.where(todo, best(good & used[:, None], False), best(has, True))   # elsewhere: the finest available
    cols = np.arange(n)
    ok = chosen >= 0
    out = np.where(ok, v[np.maximum(chosen, 0), cols], np.nan)
    res = np.where(ok, r[np.maximum(chosen, 0), cols], -1).astype(np.int8)
    return out, chosen.astype(np.int64), res


def at_least(resolution, minimum: int = HIGH) -> np.ndarray:
    """Mask of the cells whose data has at least ``minimum`` resolution (e.g. the cells a fit with detailed sources may use)."""
    return np.asarray(resolution) >= minimum


def share_high(resolution, weight=None, minimum: int = HIGH) -> float:
    """Share (0-1) of the weight (cells when ``None``) that has at least ``minimum`` resolution; cells without a label (-1) count in the total."""
    r = np.asarray(resolution)
    w = np.ones(len(r)) if weight is None else np.nan_to_num(np.asarray(weight, float))
    return float(w[r >= minimum].sum() / w.sum()) if w.sum() > 0 else float("nan")
