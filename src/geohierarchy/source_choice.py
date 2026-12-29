"""Which level a column should be resampled from, when more than one level holds it.

Order of the rules for a column ``c`` that must be filled at ``target``:

0. A level that already has ``c`` is never overwritten: if ``c`` is there (native or filled), the answer is ``[target]``.
1. A **native** download of ``c`` at the target level is used as it is.
2. **High to low resolution**: levels finer than the target (their units are smaller) come before coarser ones (finer sources aggregate; coarser ones must be split).
3. **Complete connection**: a source whose polygons add up to the target's (:meth:`GeoHierarchy.connection`, ``complete``) comes before one that does not.
4. **Least uncovered**: the source that leaves the smallest share of the target's area (inside the AOI) without data (:meth:`GeoHierarchy.uncovered`).

    from geohierarchy.source_choice import rank_sources
    rank_sources(h, "population", "section", aoi)       # ['block', 'district', 'municipality']

Only levels whose column is native are candidates: a filled level already carries the value of its own source. The measures work on polygons, H3 cells and rasters.
"""
from __future__ import annotations
from typing import TYPE_CHECKING

from typing import Optional

import geopandas as gpd
import numpy as np

from geohierarchy import connections as _cn

if TYPE_CHECKING:
    from .core import GeoHierarchy


def _unit_size(h, level: str) -> float:
    """Median area of the units of a level (square metres)."""
    a = _cn._unit_area(h.layer(level))
    return float(np.median(a)) if len(a) else float("inf")


def rank_sources(h: GeoHierarchy, column: str, target: str, aoi: Optional[gpd.GeoDataFrame] = None) -> list[str]:
    """Levels to resample ``column`` from for ``target``, best first.

    Args:
        h: A ``GeoHierarchy``.
        column: Column name.
        target: Level to fill.
        aoi: Area of interest for the connection and coverage measures (None: the target's extent).

    Returns:
        ``[target]`` when the column is already there or native there; otherwise the native levels of the column ordered by rules 2 to 4 (empty if it has none).
    """
    info = h.columns.get(column)
    if info is None:
        return []
    if target in info["levels"] or target in info["native_levels"]:
        return [target]
    size_t = _unit_size(h, target)
    keyed = []
    for src in sorted(info["native_levels"]):
        finer = _unit_size(h, src) <= size_t
        fine, coarse = (src, target) if finer else (target, src)
        complete = bool(h.connection(fine, coarse, aoi)["complete"])
        keyed.append(((0 if finer else 1, 0 if complete else 1, h.uncovered(target, src, aoi), abs(np.log(_unit_size(h, src) / size_t))), src))
    return [s for _, s in sorted(keyed)]
