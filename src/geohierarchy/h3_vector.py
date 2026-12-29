"""H3 cells as numbers, whole columns at once: the conversions that are slow as a Python loop over the ``h3`` package.

    ids = cell_ids(df["h3_cell"])          # uint64, from text (polars / pandas / numpy / list)
    text = cell_text(ids)                  # and back
    lat, lon = cell_centres(ids)
    up = parents(ids, 8)
    i, j = disk_pairs(np.unique(up), 2)    # who is within 2 steps of whom
"""
from __future__ import annotations

from typing import Sequence, Tuple

import h3ronpy
import h3ronpy.vector as hv
import numpy as np
import polars as pl


def cell_ids(cells: Sequence[str]) -> np.ndarray:
    """The cells' numbers (uint64) from their text ids; numbers are returned as they are."""
    a = cells.to_numpy() if hasattr(cells, "to_numpy") else np.asarray(cells)
    if a.dtype.kind in "ui":
        return a.astype(np.uint64)
    s = cells if isinstance(cells, pl.Series) else pl.Series(a.astype(object).tolist() if len(a) else [], dtype=pl.String)
    return s.cast(pl.String).str.to_integer(base=16, dtype=pl.UInt64).to_numpy().copy()


def cell_text(ids: np.ndarray) -> np.ndarray:
    """The cells' text ids from their numbers."""
    return np.asarray(h3ronpy.cells_to_string(np.asarray(ids, np.uint64)).to_pylist(), dtype=str)


def cell_centres(ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``(lat, lon)`` of the centres of the cells (numbers)."""
    r = hv.cells_to_coordinates(np.asarray(ids, np.uint64))
    return np.asarray(r.column("lat")).copy(), np.asarray(r.column("lng")).copy()


def cell_areas(ids: np.ndarray) -> np.ndarray:
    """The cells' areas (km2)."""
    return np.asarray(h3ronpy.cells_area_km2(np.asarray(ids, np.uint64))).copy()


def parents(ids: np.ndarray, resolution: int) -> np.ndarray:
    """The cells' parents at a coarser resolution (numbers)."""
    r = np.uint64(resolution)
    ids = np.asarray(ids, np.uint64)
    return (ids & ~(np.uint64(0xF) << np.uint64(52))) | (r << np.uint64(52)) | ((np.uint64(1) << np.uint64((15 - resolution) * 3)) - np.uint64(1))


def disk_pairs(cells: np.ndarray, k: int, block: int = 20_000) -> Tuple[np.ndarray, np.ndarray]:
    """Index pairs ``(i, j)`` into ``cells`` (sorted unique numbers): cell ``j`` lies within ``k`` steps of cell ``i``, itself included; ordered by ``i``."""
    cells, out = np.asarray(cells, np.uint64), []
    for a in range(0, len(cells), block):
        t = pl.DataFrame({"i": np.arange(a, min(a + block, len(cells)), dtype=np.int32), "c": pl.Series(h3ronpy.grid_disk(cells[a:a + block], k))}).explode("c", empty_as_null=False)
        near = t["c"].cast(pl.UInt64).to_numpy()
        at = np.minimum(np.searchsorted(cells, near), len(cells) - 1)
        ok = cells[at] == near
        out.append((t["i"].to_numpy()[ok], at[ok].astype(np.int32)))
    if not out:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    return tuple(np.concatenate(x) for x in zip(*out))


def parent_rows(cells: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The position in ``cells`` of the hexagon every id lies in, -1 for none.

    Args:
        cells: H3 ids as text, all of one resolution.
        ids: H3 ids as integers (uint64) of any resolution; those coarser than ``cells`` lie in none.
    """
    if not len(cells):
        return np.full(len(ids), -1)
    ids = np.asarray(ids, np.uint64)
    cells = np.array([int(x, 16) for x in cells], dtype=np.uint64)
    r = int((int(cells[0]) >> 52) & 15)
    par = (ids & ~np.uint64(15 << 52)) | np.uint64(r << 52) | np.uint64((1 << (3 * (15 - r))) - 1)
    order = np.argsort(cells)
    p = np.searchsorted(cells[order], par)
    p[p >= len(cells)] = 0
    return np.where((cells[order][p] == par) & (((ids >> np.uint64(52)) & np.uint64(15)).astype(int) >= r), order[p], -1)
