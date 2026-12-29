"""Buffers as convolutions over H3 cells: sums around every cell and the cells near others, without geometry.

    near = dilate(built, 200)                                     # every cell within 200 m of a built one
    people = disk_sum(cells, population, radius_m=1000)           # people within 1 km of every cell
    level = disk_sum(cells, population * los, 5000) / disk_sum(cells, population, 5000)

Cells are numbers (uint64, :func:`geohierarchy.h3_vector.cell_ids`). Distances are those between cell centres.
"""
from __future__ import annotations

from typing import Optional, Tuple

import h3
import h3ronpy
import numpy as np
from scipy import fft
from scipy.spatial import cKDTree

from .h3_vector import cell_areas, cell_centres, disk_pairs, parents
from .sphere import sphere_xyz

TILE = 1024         # hexagons across a tile, at least


def spacing(cells: np.ndarray) -> float:
    """Mean distance (m) between the centres of neighbouring cells, from up to 1000 of the ``cells``."""
    cells = np.asarray(cells, np.uint64)
    some = cells[np.unique(np.linspace(0, len(cells) - 1, min(1000, len(cells))).astype(int))]
    return float(np.sqrt(cell_areas(some).mean() * 1e6 * 2 / np.sqrt(3)))


def dilate(cells: np.ndarray, radius_m: float) -> np.ndarray:
    """The cells whose centre lies within ``radius_m`` of the centre of one of ``cells``, rounded to whole steps, themselves included.

    Args:
        cells: Cell numbers of one resolution.
        radius_m: Radius (m), measured in steps of the grid: a hexagon, not a circle.

    Returns:
        Sorted unique cell numbers.
    """
    out = edge = np.unique(np.asarray(cells, np.uint64))
    for _ in range(int(round(radius_m / spacing(out))) if len(out) else 0):
        near = np.unique(np.asarray(h3ronpy.grid_disk(edge, 1, flatten=True)).astype(np.uint64))
        edge = np.setdiff1d(near, out, assume_unique=True)
        out = np.union1d(out, edge)
    return out


def _kernel(k: int, radius_steps: Optional[float]) -> np.ndarray:
    i, j = np.mgrid[-k:k + 1, -k:k + 1]
    if radius_steps is None:
        return (np.abs(i - j) <= k).astype(np.float32)
    return (i * i + j * j - i * j <= radius_steps ** 2 + 1e-9).astype(np.float32)


def _tile_sums(ij: Tuple[np.ndarray, np.ndarray], core: np.ndarray, values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Sums of the columns of ``values`` around the ``core`` cells of one tile, by FFT over its hexagon coordinates."""
    k = len(kernel) // 2
    i0, j0 = (x[core].min() - k for x in ij)
    n = [int(x[core].max() - o) + k + 1 for x, o in zip(ij, (i0, j0))]
    i, j = ij[0] - i0, ij[1] - j0
    use = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1])
    size = [fft.next_fast_len(m + 2 * k, real=True) for m in n]
    K, out = fft.rfft2(kernel.astype(float), size, workers=-1), []
    for v in values.T:
        G = np.zeros(size)
        G[i[use], j[use]] = v[use]
        out.append(fft.irfft2(fft.rfft2(G, workers=-1) * K, size, workers=-1)[i[core] + k, j[core] + k])
    return np.column_stack(out)


def _pair_sums(cells: np.ndarray, core: np.ndarray, values: np.ndarray, k: int, radius_m: Optional[float]) -> np.ndarray:
    """The same without hexagon coordinates, for the tiles near one of the 12 pentagons."""
    if radius_m is None:
        i, j = disk_pairs(cells, k)
        return np.column_stack([np.bincount(i, v[j], len(cells)) for v in values.T])[core]
    xyz = sphere_xyz(*cell_centres(cells))
    near = cKDTree(xyz).query_ball_point(xyz[core], radius_m, workers=-1)
    return np.array([values[n].sum(0) for n in near])


def disk_sum(cells: np.ndarray, values: np.ndarray, radius_m: Optional[float] = None, k: Optional[int] = None) -> np.ndarray:
    """Sum of ``values`` over the cells around every cell, itself included.

    Args:
        cells: Unique cell numbers of one resolution; cells left out count as 0.
        values: One value per cell, or one row per cell and one column per quantity; not a number counts as 0.
        radius_m: Radius (m) of a circle; or
        k: Steps of the grid (a hexagon).

    Returns:
        The sums, in the shape of ``values``.

    Raises:
        ValueError: Not exactly one of ``radius_m`` and ``k`` is given, or ``cells`` repeat.
    """
    if (radius_m is None) == (k is None):
        raise ValueError("give radius_m or k")
    cells, v = np.asarray(cells, np.uint64), np.nan_to_num(np.asarray(values, float))
    shape, v = v.shape, v.reshape(len(cells), -1)
    if not len(cells):
        return v.reshape(shape)
    order = np.argsort(cells)
    cells, v, out = cells[order], v[order], np.zeros_like(v)
    if (cells[1:] == cells[:-1]).any():
        raise ValueError("cells repeat")
    resolution = int(cells[0] >> np.uint64(52)) & 15
    reach = k if radius_m is None else int(np.ceil(1.3 * radius_m / spacing(cells))) + 1
    up = max(0, resolution - int(np.ceil(np.log(max(TILE, 4 * reach)) / np.log(np.sqrt(7)))))
    tile = parents(cells, up)
    tiles = np.unique(tile)
    ring = int((reach / np.sqrt(7) ** (resolution - up) + 1.25) / 0.866) + 1
    for t in tiles:
        around = np.unique(np.asarray(h3ronpy.grid_disk(np.array([t], np.uint64), ring, flatten=True)).astype(np.uint64))
        rows = np.flatnonzero(np.isin(tile, around)) if len(tiles) > 1 else np.arange(len(cells))
        c = cells[rows]
        core = np.flatnonzero(tile[rows] == t)
        five = any(h3.is_pentagon(h3.int_to_str(int(a))) for a in around)
        if five:
            out[rows[core]] = _pair_sums(c, core, v[rows], reach, radius_m)
            continue
        at = h3ronpy.cells_to_localij(c, int(c[core[len(core) // 2]]))
        ij = tuple(np.asarray(at.column(x)).astype(np.int64) for x in ("i", "j"))
        steps = None if radius_m is None else radius_m / spacing(c[core])
        out[rows[core]] = _tile_sums(ij, core, v[rows], _kernel(k if steps is None else int(np.ceil(steps * 2 / np.sqrt(3))), steps))
    back = np.empty_like(out)
    back[order] = out
    if (v >= 0).all():
        back = np.maximum(back, 0)
    return back.reshape(shape)
