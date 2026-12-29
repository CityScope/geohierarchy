"""How two levels connect, measured on their geometry: is one level a complete partition of the other, and how much area does it leave uncovered?

Levels are polygons, H3 cells or raster grids. H3 cells and pixels are regular, so they are never turned into polygons: a cell or pixel is a centre with an area, and
finding the unit that holds a point is an array lookup (H3 id, pixel index) or one spatial-index query (polygons). Every pair of kinds gives the same report:

    rep = connection_report(PolygonLayer(tracts), PolygonLayer(counties))
    is_complete(rep)                        # True: every county is the merge of its tracts, no tract crosses a county line
    uncovered_fraction(PolygonLayer(counties), PolygonLayer(places), aoi)

A connection is **complete** when every fine unit lies inside one coarse unit, the fine units of a coarse unit add up to its area (within 2 %) and no fine unit crosses a boundary
(``tol_m`` absorbs boundary differences between sources). The measures read the polygons, cells or pixels a resample needs anyway, so they are cheap to repeat for every AOI.
"""
from __future__ import annotations
from typing import Any

from dataclasses import dataclass
from typing import Optional, Union

import geopandas as gpd
import numpy as np
import shapely


@dataclass(frozen=True)
class PolygonLayer:
    """A level of polygons.

    Attributes:
        gdf: The polygons, in a metric CRS.
    """
    gdf: gpd.GeoDataFrame


@dataclass(frozen=True)
class H3Layer:
    """A level of H3 cells.

    Attributes:
        cells: ``uint64`` cell ids, all of one resolution.
        resolution: H3 resolution of the cells.
    """
    cells: np.ndarray
    resolution: int


@dataclass(frozen=True)
class RasterLayer:
    """A level of raster pixels (the cells of a regular grid).

    Attributes:
        transform: Affine transform of the grid (``a`` and ``e`` are the pixel width and height, in CRS units).
        shape: ``(rows, columns)``.
        crs: CRS of the grid, metric.
    """
    transform: object
    shape: tuple[int, int]
    crs: object


Layer = Union[PolygonLayer, H3Layer, RasterLayer]

_H3_COLS = ("h3", "h3_id", "h3_cell", "cell", "cell_id", "h3_index")


def detect_layer(obj: Any, crs: Any = None) -> Layer:
    """Recognise the kind of a level from what it is.

    Accepted: a ``GeoDataFrame`` (polygons); an already built layer; a ``uint64`` array of H3 cells, or a data frame with an H3 column
    (``h3``, ``h3_id``, ``h3_cell``, ``cell``...); a ``rasterio`` dataset or any object with ``transform``, ``shape``/``height``+``width`` and ``crs``.

    Args:
        obj: The level data.
        crs: CRS to use for polygons without one (rare).

    Returns:
        A :class:`PolygonLayer`, :class:`H3Layer` or :class:`RasterLayer`.

    Raises:
        TypeError: If the kind is not recognised.
    """
    if isinstance(obj, (PolygonLayer, H3Layer, RasterLayer)):
        return obj
    if isinstance(obj, gpd.GeoDataFrame):
        return PolygonLayer(obj)
    if hasattr(obj, "transform") and hasattr(obj, "crs") and (hasattr(obj, "shape") or hasattr(obj, "height")):
        shape = tuple(obj.shape) if hasattr(obj, "shape") else (obj.height, obj.width)
        return RasterLayer(obj.transform, shape[-2:], obj.crs)
    cells = None
    if isinstance(obj, np.ndarray) and obj.dtype.kind in "ui" and obj.ndim == 1:
        cells = obj
    elif hasattr(obj, "columns"):                                   # pandas or polars
        col = next((c for c in _H3_COLS if c in list(obj.columns)), None)
        if col is not None:
            cells = np.asarray(obj[col].to_numpy() if hasattr(obj[col], "to_numpy") else obj[col])
    if cells is not None:
        import h3ronpy
        cells = np.asarray(cells, np.uint64)
        res = np.unique(np.asarray(h3ronpy.cells_resolution(cells)))
        if len(res) != 1:
            raise ValueError("H3 level needs cells of a single resolution")
        return H3Layer(cells, int(res[0]))
    raise TypeError(f"cannot tell the level kind of {type(obj).__name__}")


def _report(contained: float, crossing: float, ratio: np.ndarray) -> dict[str, float]:
    """Pack the measures.

    Args:
        contained: Share of the fine area inside its coarse unit.
        crossing: Share of fine units sticking out of their coarse unit.
        ratio: Children's area over the unit's own area, one value per coarse unit.

    Returns:
        ``contained``, ``crossing``, ``ratio_min``, ``ratio_max``.
    """
    ratio = ratio[np.isfinite(ratio)]
    return {"contained": float(contained), "crossing": float(crossing), "ratio_min": float(ratio.min()) if len(ratio) else 1.0, "ratio_max": float(ratio.max()) if len(ratio) else 1.0}


def _cell_area(cells) -> np.ndarray:
    """Area of H3 cells in square metres.

    Args:
        cells: H3 cell ids.

    Returns:
        One area per cell.
    """
    import h3ronpy
    return np.asarray(h3ronpy.cells_area_m2(np.asarray(cells, np.uint64)))


def _pixel_centres(layer: "RasterLayer") -> tuple[np.ndarray, np.ndarray]:
    """Centres of all pixels of a raster layer, row by row, in the raster's CRS.

    Args:
        layer: A raster level.

    Returns:
        ``(x, y)`` flat arrays.
    """
    t = layer.transform
    rows, cols = layer.shape
    xs = t.c + (np.arange(cols) + 0.5) * t.a
    ys = t.f + (np.arange(rows) + 0.5) * t.e
    gx, gy = np.meshgrid(xs, ys)
    return gx.ravel(), gy.ravel()


def _transform(x: np.ndarray, y: np.ndarray, src, dst) -> tuple[np.ndarray, np.ndarray]:
    """Reproject coordinates (a no-op for equal CRS).

    Args:
        x: X coordinates.
        y: Y coordinates.
        src: Source CRS.
        dst: Target CRS.

    Returns:
        ``(x, y)`` in ``dst``.
    """
    import pyproj
    if pyproj.CRS(src) == pyproj.CRS(dst):
        return np.asarray(x), np.asarray(y)
    a, b = pyproj.Transformer.from_crs(src, dst, always_xy=True).transform(x, y)
    return np.asarray(a), np.asarray(b)


def _units(layer: Layer, crs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre and area of every unit of a layer.

    Args:
        layer: A level.
        crs: CRS of the returned centres.

    Returns:
        ``(x, y, area)`` arrays, one entry per unit (polygons use their centroid).
    """
    if isinstance(layer, H3Layer):
        import h3ronpy.vector as hv
        r = hv.cells_to_coordinates(np.asarray(layer.cells, np.uint64))
        x, y = _transform(np.asarray(r.column("lng")), np.asarray(r.column("lat")), 4326, crs)
        return x, y, _cell_area(layer.cells)
    if isinstance(layer, RasterLayer):
        x, y = _pixel_centres(layer)
        x, y = _transform(x, y, layer.crs, crs)
        return x, y, np.full(len(x), abs(layer.transform.a * layer.transform.e))
    g = layer.gdf.geometry
    c = g.centroid
    return c.x.to_numpy(), c.y.to_numpy(), g.area.to_numpy()


def _locate(layer: Layer, x: np.ndarray, y: np.ndarray, crs) -> np.ndarray:
    """Index of the unit holding each point (-1 for none).

    Args:
        layer: A level.
        x: Point x in ``crs``.
        y: Point y.
        crs: CRS of the points.

    Returns:
        Integer array, one entry per point; indexes refer to the layer's own unit order.
    """
    if isinstance(layer, H3Layer):
        import h3ronpy.vector as hv
        lng, lat = _transform(x, y, crs, 4326)
        cell = np.asarray(hv.coordinates_to_cells(lat, lng, layer.resolution), dtype=np.uint64)
        order = np.argsort(layer.cells)
        sorted_cells = np.asarray(layer.cells, np.uint64)[order]
        pos = np.clip(np.searchsorted(sorted_cells, cell), 0, len(sorted_cells) - 1)
        return np.where(sorted_cells[pos] == cell, order[pos], -1)
    if isinstance(layer, RasterLayer):
        px, py = _transform(x, y, crs, layer.crs)
        t = layer.transform
        col = np.floor((px - t.c) / t.a).astype(np.int64); row = np.floor((py - t.f) / t.e).astype(np.int64)
        ok = (col >= 0) & (col < layer.shape[1]) & (row >= 0) & (row < layer.shape[0])
        return np.where(ok, row * layer.shape[1] + col, -1)
    pts, polys = layer.gdf.geometry.sindex.query(shapely.points(x, y), predicate="within")
    out = np.full(len(x), -1)
    out[pts[::-1]] = polys[::-1]
    return out


def _unit_area(layer: Layer) -> np.ndarray:
    """Area of every unit of a layer, in the layer's own unit order.

    Args:
        layer: A level.

    Returns:
        One area per unit (raster: every pixel, row by row).
    """
    if isinstance(layer, H3Layer):
        return _cell_area(layer.cells)
    if isinstance(layer, RasterLayer):
        return np.full(layer.shape[0] * layer.shape[1], abs(layer.transform.a * layer.transform.e))
    return layer.gdf.geometry.area.to_numpy()


def _crs_of(layer: Layer):
    """CRS in which a layer's units are compared (polygons and rasters their own, H3 lon/lat).

    Args:
        layer: A level.

    Returns:
        A CRS.
    """
    return 4326 if isinstance(layer, H3Layer) else (layer.crs if isinstance(layer, RasterLayer) else layer.gdf.crs)


def _polygons_in_polygons(fine: gpd.GeoDataFrame, coarse: gpd.GeoDataFrame, tol_m: float) -> dict[str, float]:
    """Polygon layer against polygon layer (exact: containment of each fine polygon within the grown coarse polygons).

    Args:
        fine: Finer polygons.
        coarse: Coarser polygons, same CRS.
        tol_m: Boundary tolerance, metres.

    Returns:
        The report.
    """
    f = fine.geometry.reset_index(drop=True)
    c = coarse.geometry.reset_index(drop=True)
    grown = c.buffer(tol_m)
    fi, ci = grown.sindex.query(f.to_numpy(), predicate="intersects")
    inter = shapely.area(shapely.intersection(f.to_numpy()[fi], grown.to_numpy()[ci]))
    best = np.zeros(len(f)); parent = np.full(len(f), -1)
    order = np.argsort(inter)                       # ascending: the largest intersection of each fine polygon is written last
    best[fi[order]] = inter[order]; parent[fi[order]] = ci[order]
    area = f.area.to_numpy()
    total = float(area.sum())
    child_area = np.bincount(parent[parent >= 0], weights=area[parent >= 0], minlength=len(c))
    carea = c.area.to_numpy()
    return _report(np.minimum(best, area).sum() / total if total else 1.0, np.mean(best < area * 0.999) if len(f) else 0.0, child_area / np.where(carea > 0, carea, np.nan))


def connection_report(fine: Layer, coarse: Layer, tol_m: float = 100.0, aoi: Optional[gpd.GeoDataFrame] = None) -> dict[str, float]:
    """Measure how ``fine`` connects to ``coarse``.

    Polygon against polygon is measured exactly. Every other pair treats the fine units as centres with an area and looks up the coarse unit holding each centre (no polygons are built).
    Only the coarse units inside the AOI, or inside the fine layer's bounding box when there is no AOI, are judged.

    Args:
        fine: The finer level.
        coarse: The coarser level.
        tol_m: Boundary tolerance in metres (polygon pairs).
        aoi: Area of interest in the CRS of the polygons; None uses the fine layer's extent.

    Returns:
        ``contained``: share of the fine area inside its coarse unit; ``crossing``: share of fine units sticking out of their coarse unit;
        ``ratio_min`` / ``ratio_max``: smallest and largest, over the coarse units, of (area of its fine units) / (its own area); 1 is exact.
    """
    if isinstance(fine, PolygonLayer) and isinstance(coarse, PolygonLayer):
        return _polygons_in_polygons(fine.gdf, coarse.gdf, tol_m)
    if isinstance(fine, H3Layer) and isinstance(coarse, H3Layer) and fine.resolution > coarse.resolution:
        import h3ronpy
        parents = np.asarray(h3ronpy.change_resolution(np.asarray(fine.cells, np.uint64), coarse.resolution))
        known = np.asarray(coarse.cells, np.uint64)
        order = np.argsort(known)
        idx = np.clip(np.searchsorted(known[order], parents), 0, len(known) - 1)
        hit = known[order][idx] == parents
        n = np.bincount(order[idx[hit]], minlength=len(known)).astype(float)
        return _report(hit.mean() if len(parents) else 1.0, 0.0, n / 7 ** (fine.resolution - coarse.resolution))
    crs = _crs_of(coarse)
    x, y, a = _units(fine, crs)
    cross = 0.0
    if isinstance(fine, PolygonLayer) and not isinstance(coarse, PolygonLayer):
        bx = fine.gdf.geometry.bounds.to_numpy()
        tx, ty = _transform(np.r_[bx[:, 0], bx[:, 2]], np.r_[bx[:, 1], bx[:, 3]], fine.gdf.crs, crs)
        n = len(bx)
        c1, c2 = _locate(coarse, tx[:n], ty[:n], crs), _locate(coarse, tx[n:], ty[n:], crs)
        cross = float(np.mean(c1 != c2))
    idx = _locate(coarse, x, y, crs)
    inside = idx >= 0
    cunit = _unit_area(coarse)
    child = np.bincount(idx[inside], weights=a[inside], minlength=len(cunit))
    cx, cy, _ = _units(coarse, crs)
    if aoi is not None:
        ax, ay = _transform(cx, cy, crs, aoi.crs)
        judged = shapely.contains_xy(aoi.union_all(), ax, ay)
    else:
        judged = (cx >= x.min()) & (cx <= x.max()) & (cy >= y.min()) & (cy <= y.max())
    return _report(a[inside].sum() / a.sum() if a.sum() else 1.0, cross, (child / np.where(cunit > 0, cunit, np.nan))[judged])


def is_complete(report: dict[str, float], max_diff: float = 0.02) -> bool:
    """Whether a report describes a complete connection.

    Args:
        report: Result of :func:`connection_report`.
        max_diff: Largest accepted relative area difference (0.02 is 2 %).

    Returns:
        True when the fine units add up to every coarse unit within ``max_diff``, are contained and none crosses.
    """
    return report["contained"] >= 1.0 - max_diff and report["crossing"] == 0.0 and 1.0 - max_diff <= report["ratio_min"] and report["ratio_max"] <= 1.0 + max_diff


def uncovered_fraction(target: Layer, source: Layer, aoi: Optional[gpd.GeoDataFrame] = None) -> float:
    """Share of the target's area, inside the AOI, that the source does not cover.

    Polygon against polygon uses the geometry. When either layer is H3 or raster, the units' centres decide: no polygons are built.

    Args:
        target: The level to fill.
        source: The candidate level.
        aoi: Area of interest in the polygons' CRS; None uses the whole target.

    Returns:
        A number from 0 (fully covered) to 1.
    """
    if isinstance(target, PolygonLayer) and isinstance(source, PolygonLayer):
        area = target.gdf.union_all()
        if aoi is not None:
            area = area.intersection(aoi.union_all())
        if area.is_empty or area.area == 0:
            return 0.0
        return float(max(0.0, 1.0 - area.intersection(source.gdf.union_all()).area / area.area))
    if isinstance(target, PolygonLayer):                              # polygon target, cell or pixel source: the source centres inside the target
        crs = target.gdf.crs
        area = target.gdf.union_all()
        if aoi is not None:
            area = area.intersection(aoi.to_crs(crs).union_all())
        if area.is_empty or area.area == 0:
            return 0.0
        x, y, a = _units(source, crs)
        return float(max(0.0, 1.0 - a[shapely.contains_xy(area, x, y)].sum() / area.area))
    crs = _crs_of(target)                                             # cell or pixel target: which centres does the source hold
    x, y, a = _units(target, crs)
    if aoi is not None:
        ax, ay = _transform(x, y, crs, aoi.crs)
        keep = shapely.contains_xy(aoi.union_all(), ax, ay)
        x, y, a = x[keep], y[keep], a[keep]
    if not a.sum():
        return 0.0
    return float(1.0 - a[_locate(source, x, y, crs) >= 0].sum() / a.sum())
