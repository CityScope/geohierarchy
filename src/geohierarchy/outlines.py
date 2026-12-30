"""The outline of a study area as it is drawn or searched: one piece, without holes, slivers, thin strips or parts where nobody lives (geometries in EPSG:4326)."""
from __future__ import annotations

import math
from typing import Iterable, Optional

import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.geometry.base import BaseGeometry

HULL_RATIO = 0.35      # how concave the hull that joins separate parts is (0 the most)
MIN_PART_KM2 = 0.1     # a separate part smaller than this is not drawn
OPEN_DEG = 0.004       # a strip narrower than about 800 m that joins two parts (a legal boundary along a causeway or the sea) is cut


def largest(geom: BaseGeometry) -> BaseGeometry:
    """The largest polygon of a geometry."""
    if isinstance(geom, Polygon):
        return geom
    parts = [p for p in getattr(geom, "geoms", []) if isinstance(p, Polygon)]
    return max(parts, key=lambda p: p.area) if parts else geom


def _cut_piece(geom: BaseGeometry, cut: BaseGeometry) -> BaseGeometry:
    """One polygon without holes of the area without ``cut``, never drawn over it."""
    g = shapely.make_valid(geom).difference(cut)
    if len(getattr(g, "geoms", [g])) > 1:
        hull = shapely.concave_hull(g.simplify(0.0005), ratio=0.5, allow_holes=False)
        g = unary_union([g, hull]).buffer(0.012).buffer(-0.012).difference(cut)
        g = largest(largest(g).simplify(0.0015).difference(cut))
    g = largest(g)
    return largest(shapely.Polygon(g.exterior).difference(cut)) if getattr(g, "interiors", None) else g


def one_piece(geom: BaseGeometry, cut: Optional[BaseGeometry] = None) -> BaseGeometry:
    """The area as one polygon without holes: separate parts are joined by a moderate concave hull, never more than needed to connect them.

    Args:
        geom: The area.
        cut: Land that is never part of the area (a border the area follows).
    """
    if cut is not None:
        return _cut_piece(geom, cut)
    g = shapely.make_valid(geom)
    if len(getattr(g, "geoms", [g])) > 1:
        g = unary_union([g, shapely.concave_hull(g.simplify(0.0005), ratio=HULL_RATIO, allow_holes=False)])
        if len(getattr(g, "geoms", [g])) > 1:
            g = g.buffer(0.02).buffer(-0.02)
        g = largest(g)
    g = largest(g)
    return Polygon(g.exterior) if isinstance(g, Polygon) and g.interiors else g


def outline(geom: BaseGeometry, cut: Optional[BaseGeometry] = None) -> BaseGeometry:
    """The area as it is drawn: every separate part (islands, exclaves) with its holes filled; parts under ``MIN_PART_KM2`` are left out.

    Args:
        geom: The area.
        cut: As in ``one_piece``; the area is then one polygon.
    """
    if cut is not None:
        return _cut_piece(geom, cut)
    g = shapely.make_valid(geom)
    parts = [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and not p.is_empty]
    if not parts:
        return one_piece(geom)
    km2 = 111.32 ** 2 * math.cos(math.radians(g.centroid.y))     # of a square degree here
    big = [Polygon(p.exterior) for p in parts if p.area * km2 >= MIN_PART_KM2] or [Polygon(max(parts, key=lambda p: p.area).exterior)]
    u = unary_union(big)
    return u if isinstance(u, (Polygon, MultiPolygon)) else largest(u)


def cells_cover(cells: Iterable[str], res: int = 8) -> BaseGeometry:
    """The res-``res`` hexagons that hold ``cells`` (H3 text), as one geometry."""
    import h3

    return unary_union([Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(h)]) for h in {h3.cell_to_parent(c, res) for c in cells}])


def land_outline(geom: BaseGeometry, land: Optional[object], cut: Optional[BaseGeometry] = None) -> BaseGeometry:
    """A legal area as drawn: thin strips that join separate parts are cut, and a part that does not touch ``land`` (an uninhabited island, a stretch of sea) is left out.

    Args:
        geom: The area.
        land: Where people live, e.g. `cells_cover`; None = `outline` alone.
        cut: As in ``one_piece``; ``land`` is then not used.
    """
    if cut is not None:
        return _cut_piece(geom, cut)
    if land is None:
        return outline(geom)
    g = shapely.make_valid(geom)
    opened = g.buffer(-OPEN_DEG).buffer(OPEN_DEG)
    if not opened.is_empty:
        g = opened.intersection(g)
    parts = [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and not p.is_empty and p.intersects(land)]
    return outline(unary_union(parts)) if parts else outline(geom)
