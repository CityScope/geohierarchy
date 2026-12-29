"""Which coarse unit does a fine unit belong to: its centroid's, or an exact split between all that it touches.

    from geohierarchy.assignment import choose_method, assign
    choose_method(blockgroups, places)          # {"method": "centroid" | "intersection", "error": 0.013, "reason": "..."}
    assign(blockgroups, places)                 # one row per (fine, coarse) pair with the fraction of the fine unit's weight that goes to that coarse unit

The rules (docs/COLUMN_NAMES.md, section 7):

* **Nested levels** (US block -> block group -> tract -> county: the coarse boundaries never cut a fine unit): the centroid is exact (``nested=True``).
* **Every other pair, H3 cells and buildings included, is decided from the data**, cheapest test first (a layer is polygons, H3 cell ids, or an H3 resolution; the buildings' footprints
  are small next to any census unit, so they come out as centroid, and H3 res 10 cells against census units of about a square kilometre as well):
  1. the **areas of the two layers** (median, maximum and minimum): if even the largest fine unit is a small fraction of the smallest coarse unit (``max(fine) / min(coarse)`` up to
     ``SMALL``, 2 %) the centroid is used; if the typical fine unit is about as large as the typical coarse unit (``median(fine) / median(coarse)`` from ``LARGE``, 50 %) the exact
     intersection is used (tract -> place);
  2. in between, ``error`` decides: the share of the fine units' weight that a centroid assignment would send to the wrong coarse unit (the part of each fine unit that lies outside the coarse
     unit holding its centroid, weighted by ``weight``, the geometry's area by default). Up to ``tolerance`` (2 %) the centroid is used (block group -> place); above it the intersection.
* **Exact intersection** gives each (fine, coarse) pair the fraction of the fine unit's weight inside the coarse unit; the fractions of a fine unit add up to 1, so counts split between coarse
  units by that fraction and nothing is lost.
"""
from __future__ import annotations
from typing import Any, Iterable

from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd

TOLERANCE = 0.02
SMALL = 0.02   # max(fine area) / min(coarse area) up to this: the centroid is enough
LARGE = 0.5    # median(fine area) / median(coarse area) from this: the exact intersection is needed


def _utm(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return g.to_crs(g.estimate_utm_crs()) if g.crs is not None and g.crs.is_geographic else g


def _pairs(fine: gpd.GeoDataFrame, coarse: gpd.GeoDataFrame) -> pd.DataFrame:
    """(fine row, coarse row, fraction of the fine unit's area inside the coarse unit) for every pair that intersects."""
    f = _utm(fine).reset_index(drop=True)
    c = _utm(coarse).to_crs(f.crs).reset_index(drop=True)
    j = gpd.sjoin(f[["geometry"]], c[["geometry"]], predicate="intersects", how="inner").rename(columns={"index_right": "coarse"})
    j["fine"] = j.index
    fa = f.geometry.area.to_numpy()
    inter = np.array([f.geometry.iloc[a].intersection(c.geometry.iloc[b]).area for a, b in zip(j["fine"], j["coarse"])]) if len(j) else np.array([])
    j["fraction"] = np.where(fa[j["fine"]] > 0, inter / np.where(fa[j["fine"]] > 0, fa[j["fine"]], 1.0), 0.0)
    return j[["fine", "coarse", "fraction"]].reset_index(drop=True)


def centroid_error(fine: gpd.GeoDataFrame, coarse: gpd.GeoDataFrame, weight: Optional[str] = None) -> float:
    """Share (0-1) of the fine units' weight that a centroid assignment sends to the wrong coarse unit.

    Args:
        fine: Fine units.
        coarse: Coarse units.
        weight: Column of ``fine`` with the weight of each unit; None = its area.
    """
    f = _utm(fine).reset_index(drop=True)
    w = f.geometry.area.to_numpy() if weight is None else pd.to_numeric(fine[weight], errors="coerce").fillna(0.0).to_numpy()
    p = _pairs(fine, coarse)
    if p.empty or w.sum() <= 0:
        return 0.0
    cen = gpd.GeoDataFrame(geometry=f.geometry.representative_point(), crs=f.crs)
    c = _utm(coarse).to_crs(f.crs).reset_index(drop=True)
    home = gpd.sjoin(cen, c[["geometry"]], predicate="intersects", how="left")
    home = home[~home.index.duplicated()]["index_right"]
    # the fine units touching two or more coarse units are the only ones that can be wrong: their fraction inside the coarse unit of their centroid
    multi = p.groupby("fine")["coarse"].transform("size") > 1
    inside = p[multi].merge(home.rename("home").reset_index().rename(columns={"index": "fine"}), on="fine", how="left")
    inside = inside[inside["coarse"] == inside["home"]]
    wrong = pd.Series(0.0, index=range(len(f)))
    wrong.loc[inside["fine"].to_numpy()] = (1.0 - inside["fraction"]).to_numpy()
    multi_units = set(p[multi]["fine"])
    wrong.loc[[i for i in multi_units if i not in set(inside["fine"])]] = 1.0   # a centroid outside every coarse unit: all of it is lost
    return float((wrong.to_numpy() * w).sum() / w.sum())


def _h3_ids(layer):
    """The H3 cell ids of ``layer`` (a list/array of ids or a Series), or None when it is not one."""
    if isinstance(layer, (gpd.GeoDataFrame, int, np.integer)):
        return None
    try:
        v = list(layer)
    except TypeError:
        return None
    return [str(x) for x in v] if v and isinstance(v[0], str) else None


def area_stats(layer: Any) -> dict:
    """``{"median", "max", "min"}`` of the areas (m2) of a layer: a GeoDataFrame of polygons (census units, building footprints, H3 hexagons), a list of H3 cell ids, or an H3
    resolution (all the cells of a resolution have about the same area)."""
    import h3

    if isinstance(layer, (int, np.integer)):
        a = np.array([h3.average_hexagon_area(int(layer), unit="m^2")])
    elif (ids := _h3_ids(layer)) is not None:
        a = np.array([h3.cell_area(c, unit="m^2") for c in ids])
    else:
        a = _utm(layer).geometry.area.to_numpy()
    a = a[np.isfinite(a) & (a > 0)]
    return {"median": float(np.median(a)), "max": float(a.max()), "min": float(a.min())} if len(a) else {"median": 0.0, "max": 0.0, "min": 0.0}


def cells_to_gdf(cells: Iterable) -> gpd.GeoDataFrame:
    """Hexagon polygons (EPSG:4326) of H3 cell ids."""
    import h3
    from shapely.geometry import Polygon

    ids = [str(c) for c in cells]
    return gpd.GeoDataFrame({"h3": ids}, geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in ids], crs=4326)


def choose_method(fine: Any, coarse: gpd.GeoDataFrame, weight: Optional[str] = None, tolerance: float = TOLERANCE, nested: Optional[bool] = None) -> dict:
    """``{"method", "error", "reason", "fine_area", "coarse_area"}``: centroid or exact intersection for assigning ``fine`` to ``coarse``.

    Args:
        fine: Fine layer: polygons (GeoDataFrame: census units, buildings, H3 hexagons), H3 cell ids, or an H3 resolution (then the areas alone decide: the centroid unless the cells are
            as large as the coarse units).
        coarse: Coarse units (GeoDataFrame).
        weight: Weight column of ``fine`` (None = its area).
        tolerance: Largest share of weight a centroid assignment may misplace.
        nested: True when the levels are nested by construction (US blocks in block groups in tracts in counties): the centroid is exact.
    """
    if nested:
        return {"method": "centroid", "error": 0.0, "reason": "nested levels: no coarse boundary cuts a fine unit"}
    fa, ca = area_stats(fine), area_stats(coarse)
    stats = {"fine_area": fa, "coarse_area": ca}
    if ca["min"] > 0 and fa["max"] / ca["min"] <= SMALL:
        return {"method": "centroid", "error": None, "reason": f"the largest fine unit is {fa['max'] / ca['min']:.1%} of the smallest coarse unit (up to {SMALL:.0%})", **stats}
    if ca["median"] > 0 and fa["median"] / ca["median"] >= LARGE:
        return {"method": "intersection", "error": None, "reason": f"the typical fine unit is {fa['median'] / ca['median']:.0%} of the typical coarse unit (from {LARGE:.0%})", **stats}
    if isinstance(fine, (int, np.integer)):   # only a resolution is known: no polygons to measure the error on
        return {"method": "centroid", "error": None, "reason": "H3 resolution in the gray zone: no cells to measure the error on, the centroid is used", **stats}
    poly = fine if isinstance(fine, gpd.GeoDataFrame) else cells_to_gdf(fine)
    err = centroid_error(poly, coarse, weight)
    if err <= tolerance:
        return {"method": "centroid", "error": err, "reason": f"a centroid misplaces {err:.1%} of the weight (tolerance {tolerance:.0%})", **stats}
    return {"method": "intersection", "error": err, "reason": f"a centroid would misplace {err:.1%} of the weight (tolerance {tolerance:.0%})", **stats}


def assign(fine: Any, coarse: gpd.GeoDataFrame, method: Optional[str] = None, **kw: Any) -> pd.DataFrame:
    """One row per (fine, coarse) pair: ``fine`` and ``coarse`` (row positions) and ``fraction`` of the fine unit that goes to that coarse unit (the fractions of a fine unit add up to 1).

    Args:
        fine: Fine units.
        coarse: Coarse units.
        method: ``centroid`` or ``intersection``; None = ``choose_method(fine, coarse, **kw)``.
        **kw: Passed to ``choose_method``.
    """
    method = method or choose_method(fine, coarse, **kw)["method"]
    ids = _h3_ids(fine)
    if ids is not None and method == "centroid":   # cells: their centres from the H3 ids in one vectorised call, no hexagon polygons (about 30x faster)
        import h3ronpy
        import h3ronpy.vector as hv

        r = hv.cells_to_coordinates(np.asarray(h3ronpy.cells_parse(ids)).astype(np.uint64))
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(np.asarray(r.column("lng")), np.asarray(r.column("lat"))), crs=4326).to_crs(_utm(coarse).crs)
        c = _utm(coarse).reset_index(drop=True)
        j = gpd.sjoin(pts, c[["geometry"]], predicate="intersects", how="inner")
        j = j[~j.index.duplicated()]
        return pd.DataFrame({"fine": j.index.to_numpy(), "coarse": j["index_right"].to_numpy(), "fraction": 1.0})
    if ids is not None:
        fine = cells_to_gdf(fine)
    f = _utm(fine).reset_index(drop=True)
    c = _utm(coarse).to_crs(f.crs).reset_index(drop=True)
    if method == "centroid":
        pts = gpd.GeoDataFrame(geometry=f.geometry.representative_point(), crs=f.crs)
        j = gpd.sjoin(pts, c[["geometry"]], predicate="intersects", how="inner")
        j = j[~j.index.duplicated()]
        return pd.DataFrame({"fine": j.index.to_numpy(), "coarse": j["index_right"].to_numpy(), "fraction": 1.0})
    p = _pairs(fine, coarse)
    tot = p.groupby("fine")["fraction"].transform("sum")
    p["fraction"] = np.where(tot > 0, p["fraction"] / np.where(tot > 0, tot, 1.0), 0.0)   # fractions of a fine unit add up to 1 (a sliver outside every coarse unit is spread over the rest)
    return p[p["fraction"] > 0].reset_index(drop=True)
