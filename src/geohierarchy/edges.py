"""Aggregate line-geometry attribute data onto an arbitrary polygon layer.

This module is a thin convenience wrapper around :class:`~geohierarchy.core.GeoHierarchy`
for the common one-shot task of turning "edges" data -- any GeoDataFrame of
``LineString``/``MultiLineString`` geometries with attribute columns, such as
street network edges, rail lines, or utility lines -- into an aggregated
table on top of a polygon geometry layer (H3 cells from
:func:`~geohierarchy.utils.h3_cells`, administrative boundaries, or any other
polygon ``GeoDataFrame``). Internally it builds a two-level hierarchy (the
target polygons as the only level) and injects the edges via
:meth:`~geohierarchy.core.GeoHierarchy.add_vector_data` with
``geoweight_by="length"``, since overlap between a line and a polygon is
naturally weighted by the length of line inside each polygon, not by area.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Mapping
from typing import Any

from typing import Dict, List, Optional, Sequence, Union

import geopandas as gpd
import numpy as np
import polars as pl

from .aggregation import AggregationStrategy, Max, Mean
from .core import GeoHierarchy

if TYPE_CHECKING:
    from scipy.spatial import cKDTree


def edges_to_level(
    edges_gdf: gpd.GeoDataFrame,
    level_gdf: gpd.GeoDataFrame,
    id_col: str,
    columns: Union[str, List[str]],
    agg: Union[AggregationStrategy, Dict[str, AggregationStrategy], None] = None,
    geometry_col: str = "geometry",
    crs: Any = None,
) -> gpd.GeoDataFrame:
    """Aggregate columns from a line-geometry GeoDataFrame onto a polygon level.

    Builds a single-level :class:`~geohierarchy.core.GeoHierarchy` from
    ``level_gdf``, injects ``edges_gdf``'s attribute columns into it with
    :meth:`~geohierarchy.core.GeoHierarchy.add_vector_data` (length-weighted,
    since ``edges_gdf`` holds line geometries), and returns the resulting
    polygon layer with just the requested columns.

    Args:
        edges_gdf: Source GeoDataFrame of line geometries (e.g. street
            network edges) carrying the attribute columns to aggregate.
        level_gdf: Target polygon GeoDataFrame to aggregate onto -- an H3
            grid from :func:`~geohierarchy.utils.h3_cells`, an
            administrative boundary layer, or any other polygon layer.
        id_col: Name of the unique id column in ``level_gdf``.
        columns: Column name or list of column names in ``edges_gdf`` to
            aggregate onto ``level_gdf``.
        agg: Aggregation strategy applied to every column in ``columns``,
            or a per-column mapping of ``{column: AggregationStrategy}``.
            Defaults to :class:`~geohierarchy.aggregation.Mean` for every
            column if not given.
        geometry_col: Name of the geometry column in ``edges_gdf``, in
            case it isn't already named ``"geometry"``.
        crs: Coordinate reference system the hierarchy (and the returned
            GeoDataFrame) should use. Defaults to ``level_gdf``'s own CRS.

    Returns:
        A copy of ``level_gdf`` (reprojected to ``crs``) with ``id_col``,
        geometry, and the aggregated ``columns`` -- one row per polygon.
    """
    if isinstance(columns, str):
        columns = [columns]

    if geometry_col != "geometry" and geometry_col in edges_gdf.columns:
        edges_gdf = edges_gdf.rename(columns={geometry_col: "geometry"}).set_geometry(
            "geometry"
        )

    resolved_agg: Union[AggregationStrategy, Dict[str, AggregationStrategy]] = (
        agg if agg is not None else Mean()
    )
    if isinstance(resolved_agg, dict):
        resolved_agg = {col: resolved_agg[col] for col in columns}

    hierarchy_crs = crs if crs is not None else level_gdf.crs

    gh = GeoHierarchy(crs=hierarchy_crs)
    gh.add_level("target", level_gdf, id_col=id_col, agg=resolved_agg)
    gh.add_vector_data(
        edges_gdf,
        level="target",
        columns=columns,
        agg=resolved_agg,
        geoweight_by="length",
    )
    gh.propagate()

    result = gh.get_level("target")
    target_id_col = gh.id_cols["target"]
    return result[[target_id_col, "geometry", *columns]].rename(
        columns={target_id_col: id_col}
    )


def _densify_lines(edges_proj: gpd.GeoDataFrame, columns: Sequence[str], step_m: float):
    """Sample every line in `edges_proj` into points roughly `step_m` apart, carrying `columns`.

    Pure coordinate math on the vertex array (`GeoSeries.get_coordinates()`
    plus linear interpolation between consecutive same-line vertices) --
    no per-line Shapely object, no Python loop over lines. The variable
    number of interpolated points per segment is built with one
    `np.repeat`/`np.concatenate` pass over every segment at once.

    Returns:
        `(xy, values)`: `xy` is an `(N, 2)` NumPy array of sample-point
        coordinates; `values` is a `{column: (N,) array}` dict.
    """
    coords = edges_proj.geometry.get_coordinates()
    idx = coords.index.to_numpy()
    x = coords["x"].to_numpy()
    y = coords["y"].to_numpy()
    # Positional row (0..n-1) within `edges_proj` for each vertex's parent line --
    # `coords.index` holds `edges_proj`'s (possibly non-default) index *labels*,
    # repeated once per vertex, mapped back to row order for indexing `columns`.
    row_of = edges_proj.index.get_indexer(coords.index)
    col_values = {c: edges_proj[c].to_numpy() for c in columns}

    same_line = idx[1:] == idx[:-1]
    x0, y0 = x[:-1][same_line], y[:-1][same_line]
    x1, y1 = x[1:][same_line], y[1:][same_line]
    seg_row = row_of[:-1][same_line]
    dx, dy = x1 - x0, y1 - y0
    seg_len = np.hypot(dx, dy)
    n_steps = np.maximum(1, np.ceil(seg_len / step_m).astype(np.int64))

    total = int(n_steps.sum())
    seg_id = np.repeat(np.arange(len(n_steps)), n_steps)
    starts = np.concatenate(([0], np.cumsum(n_steps)[:-1]))
    within = np.arange(total) - np.repeat(starts, n_steps)
    t = within / np.repeat(n_steps, n_steps)

    seg_x = x0[seg_id] + t * dx[seg_id]
    seg_y = y0[seg_id] + t * dy[seg_id]
    seg_rows = seg_row[seg_id]

    # Every original vertex too (covers each line's final point, at t=1, which the
    # per-segment sampling above never reaches, plus single-vertex/degenerate lines).
    all_x = np.concatenate([seg_x, x])
    all_y = np.concatenate([seg_y, y])
    all_rows = np.concatenate([seg_rows, row_of])
    values = {c: col_values[c][all_rows] for c in columns}
    return np.column_stack([all_x, all_y]), values


def _sample_tree(edges_gdf: gpd.GeoDataFrame, columns: Sequence[str], resolution: int, margin_m: float):
    """KD-tree of line samples in a projected CRS: (crs, tree, sample values, cell edge length, search radius)."""
    import h3
    from scipy.spatial import cKDTree

    edges_proj = (
        edges_gdf
        if edges_gdf.crs is not None and edges_gdf.crs.is_projected
        else edges_gdf.to_crs(edges_gdf.estimate_utm_crs())
    )
    edge_len_m = h3.average_hexagon_edge_length(resolution, unit="m")
    radius = margin_m + 2 * edge_len_m
    step_m = max(edge_len_m / 2, 5.0)

    point_xy, point_values = _densify_lines(edges_proj, columns, step_m)
    return edges_proj.crs, cKDTree(point_xy), point_values, edge_len_m, radius


def _cell_centres(h3_cells: List[str], crs: object) -> np.ndarray:
    """(N, 2) centres of the cells in ``crs``."""
    import h3ronpy
    import h3ronpy.vector as h3v
    import pyproj

    cell_ids = h3ronpy.cells_parse(h3_cells)
    latlng = h3v.cells_to_coordinates(cell_ids)
    lat = np.asarray(latlng["lat"])
    lng = np.asarray(latlng["lng"])
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    cell_x, cell_y = to_proj.transform(lng, lat)
    return np.column_stack([cell_x, cell_y])


def _aggregate_neighbours(
    h3_cells: List[str],
    neighbor_lists: np.ndarray,
    point_values: Dict[str, np.ndarray],
    columns: List[str],
    per_column_agg: Dict[str, AggregationStrategy],
    empty_schema: Mapping[str, type],
) -> pl.DataFrame:
    """Aggregate the samples found around each cell; cells without samples are absent."""
    matched_idx = [i for i, neighbors in enumerate(neighbor_lists) if neighbors]
    if not matched_idx:
        return pl.DataFrame({k: [] for k in empty_schema}, schema=empty_schema)
    # One row per (cell, nearby sample), grouped by cell number (much faster than by text id).
    row_cell = np.repeat(
        np.asarray(matched_idx, np.int64),
        [len(neighbor_lists[i]) for i in matched_idx],
    )
    row_neighbor = np.concatenate([neighbor_lists[i] for i in matched_idx])
    long_df = pl.DataFrame(
        {"h3_cell": row_cell, **{c: point_values[c][row_neighbor] for c in columns}}
    )

    agg_exprs = [
        expr for c in columns for expr in per_column_agg[c].upscale_aggs([c])
    ]
    matched_result = long_df.group_by("h3_cell").agg(agg_exprs)
    names = pl.Series("h3_cell", h3_cells, dtype=pl.Utf8)
    return matched_result.with_columns(
        names.gather(matched_result["h3_cell"]).alias("h3_cell")
    )


def _add_nearest_fallback(
    matched_result: pl.DataFrame,
    h3_cells: List[str],
    cell_xy: np.ndarray,
    tree: "cKDTree",
    point_values: Dict[str, np.ndarray],
    columns: List[str],
    max_dist: float,
) -> pl.DataFrame:
    """Give every unmatched cell the nearest sample's values if within ``max_dist``."""
    matched_cells = set(matched_result["h3_cell"].to_list())
    missing_mask = np.array([c not in matched_cells for c in h3_cells])
    if not missing_mask.any():
        return matched_result

    missing_cells = [c for c, m in zip(h3_cells, missing_mask) if m]
    missing_xy = cell_xy[missing_mask]

    nn_dist, nn_idx = tree.query(missing_xy, k=1, workers=4)
    nn_dist = np.atleast_1d(nn_dist)
    nn_idx = np.atleast_1d(nn_idx)

    within = nn_dist <= max_dist
    if not within.any():
        return matched_result

    fallback_cells = [c for c, w in zip(missing_cells, within) if w]
    fallback_idx = nn_idx[within]
    fallback_df = pl.DataFrame(
        {
            "h3_cell": fallback_cells,
            **{c: point_values[c][fallback_idx] for c in columns},
        }
    )

    return pl.concat([matched_result, fallback_df], how="vertical")


def edges_to_h3_by_distance(
    edges_gdf: gpd.GeoDataFrame,
    h3_cells: Sequence[str],
    columns: Union[str, List[str]],
    resolution: int,
    margin_m: float = 10.0,
    agg: Union[AggregationStrategy, Dict[str, AggregationStrategy], None] = None,
    fallback_radius_multiplier: Optional[float] = 5.0,
) -> pl.DataFrame:
    """Aggregate line columns onto H3 cells by distance from the cell centre (no geometry overlay).

    A cell takes the lines sampled within ``margin_m`` plus one cell diameter of its centre;
    cells with none take the nearest sample within the fallback distance.

    Args:
        edges_gdf: Line geometries with the columns.
        h3_cells: Candidate cells.
        columns: Column or columns to aggregate.
        resolution: H3 resolution of ``h3_cells``.
        margin_m: Extra search distance beyond one cell diameter.
        agg: Strategy or per-column mapping; default ``Max``.
        fallback_radius_multiplier: Fallback distance in cell edge lengths; ``None`` disables it.

    Returns:
        DataFrame [h3_cell, *columns]; cells with no line in reach are absent.
    """
    if isinstance(columns, str):
        columns = [columns]
    h3_cells = list(h3_cells)

    empty_schema = {"h3_cell": pl.Utf8, **{c: pl.Float64 for c in columns}}
    if not h3_cells or edges_gdf.empty:
        return pl.DataFrame({k: [] for k in empty_schema}, schema=empty_schema)

    resolved_agg: Union[AggregationStrategy, Dict[str, AggregationStrategy]] = (
        agg if agg is not None else Max()
    )
    per_column_agg: Dict[str, AggregationStrategy] = (
        resolved_agg
        if isinstance(resolved_agg, dict)
        else {c: resolved_agg for c in columns}
    )

    crs, tree, point_values, edge_len_m, radius = _sample_tree(edges_gdf, columns, resolution, margin_m)
    cell_xy = _cell_centres(h3_cells, crs)

    neighbor_lists = tree.query_ball_point(cell_xy, r=radius, workers=4)
    matched_result = _aggregate_neighbours(
        h3_cells, neighbor_lists, point_values, columns, per_column_agg, empty_schema
    )

    # No early return on an empty match: a batch of cells reachable only by the
    # fallback must still get it.
    if not fallback_radius_multiplier:
        return matched_result
    return _add_nearest_fallback(
        matched_result, h3_cells, cell_xy, tree, point_values, columns,
        fallback_radius_multiplier * edge_len_m,
    )


def h3_cells_near_lines(geoms_4326: Sequence, resolution: int, max_dist_m: float, region: Any = None) -> np.ndarray:
    """uint64 ids of every H3 cell at `resolution` whose centre is within `max_dist_m` of one of the lines `geoms_4326` (EPSG:4326 shapely
    geometries); with `region` (a 4326 polygon), only cells whose centre is inside it.

    Candidates: the cells of the lines' vertices densified every `min(edge, max_dist_m / 10)` m (at least 2 m) and their rings out to
    `max_dist_m`; then the exact test: each candidate centre's distance to the densified vertices (KD tree; the error is below half the
    densification step). Chunk large line sets yourself and union the results.

    Args:
        geoms_4326: Line geometries in EPSG:4326 (shapely).
        resolution: H3 resolution of the cells.
        max_dist_m: Distance from the lines, in metres, within which a cell's centre must lie.
        region: Optional EPSG:4326 polygon: only cells whose centre is inside it are kept.

    Returns:
        Sorted unique ``uint64`` H3 cell ids.
    """
    import h3
    import h3ronpy
    import h3ronpy.vector as h3v
    import shapely
    from scipy.spatial import cKDTree

    geoms = np.asarray(geoms_4326)
    if not len(geoms):
        return np.zeros(0, dtype=np.uint64)
    edge = h3.average_hexagon_edge_length(resolution, unit="m")
    step = max(2.0, min(edge, max_dist_m / 10.0))
    k = int(np.ceil(max_dist_m / (edge * np.sqrt(3)))) + 1
    b = shapely.bounds(geoms)
    lat0 = float(np.nanmean(b[:, [1, 3]]))
    m_lon, m_lat = 111_320.0 * np.cos(np.radians(lat0)), 110_574.0
    pts = shapely.get_coordinates(shapely.segmentize(geoms, step / m_lon))
    if not len(pts):
        return np.zeros(0, dtype=np.uint64)
    base = h3v.coordinates_to_cells(pts[:, 1], pts[:, 0], resolution)
    cand = np.unique(np.asarray(h3ronpy.grid_disk(base, k, flatten=True)))
    ll = h3v.cells_to_coordinates(cand)
    lat, lng = np.asarray(ll["lat"]), np.asarray(ll["lng"])
    d, _ = cKDTree(np.column_stack([pts[:, 0] * m_lon, pts[:, 1] * m_lat])).query(np.column_stack([lng * m_lon, lat * m_lat]), distance_upper_bound=max_dist_m)
    near = np.isfinite(d)
    if region is not None:
        near &= shapely.contains_xy(region, lng, lat)
    return cand[near].astype(np.uint64)
