"""H3 cell tables -> hexagon geometry (one implementation for every package of the project)."""

from __future__ import annotations
from typing import TYPE_CHECKING

import warnings

import h3
import numpy as np
import polars as pl
import shapely

if TYPE_CHECKING:
    import geopandas as gpd


def to_gdf(df: pl.DataFrame, h3_column: str = "h3_cell") -> gpd.GeoDataFrame:
    """Build hexagon polygon geometries for a Polars H3 cell table.

    Args:
        df: DataFrame with an ``h3_column`` of valid H3 cell ids.
        h3_column: Name of the cell-id column.

    Returns:
        ``geopandas.GeoDataFrame`` (EPSG:4326) with the hexagon boundary
        geometry for each cell -- this is the package's I/O boundary for H3
        data (matches street-edge output, which is also handed back as a
        GeoDataFrame at the API layer).
    """
    import geopandas as gpd

    if df.is_empty():
        return gpd.GeoDataFrame(df.to_pandas(), geometry=[], crs=4326)

    valid = df[h3_column].map_elements(h3.is_valid_cell, return_dtype=pl.Boolean)
    df = df.filter(valid)
    if df.is_empty():
        raise ValueError("No valid H3 cells in dataframe.")

    # Free the polars source before building geometry: both copies exist only
    # during to_pandas(). Chunked conversion plus concat needs even more memory.
    h3_series = df[h3_column]
    pandas_df = df.to_pandas()
    del df
    polygons = _cell_polygons(h3_series)
    result = gpd.GeoDataFrame(pandas_df, geometry=polygons, crs="EPSG:4326")
    return result


# Polygons are built in slices: one call over tens of millions of cells holds
# the WKB buffer, its numpy copy and the shapely output at once (> 16 GB).
_CELL_POLYGON_CHUNK_SIZE = 2_000_000


def _cell_polygons(cells: pl.Series):
    """Hexagon boundary polygons for a Series of H3 cell ids, as a numpy object array.

    Prefers ``h3ronpy``'s Arrow-native, fully vectorized cell -> WKB polygon
    conversion (verified to produce geometries identical to the
    ``h3.cell_to_boundary`` loop below), which on a 1.6M-cell resolution-11
    metro grid is ~6x faster than the per-cell Python loop (~2s vs ~19s) and
    allocates far less transient memory, since neither the coordinate tuples
    nor the intermediate per-cell Python objects are ever materialized.
    Falls back to the always-available ``h3`` package when ``h3ronpy`` (an
    optional transitive dependency) isn't installed.

    Processes `cells` in `_CELL_POLYGON_CHUNK_SIZE`-sized slices when the
    h3ronpy path is used and the input is larger than that -- see the module-
    level note on `_CELL_POLYGON_CHUNK_SIZE` for why: a single vectorized call
    over tens of millions of cells transiently spikes far above the steady-
    state memory the same work costs when done in bounded batches.
    """
    try:
        import h3ronpy
        import h3ronpy.vector as h3ronpy_vector
    except ImportError:
        return [shapely.Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]) for cell in cells.to_list()]

    import warnings

    def _decode(batch: pl.Series):
        wkb = h3ronpy_vector.cells_to_wkb_polygons(h3ronpy.cells_parse(batch.to_arrow()))
        with warnings.catch_warnings():
            # h3ronpy hands back a `geoarrow.wkb`-typed Arrow array; polars has no
            # registered extension type for it and warns as it falls back to the
            # plain binary storage type -- which is exactly what's wanted here,
            # since the bytes go straight into `shapely.from_wkb`.
            warnings.simplefilter("ignore", UserWarning)
            return shapely.from_wkb(pl.Series(wkb).to_numpy())

    n = len(cells)
    if n <= _CELL_POLYGON_CHUNK_SIZE:
        return _decode(cells)

    import numpy as np

    decoded = []
    for i in range(0, n, _CELL_POLYGON_CHUNK_SIZE):
        decoded.append(_decode(cells[i : i + _CELL_POLYGON_CHUNK_SIZE]))
    result = np.concatenate(decoded)
    return result


def clamp_density_to_children_bounds(
    fine: pl.DataFrame, coarse: pl.DataFrame, count_cols: list[str]
) -> pl.DataFrame:
    """Clamp each coarse cell's counts so its density stays within its children's range.

    Args:
        fine: Child grid with `h3_cell` and `count_cols`.
        coarse: Summed parent grid with the same columns.
        count_cols: Additive columns.

    Returns:
        `coarse`, clamped in place.
    """
    import h3ronpy

    if coarse.is_empty() or not count_cols:
        return coarse

    fine_cells = fine["h3_cell"].to_list()
    coarse_resolution = h3.get_resolution(coarse["h3_cell"][0])
    fine_parent = pl.Series("_parent", [h3.cell_to_parent(c, coarse_resolution) for c in fine_cells])
    fine_area = np.asarray(h3ronpy.cells_area_m2(h3ronpy.cells_parse(fine_cells)))
    # grids hold occupied cells only: a parent's area is the sum of its present children's
    effective_area = (
        pl.DataFrame({"_parent": fine_parent, "_area": fine_area})
        .group_by("_parent")
        .agg(pl.col("_area").sum().alias("_effective_area"))
    )
    coarse_area_map = dict(zip(effective_area["_parent"].to_list(), effective_area["_effective_area"].to_list()))
    full_area = np.asarray(h3ronpy.cells_area_m2(h3ronpy.cells_parse(coarse["h3_cell"].to_list())))
    full_area_map = dict(zip(coarse["h3_cell"].to_list(), full_area))

    for col in count_cols:
        if col not in fine.columns or col not in coarse.columns:
            continue
        fine_density = fine[col].cast(pl.Float64).to_numpy() / fine_area
        # only children with a value count, so the clamp never changes an exact sum
        bounds = (
            pl.DataFrame({"_parent": fine_parent, "_density": fine_density, "_area": fine_area})
            .filter(pl.col("_density").is_finite())
            .group_by("_parent")
            .agg(pl.col("_density").min().alias("_dmin"), pl.col("_density").max().alias("_dmax"), pl.col("_area").sum().alias("_varea"))
        )
        joined = coarse.select(["h3_cell", col]).join(bounds, left_on="h3_cell", right_on="_parent", how="left")
        cells = joined["h3_cell"].to_list()
        varea = joined["_varea"].cast(pl.Float64).to_numpy()
        c_area = np.array([coarse_area_map.get(c, full_area_map[c]) for c in cells], dtype=float)
        c_area = np.where(np.isfinite(varea) & (varea > 0), varea, c_area)
        cur_density = joined[col].cast(pl.Float64).to_numpy() / c_area
        dmin = joined["_dmin"].cast(pl.Float64).to_numpy()
        dmax = joined["_dmax"].cast(pl.Float64).to_numpy()
        has_bounds = np.isfinite(dmin) & np.isfinite(dmax)
        clamped_density = np.where(
            has_bounds, np.clip(cur_density, dmin, dmax), cur_density
        )
        clamped_value = clamped_density * c_area
        coarse = coarse.with_columns(pl.Series(col, clamped_value))
    return coarse
