"""Generic, exact, mass-conserving raster -> polygon-tiling area-weighted resampling.

This module implements ``raster_to_polygons``: given a raster (a 2D array of
values + an affine transform + a CRS) and an arbitrary set of target
polygons (H3 cells, administrative boundaries, or anything else), it splits
each pixel's value across every polygon the pixel geometrically intersects,
in proportion to the intersection area, and returns one row per polygon that
is touched by at least one non-null pixel.

Guarantees (see tests in ``geohierarchy/tests/test_raster_resample.py``):

1. **Area-weighted split** -- a pixel straddling several polygons splits its
   value across them in exact proportion to the overlap area.
2. **Full coverage** -- every polygon touching a non-null pixel appears in
   the output with a non-null value; none are silently dropped.
3. **Exact mass conservation** -- ``sum(output value)`` equals
   ``sum(pixel value)`` over the raster window, up to floating point
   precision (no approximation, no residual rounding error).
4. **Density bound** -- for every output polygon,
   ``value / polygon_area`` lies between the min and max of
   ``pixel_value / pixel_area`` over the pixels that polygon touches,
   since a polygon's value is by construction an area-weighted average of
   exactly those pixels' densities.

Algorithm
---------
Exact polygon/pixel intersection (via ``shapely``), but *not* naively
computed for every pixel: pixels are square and axis-aligned in the
raster's own CRS, so most of them (anywhere the target tiling's cells are
larger than a pixel, e.g. WorldPop's ~100m pixels vs. an H3 res-9/10 cell)
fall entirely inside a single target polygon. This is detected cheaply with
a ``shapely.STRtree`` bounding-box query per pixel against the target
polygons: pixels with exactly one candidate whose bounds *contain* the
pixel's bounds skip geometric clipping entirely and hand their whole value
to that one polygon (the fast path, and the common case). Only pixels whose
bounding box touches more than one candidate polygon -- i.e. pixels that
plausibly straddle a boundary -- pay for an actual ``shapely.intersection``
call, and even then only against their few real candidates, never the full
pixel x polygon cross product.

A closed-form periodicity/offset lookup (precomputing exact intersection
fractions once for "a pixel at relative offset X from the hex lattice" and
reusing it everywhere) was investigated and is documented as a follow-up in
the module docstring below, but was not implemented: correctness (exact
conservation, full coverage, density bound, all hard requirements here) was
prioritized over that extra optimization within the time available. The
boundary-only-exact-clip approach above already reduces the number of real
geometric intersections to a small minority of total pixels in the
realistic pixel-smaller-or-comparable-to-cell regime this is used for
(WorldPop pixels vs. H3 res 9-11), and benchmarks fast enough in practice
(see the module's benchmark script / test suite for real numbers).

Future optimization note (periodicity lookup): H3's hex tiling at a fixed
resolution is a regular lattice everywhere except at the 12 icosahedral
pentagon base cells (which would need to fall back to this module's exact
path as a documented edge case). For the regular hexagonal regions, a
pixel's split fractions across its (up to 3) covering hexagons are a
function only of the pixel's offset modulo the hex lattice's repeating
unit cell -- in principle, precomputing that function on a fine grid of
offsets (or deriving it analytically from the hexagon edge equations) and
looking it up per pixel would avoid the shapely intersection call even for
boundary-crossing pixels. That was judged a materially larger, riskier
undertaking (deriving/validating the closed-form offset -> area-fraction
map against the *actual* H3 projection, which is not a perfectly flat
lattice in lon/lat) than the time available supported to get right and
verified; the boundary-only-exact-clip approach here is exact by
construction and fast enough in practice."""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import geopandas as gpd
import polars as pl
import rasterio as rio
import shapely
from shapely.strtree import STRtree
from .h3_auto import (  # noqa: F401
    raster_to_h3_auto,
)
from .h3_centroid import (  # noqa: F401
    _mean_valid_raster,
    _sum_valid_raster,
    raster_to_h3_by_centroid,
)
from .h3_exact import (  # noqa: F401
    _raster_to_h3_tile_worker,
    raster_to_h3,
    raster_to_h3_tiled,
)
from .h3_nearest import (  # noqa: F401
    raster_to_h3_nearest,
    resample_points_to_h3,
)
from .polygons import (  # noqa: F401
    pixel_area_density_bounds,
    raster_to_polygons,
)
