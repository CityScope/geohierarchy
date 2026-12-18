"""Zoom levels of the hierarchy levels."""
from __future__ import annotations

import math






def _coarsest_level_zoom(hmap, fallback: int = 12) -> int:
    """The zoom to open a map at so only its coarsest (lowest-resolution)
    level's tiles load initially, instead of a fixed mid-zoom that can pull
    in fine-grained census/H3 tiles immediately -- the slow-to-load-a-city
    complaint this fixes. ``hmap.levels`` is coarse-to-fine (see callers'
    "coarse -> fine order" convention), so ``levels[0]`` is the coarsest
    level; its ``set_resolution``-assigned band's upper bound is the last
    zoom at which ONLY that level (and nothing finer) is visible.

    Superseded as the actual initial-zoom choice by `_finest_level_zoom`
    below (2026-09-05, explicit user follow-up: the "zoomed out to just the
    coarsest level" default was reported as "a very low zoom level" that
    "does not correspond" to what's wanted) -- kept as a still-correct,
    still-used building block/fallback, not removed.
    """
    if not hmap.levels:
        return fallback
    band = hmap._manual_resolutions.get(hmap.levels[0])
    if not band:
        return fallback
    # One zoom level below the coarsest level's own upper bound (explicit
    # follow-up request: "activate the lowest census level on one lower
    # zoom level") -- a safety margin so the initial view sits solidly
    # inside the coarsest-only band rather than right on its edge, where a
    # sub-pixel zoom/rounding difference could pull in the next-finer
    # level's tiles too.
    return max(band[1] - 1, band[0])


def _bbox_fit_zoom(
    bounds: tuple[float, float, float, float],
    viewport_width: float = 1024,
    viewport_height: float = 768,
    max_zoom: int = 18,
    min_zoom: int = 0,
    pad_factor: float = 1.0,
) -> int:
    """Zoom level at which a lon/lat bounding box just fits a viewport.

    2026-09-06, explicit user request: the map's own startup zoom (and the
    combined map's zoom-in-to-enter-this-city threshold) should be "a zoom
    level that allows to cover the complete aoi but is high" -- i.e. as
    zoomed IN as possible while the whole AOI still fits on screen, not a
    fixed value tied to whichever census level happens to be finest
    (`_finest_level_zoom`, which a tiny city like Andorra and a huge one
    like Boston metro would get the exact same treatment under, even though
    their AOIs differ by orders of magnitude in extent).

    Same "fit bounds" formula MapLibre/Leaflet/Google Maps use internally
    (Google's public `getBoundsZoomLevel` algorithm): finds the zoom where
    the box's fractional width and height of the whole world map both fit
    within the given pixel viewport, then floors to the last whole zoom
    where it still fits.

    Args:
        bounds: ``(minx, miny, maxx, maxy)`` in EPSG:4326 degrees.
        viewport_width/height: Assumed on-screen map size in pixels --
            deliberately smaller than a full desktop viewport so the fit
            holds up on the narrower panel this map is often embedded in
            (a smaller assumed viewport biases toward a SAFER/lower zoom,
            never one so tight the AOI's edges clip off-screen).
        max_zoom: Never return a zoom finer than this real tile ceiling
            (see `MAX_NATIVE_TILE_ZOOM`).
        pad_factor: Multiplies the box's extent (about its own center)
            before fitting -- pass >1 to zoom OUT further than "just
            fits", e.g. for a companion "covers the AOI and much more
            area" overview-exit zoom (see that call site's own comment).
    """
    minx, miny, maxx, maxy = bounds
    if pad_factor != 1.0:
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        hw, hh = (maxx - minx) / 2 * pad_factor, (maxy - miny) / 2 * pad_factor
        minx, maxx = cx - hw, cx + hw
        miny, maxy = max(cy - hh, -85.0), min(cy + hh, 85.0)

    def lat_rad(lat: float) -> float:
        s = max(min(math.sin(math.radians(lat)), 0.9999), -0.9999)
        rad_x2 = math.log((1 + s) / (1 - s)) / 2
        return max(min(rad_x2, math.pi), -math.pi) / 2

    def zoom_for(map_px: float, world_px: float, fraction: float) -> float:
        if fraction <= 0:
            return float(max_zoom)
        return math.log2(map_px / world_px / fraction)

    lat_fraction = (lat_rad(maxy) - lat_rad(miny)) / math.pi
    lng_fraction = (maxx - minx) / 360 if maxx > minx else 1.0

    lat_zoom = zoom_for(viewport_height, 256, lat_fraction)
    lng_zoom = zoom_for(viewport_width, 256, lng_fraction)
    return int(max(min_zoom, min(math.floor(lat_zoom), math.floor(lng_zoom), max_zoom)))


def _finest_level_zoom(hmap, fallback: int = 12) -> int:
    """The zoom to open a map at so its FINEST (highest-resolution) level
    is already visible, right at the threshold where zooming back out one
    more step would switch to the next-coarser level instead.

    2026-09-05, explicit user request: "The map startup zoom level should
    be the zoom level just before you change from the lowest census level
    to the next one that is higher. Right now it is a very low zoom level
    that does not correspond with that" -- "lowest" here means lowest IN
    THE HIERARCHY (block/blockgroup, the most granular geography, as
    opposed to `_coarsest_level_zoom`'s "lowest resolution"/coarsest
    reading), and "the next one that is higher" means the next COARSER
    level up the hierarchy (blockgroup -> tract, etc.) -- i.e. start
    zoomed IN, not out. ``hmap.levels`` is coarse-to-fine, so
    ``levels[-1]`` is the finest level; its band's LOWER bound is the
    first zoom at which it activates, so opening exactly there shows the
    finest level immediately without being any more zoomed in than
    necessary.
    """
    if not hmap.levels:
        return fallback
    band = hmap._manual_resolutions.get(hmap.levels[-1])
    if not band:
        return fallback
    return band[0]
