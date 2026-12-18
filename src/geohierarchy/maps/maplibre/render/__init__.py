"""MapLibreHierarchyMap: render a HierarchyMap's PMTiles via MapLibre GL JS.

This is the MapLibre counterpart to
:class:`geohierarchy.maps.folium.render.HierarchyMap`, targeting *base-layer
parity* with it: same zoom-banded levels, same
:class:`~geohierarchy.maps.folium.style.ColorSpec` coloring, same
click-popup/hover interactivity -- sourced from the exact same per-level
``.pmtiles`` files ``HierarchyMap.build()`` already writes (no separate
tile-generation step). It deliberately does NOT attempt to port the full
Folium scenario editor or stats panel (route drawing, grade-separation
paint mode, Distribution/Regression/ANOVA tabs, live
``window.__h3AccessOverrides`` recolor) -- Folium keeps sole ownership of
that until a later pass; see ``transitlos/map/build.py``.

Which MapLibre layer *type* (fill/circle/line) a given hierarchy level
gets, and whether it's interactive, comes from the modular registry in
:mod:`geohierarchy.maps.layers` via each level's
``MapLayer.layer_type`` -- adding a new layer type there (e.g. building
footprints) does not require touching this renderer."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from ...layers import get_layer_type
from ...folium.render import HierarchyMap, MAX_NATIVE_TILE_ZOOM
from .basemaps import (  # noqa: F401
    BASEMAP_LABELS,
    BASEMAP_STYLES,
    DEFAULT_BASEMAP,
    MAPLIBRE_CDN,
    MAPLIBRE_CSS_CDN,
    PMTILES_CDN,
    _TOPLEFT_CONTROLS_JS,
    _client_basemap_js,
    _custom_select_js,
    _extract_score_interpolator,
)
from .hierarchy_map import (  # noqa: F401
    LIVE_LAYERS_JS,
    MapLibreHierarchyMap,
    _default_popup_js,
    save_maplibre,
)
from .js_files import (  # noqa: F401
    _JS_DIR,
    _js_file,
    _js_template,
)
from .multi_map import (  # noqa: F401
    save_multi_maplibre,
)
from .route_draw import (  # noqa: F401
    _route_draw_html_js,
)
from .zoom import (  # noqa: F401
    _bbox_fit_zoom,
    _coarsest_level_zoom,
    _finest_level_zoom,
)
