"""``MapLibreHierarchyMap``: one hierarchy as a MapLibre map."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from ...layers import get_layer_type
from ...folium.render import HierarchyMap, MAX_NATIVE_TILE_ZOOM

from .basemaps import (
    BASEMAP_STYLES,
    DEFAULT_BASEMAP,
    MAPLIBRE_CDN,
    MAPLIBRE_CSS_CDN,
    PMTILES_CDN,
    _TOPLEFT_CONTROLS_JS,
    _client_basemap_js,
    _custom_select_js,
)
from .zoom import (
    _bbox_fit_zoom,
)





# JS: the layers of `ids` that can hold a feature at a point right now -- visible, inside their zoom range and (chunked sources) whose bounds
# contain the point. queryRenderedFeatures over every layer of a nationwide page (thousands of chunk layers) costs 0.3-2 s per call; over
# these few, milliseconds. Used by hover, click and the pages' own centre lookups.
LIVE_LAYERS_JS = """window.__liveLayers = window.__liveLayers || function(m, ids, ll) {
      var z = m.getZoom(), out = [];
      if (ll && ll.wrap) ll = ll.wrap();
      for (var i = 0; i < ids.length; i++) {
        var L = m.getLayer(ids[i]); if (!L) continue;
        if (m.getLayoutProperty(ids[i], 'visibility') === 'none') continue;
        if (z < (L.minzoom || 0) || z >= (L.maxzoom == null ? 24 : L.maxzoom)) continue;
        if (ll) { var s = m.getSource(L.source), b = s && s.bounds; if (b && (ll.lng < b[0] || ll.lng > b[2] || ll.lat < b[1] || ll.lat > b[3])) continue; }
        out.push(ids[i]);
      }
      return out;
    };"""


def _default_popup_js(popup_fields: Optional[List[str]]) -> str:
    fields_json = json.dumps(popup_fields or [])
    return (
        "function(properties) {\n"
        f"  var fields = {fields_json};\n"
        "  if (!fields.length) { fields = Object.keys(properties).slice(0, 12); }\n"
        "  var html = '<table>';\n"
        "  fields.forEach(function(f) {\n"
        "    html += '<tr><td style=\"font-weight:600;padding-right:6px;\">' + f + "
        "'</td><td>' + properties[f] + '</td></tr>';\n"
        "  });\n"
        "  html += '</table>';\n"
        "  return html;\n"
        "}"
    )


class MapLibreHierarchyMap:
    """Renders an already-built :class:`HierarchyMap` via MapLibre GL JS + PMTiles.

    Args:
        hmap: A :class:`~geohierarchy.maps.folium.render.HierarchyMap` whose
            ``.build()`` has already been called (its per-level
            ``.pmtiles`` files must exist under ``hmap.tiles_dir``).
    """

    def __init__(self, hmap: HierarchyMap) -> None:
        """Wrap a built ``HierarchyMap`` (its ``tiles_dir`` must be set) for rendering."""
        if not hmap.tiles_dir:
            raise ValueError("hmap.tiles_dir must be set (and build() already run)")
        self.hmap = hmap

    # ------------------------------------------------------------------
    def _level_pmtiles_chunks(self, name: str) -> List[str]:
        """Return chunk file basenames (e.g. ``chunk_842a001ffffffff.pmtiles``)
        for ``name`` if it was tiled chunked (see
        ``geohierarchy.maps.folium.tiles.H3_CHUNK_ROW_THRESHOLD``), sorted
        for deterministic source ids across rebuilds. Empty list means the
        level was tiled as a single ``{name}.pmtiles`` file (the common
        case for every level under the chunking threshold).
        """
        level_dir = Path(self.hmap.tiles_dir) / name
        if not level_dir.is_dir():
            return []
        return sorted(p.name for p in level_dir.glob("chunk_*.pmtiles"))

    # ------------------------------------------------------------------
    def _sources_and_layers(
        self, tiles_dir_rel: str
    ) -> tuple[
        Dict[str, Any],
        List[Dict[str, Any]],
        Dict[str, str],
        Dict[str, List[str]],
        Dict[str, List[str]],
    ]:
        """Build MapLibre sources/layers for every level.

        A level tiled as a single ``{name}.pmtiles`` file (the default,
        common path) gets exactly one source (id == level name) and one
        layer per shape kind, unchanged from before.

        A level tiled in H3-res4 chunks (oversized levels only -- see
        `geohierarchy.maps.folium.tiles.H3_CHUNK_ROW_THRESHOLD`) instead
        gets one source *per chunk file* (id ``{name}__chunk{i}``) and one
        layer per chunk, all sharing the identical style/paint/filter
        config and the same ``source-layer: name`` (the MVT layer name
        inside every chunk file is still the plain level name -- so
        feature-state code keyed by source-layer doesn't need to change).
        N chunk sources/layers rendered together look like one continuous
        layer to the end user.

        Returns:
            ``(sources, layers, popup_js_by_level, level_source_ids, level_layer_ids)``
            where `level_source_ids`/`level_layer_ids` map each level name
            to *every* MapLibre source id / layer id generated for it
            (length 1 for an unchunked level, length N for a chunked one)
            -- callers that used to assume "the level name IS the source
            id" (recolor feature-state, popup/hover layer lists) now loop
            over these instead.
        """
        hmap = self.hmap
        zoom_ranges = hmap.resolve_zoom_ranges()
        sources: Dict[str, Any] = {}
        layers: List[Dict[str, Any]] = []
        popup_js_by_level: Dict[str, str] = {}
        level_source_ids: Dict[str, List[str]] = {}
        level_layer_ids: Dict[str, List[str]] = {}

        for name in hmap.levels:
            layer = hmap._layers[name]
            spec = get_layer_type(layer.layer_type)

            gdf = None
            if layer.style is not None:
                gdf = hmap.hierarchy.get_level(name)

            paint: Dict[str, Any] = dict(spec.default_paint)
            if layer.maplibre_paint is not None:
                paint.update(layer.maplibre_paint)
            elif layer.style is not None:
                paint.update(layer.style.maplibre_paint(kind=spec.kind, gdf=gdf))
            elif spec.kind == "polygon":
                paint.setdefault("fill-color", "#3388ff")
                paint.setdefault("fill-opacity", 0.4)
                paint.setdefault("fill-outline-color", "#333333")
            elif spec.kind == "circle":
                paint.setdefault("circle-color", "#3388ff")
                paint.setdefault("circle-opacity", 0.7)
            else:
                paint.setdefault("line-color", "#3388ff")
                paint.setdefault("line-width", 1)

            # Live-recolor plumbing: whenever a `computeAccess()`-style pass
            # sets a `access_override` feature-state entry (a color string)
            # on a fill/circle/line feature via `window.__setAccessOverride()`
            # (added below), it wins over the static/style-derived color --
            # with no source-data regeneration and no tile rebuild. Line
            # layers (streets) have no numeric access-score ramp of their
            # own (see `_maplibre_compute_access_js`'s docstring in
            # transitlos/map/build.py -- streets are highlighted with a
            # fixed color when "affected", not recolored along a ramp), but
            # they still need the coalesce-wrap so that highlight actually
            # has somewhere to land.
            color_prop = {
                "fill": "fill-color",
                "circle": "circle-color",
                "line": "line-color",
            }.get({"polygon": "fill", "circle": "circle", "line": "line"}[spec.kind])
            if color_prop and color_prop in paint:
                paint[color_prop] = [
                    "coalesce",
                    ["feature-state", "access_override"],
                    paint[color_prop],
                ]

            min_z, max_z = zoom_ranges[name]
            # Real bug fix (2026-09-05, live report: "with high zoom levels
            # circles deactivate"): the comment below (and `HierarchyMap`'s
            # own tile-build code) has always assumed MapLibre "transparently
            # overzooms" a vector source past its real tiled max -- true in
            # general, but MapLibre only does this when the SOURCE's own
            # `maxzoom` is declared; undeclared, it defaults to MapLibre's
            # own (much higher) internal default and requests tiles that
            # were never generated past `MAX_NATIVE_TILE_ZOOM` (18), getting
            # nothing back -- the layer visually disappears instead of
            # reusing/scaling the deepest real tile. `native_max_z` (the
            # same clamp `HierarchyMap.build()` itself applies before
            # tiling, see that module's `min(max_z, MAX_NATIVE_TILE_ZOOM)`)
            # is what actually got tiled, captured here BEFORE the
            # fallback-level widening below changes `max_z` for the STYLE
            # only (tiles for a fallback level are still only built for its
            # own narrow band, per `HierarchyMap.fallback_level`'s docstring).
            # 2026-09-25 bug fix (live report: "if development checkbox is
            # active those cells should always be visible regardless of
            # zoom level" -- reproduced: `development:h3_7_line` genuinely
            # rendered 0 features at zoom >= 13). This computation ignored
            # `layer.native_zoom_range` entirely and always assumed every
            # level was really tiled all the way to `MAX_NATIVE_TILE_ZOOM`
            # (18) -- true for most levels, but NOT for one explicitly
            # tiled to a shallower real max (e.g. the development overlay's
            # `native_zoom_range=(0, 12)`, a deliberate tile-count
            # optimization -- see that call site's own comment). The
            # SOURCE's declared `maxzoom` ended up wider (18) than the
            # PMTiles archive's real content (12), so MapLibre requested
            # genuinely nonexistent z13+ tiles instead of correctly
            # overzooming the last real z12 tile it already had -- the
            # layer silently rendered nothing past that point. Mirrors
            # Folium's own already-correct handling of this exact field
            # (`folium/render.py`'s `HierarchyMap.build()`, same pattern).
            if layer.native_zoom_range is not None:
                native_max_z = min(layer.native_zoom_range[1], MAX_NATIVE_TILE_ZOOM)
            else:
                native_max_z = min(max_z, MAX_NATIVE_TILE_ZOOM)
            if name == hmap.fallback_level:
                # Widen the STYLE layer's zoom filter only -- real tiles are
                # still only generated for this level's own narrow
                # `resolve_zoom_ranges()` band (`build()` is untouched);
                # MapLibre transparently overzooms (reuses/scales) the
                # deepest available tile for any zoom beyond a vector
                # source's real max, the same mechanism a raster basemap's
                # `maxzoom` relies on, so this needs no extra tiling. See
                # `HierarchyMap.fallback_level`'s docstring.
                max_z = 24
            gl_type = {"polygon": "fill", "circle": "circle", "line": "line"}[spec.kind]

            id_col = (
                hmap.hierarchy.id_cols.get(name)
                if hasattr(hmap.hierarchy, "id_cols")
                else None
            )

            chunk_files = self._level_pmtiles_chunks(name)
            if chunk_files:
                pairs = [
                    (f"{name}__chunk{i}", f"{name}/{fname}")
                    for i, fname in enumerate(chunk_files)
                ]
            else:
                pairs = [(name, f"{name}.pmtiles")]

            source_ids: List[str] = []
            layer_ids: List[str] = []
            for source_id, rel_pmtiles in pairs:
                pmtiles_url = f"pmtiles://{tiles_dir_rel}/{rel_pmtiles}"
                # `promoteId` swaps MapLibre's per-tile-local auto id
                # (unstable across tile/zoom boundaries -- the same
                # real-world feature can get a different id in each tile
                # it's clipped into) for the hierarchy's own stable id
                # column, which `write_level_tiles` already bakes into
                # every tile's properties (see `HierarchyMap.build()`).
                # This is what makes `setFeatureState()`-based recolor
                # (computeAccess() overrides, live hover) address the
                # *same* feature consistently no matter which tile/zoom
                # (or, for a chunked level, which chunk source) it's
                # currently rendered from.
                source_cfg: Dict[str, Any] = {
                    "type": "vector",
                    "url": pmtiles_url,
                    "maxzoom": native_max_z,
                }
                # tile template + bounds / zooms from the archive's own header: MapLibre then reads nothing until a tile of this source is
                # needed (a `url` source has its header fetched at start-up, visible or not -- thousands of requests on a nationwide page)
                from ..pmtiles_meta import lazy_source

                lazy = lazy_source(f"{tiles_dir_rel}/{rel_pmtiles}", Path(hmap.tiles_dir) / rel_pmtiles, native_max_z)
                if lazy is not None:
                    source_cfg = {"type": "vector", **lazy}
                if id_col:
                    source_cfg["promoteId"] = {name: id_col}
                sources[source_id] = source_cfg
                source_ids.append(source_id)

                gl_layer_id = (
                    f"{name}_{gl_type}"
                    if source_id == name
                    else f"{name}_{gl_type}__{source_id.rsplit('__', 1)[-1]}"
                )
                gl_layer = {
                    "id": gl_layer_id,
                    "type": gl_type,
                    "source": source_id,
                    # Same plain level name in every chunk's MVT layer --
                    # NOT chunk-specific -- so existing feature-state code
                    # keyed by source-layer doesn't need to change.
                    "source-layer": name,
                    "minzoom": min_z,
                    "maxzoom": min(
                        max_z + 1, 24
                    ),  # MapLibre style maxzoom must be <=24, and is exclusive vs. Folium's inclusive
                    "paint": paint,
                }
                layers.append(gl_layer)
                layer_ids.append(gl_layer_id)

            level_source_ids[name] = source_ids
            level_layer_ids[name] = layer_ids

            # 2026-08-xx bug fix (user report, live Concepcion/Guadalajara
            # maps): `fallback_level` used to mean a SYNTHETIC residual
            # shape (the coarsest level's geometry minus every finer
            # level's polygons, via `set_fallback_level` -- see its
            # docstring at the time), so clicking it opened a nonsensical
            # popup for a sliver that was never a real administrative or h3
            # unit. That synthetic-geometry substitution was removed
            # 2026-08-30 (see `transitlos.map.build.build_city_map`'s
            # census-map construction comment) and `set_fallback_level`
            # went unused until 2026-09-01, when it was restored for a
            # different purpose: `name` here is now always a REAL,
            # unmodified census level (e.g. Mexico's ageb) reused as a
            # gap-filling backdrop for the next-finer level's real coverage
            # holes, not a synthetic shape -- every pixel it draws, whether
            # in its own native zoom band or overzoomed as a backdrop, is a
            # real administrative unit with real attributes. Popups are
            # therefore left enabled unconditionally again (`spec.interactive`
            # alone decides, matching every other level).
            if spec.interactive:
                popup_js_by_level[name] = layer.popup_js or _default_popup_js(
                    layer.popup_fields
                )

        return sources, layers, popup_js_by_level, level_source_ids, level_layer_ids

    # ------------------------------------------------------------------
    def build_html(
        self,
        basemap: Union[str, Dict[str, Any]] = DEFAULT_BASEMAP,
        title: str = "Map",
    ) -> str:
        """Return the complete self-contained MapLibre HTML document (as a string).

        The PMTiles ``pmtiles://`` protocol is registered via
        ``maplibregl.addProtocol`` per the user's spec; tile URLs are
        relative to the output HTML file's own directory (same convention
        Folium's output uses), so this HTML must be saved next to
        ``hmap.tiles_dir`` (see :meth:`save`).

        Args:
            basemap: Basemap name or spec.
            title: Page title.
        """
        hmap = self.hmap
        tiles_dir_name = Path(hmap.tiles_dir).name
        sources, layers, popup_js_by_level, level_source_ids, level_layer_ids = (
            self._sources_and_layers(tiles_dir_name)
        )

        bm = (
            BASEMAP_STYLES.get(basemap, basemap)
            if isinstance(basemap, str)
            else basemap
        )
        if "type" not in bm:
            bm = dict(bm)
            bm["type"] = "raster" if "tiles" in bm else "vector-style"
        # The basemap itself is no longer baked into the initial style
        # object -- both raster and vector-style basemaps are now added by
        # `_client_basemap_js`'s `__applyBasemap()` right after the map is
        # constructed (a vector style's sources/layers can't be represented
        # by this single dict-literal `sources`/`layers` pair anyway; see
        # that function's docstring). `all_layers[0]`'s id (if any) is
        # still the insertion point so the basemap always ends up stacked
        # below every real data layer.
        all_layers = layers

        bounds = hmap.hierarchy.level_bounds(hmap.levels[0])
        center = [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2]
        # 2026-09-06, explicit user request -- see `_bbox_fit_zoom`'s own
        # docstring: as zoomed IN as possible while the whole AOI still
        # fits, not a fixed value tied to whichever census level is finest.
        initial_zoom = _bbox_fit_zoom(bounds)
        # Companion "covers the AOI and much more area" zoom (explicit user
        # request) -- `code.combined_map` reads this (via `__overviewExitZoom`
        # below) as the threshold for dropping back from this city's own map
        # to the all-cities overview when the user zooms out; `pad_factor=8`
        # fits a box 8x this AOI's own extent, i.e. a deliberately much
        # lower zoom than `initial_zoom`, not just one step lower.
        overview_exit_zoom = _bbox_fit_zoom(bounds, pad_factor=8.0)

        style_obj = {"version": 8, "sources": sources, "layers": all_layers}
        basemap_before_id_json = (
            json.dumps(all_layers[0]["id"]) if all_layers else "null"
        )
        basemap_bootstrap_js = _client_basemap_js(
            {"__initial": bm},
            "__initial",
            basemap_before_id_json,
            with_controls=False,
        )

        interactive_layer_ids = [
            layer_id for name in popup_js_by_level for layer_id in level_layer_ids[name]
        ]
        # Build a JS lookup: layer id -> popup fn, and register click/hover handlers.
        # Every chunk source's layer id (if the level is chunked) maps to
        # the same popup fn, since the level's popup config doesn't vary
        # per chunk.
        popup_lookup_entries = []
        for name, popup_js in popup_js_by_level.items():
            for layer_id in level_layer_ids[name]:
                popup_lookup_entries.append(f"{json.dumps(layer_id)}: {popup_js}")
        popup_lookup_js = "{\n" + ",\n".join(popup_lookup_entries) + "\n}"

        # Level -> list of MapLibre source ids map, used by the recolor API
        # below. Normally a single-element list (source id == level name);
        # for a level tiled in H3-res4 chunks (see
        # `geohierarchy.maps.folium.tiles.H3_CHUNK_ROW_THRESHOLD`), one
        # entry per chunk source -- the override/clear calls below loop
        # over all of them so a chunked level still behaves like one
        # continuous recolorable layer to callers.
        recolorable_source_ids = {
            name: level_source_ids[name]
            for name in hmap.levels
            if get_layer_type(hmap._layers[name].layer_type).kind
            in ("polygon", "circle")
        }
        recolor_js = f"""
    // Live recolor API (scenario editor / computeAccess() hook): set or
    // clear a per-feature color override via MapLibre feature-state, so a
    // recompute can repaint affected hexagons/geoids without touching
    // source data or rebuilding tiles. `level` is a hierarchy level name
    // (e.g. 'hexagons_r8', 'census_blockgroup'); `featureId` must match the
    // level's promoted id column (see `hierarchy.id_cols`). A chunked
    // level's feature lives in exactly one chunk source, but since we
    // don't know which one without a lookup, the override is applied to
    // every chunk source for that level -- harmless no-ops on sources that
    // don't have the feature loaded.
    window.__mapLevelSources = {json.dumps(recolorable_source_ids)};
    window.__hasMapLevel = function(level) {{
      return level in window.__mapLevelSources;
    }};
    window.__setAccessOverride = function(level, featureId, colorHex) {{
      if (!(level in window.__mapLevelSources)) return false;
      window.__mapLevelSources[level].forEach(function(srcId) {{
        map.setFeatureState({{source: srcId, sourceLayer: level, id: featureId}}, {{access_override: colorHex}});
      }});
      return true;
    }};
    window.__clearAccessOverride = function(level, featureId) {{
      if (!(level in window.__mapLevelSources)) return false;
      window.__mapLevelSources[level].forEach(function(srcId) {{
        map.removeFeatureState({{source: srcId, sourceLayer: level, id: featureId}}, 'access_override');
      }});
      return true;
    }};
    window.__clearAllAccessOverrides = function(level) {{
      if (!(level in window.__mapLevelSources)) return;
      window.__mapLevelSources[level].forEach(function(srcId) {{
        map.removeFeatureState({{source: srcId, sourceLayer: level}}, 'access_override');
      }});
    }};
"""

        interaction_js = f"""
    {recolor_js}
    const popupFns = {popup_lookup_js};
    const interactiveLayerIds = {json.dumps(interactive_layer_ids)};
    {LIVE_LAYERS_JS}
    // `maxWidth` explicit (2026-09-01, live user report): MapLibre's own
    // default (240px) was clamping this popup well below the 480px the
    // shape popup's own inner content (`_shape_popup_js` in transitLOS,
    // widened for exactly this table) already asks for -- the click popup
    // for hexagons/circles/census shapes was cramped regardless of the
    // inner CSS. 600px leaves margin around the 560px content.
    const popup = new maplibregl.Popup({{closeButton: true, closeOnClick: true, maxWidth: '600px'}});

    map.on('click', function(e) {{
      // Bug fix (user report): clicking a stop marker must never ALSO pop
      // open this shape (hex/circle/census) popup underneath it. MapLibre
      // dispatches every registered 'click' listener for a click
      // regardless of layer order or `preventDefault`/`stopPropagation`
      // (see `Evented.fire` -- it loops every listener unconditionally),
      // so a plain ordering/`stopPropagation` fix can't work here across
      // this module and whatever else (e.g. transitlos.map.build's stop
      // markers) also registers its own 'click' listener on the same
      // `map`. Instead, callers that own a higher-priority point layer
      // (stop markers, drawn-route vertices, ...) publish their layer ids
      // on `window.__mapClickPriorityLayers`; checked here, at click time,
      // so it works regardless of which module's JS happens to load/run
      // first.
      // Bug fix (user report): the route-draw editor's own click handler
      // (`_route_draw_html_js`) must take priority over this popup while
      // it's actively adding/moving/deleting a stop or node -- otherwise
      // clicking a hexagon/census polygon (or an existing stop) to place
      // an edit also popped this info popup open underneath the editor.
      if (window.__routeEditorMode && window.__routeEditorMode !== 'idle') return;
      const priorityLayers = (window.__mapClickPriorityLayers || []).filter((id) => map.getLayer(id));
      if (priorityLayers.length && map.queryRenderedFeatures(e.point, {{layers: priorityLayers}}).length) {{
        return;
      }}
      // No cell/hexagon popups at very low zoom (e.g. the whole-country view): cells are sub-pixel there.
      if (map.getZoom() < (window.__minCellPopupZoom != null ? window.__minCellPopupZoom : 6)) return;
      const features = (function(ls) {{ return ls.length ? map.queryRenderedFeatures(e.point, {{layers: ls}}) : []; }})(window.__liveLayers(map, interactiveLayerIds, e.lngLat));
      if (!features.length) return;
      const f = features[0];
      // A page can take over the click popup (transitlos: always the H3 res-7 cell under the point, with percentiles).
      if (window.__openCellPopup && window.__openCellPopup(e.lngLat.lng, e.lngLat.lat, {{feature: f}})) return;
      const fn = popupFns[f.layer.id];
      const html = fn ? fn(f.properties) : JSON.stringify(f.properties);
      popup.setLngLat(e.lngLat).setHTML(html).addTo(map);
    }});

    let hoveredId = null;
    let hoveredLayer = null;
    map.on('mousemove', function(e) {{
      if (!map.isStyleLoaded()) return;
      const features = (function(ls) {{ return ls.length ? map.queryRenderedFeatures(e.point, {{layers: ls}}) : []; }})(window.__liveLayers(map, interactiveLayerIds, e.lngLat));
      map.getCanvas().style.cursor = features.length ? 'pointer' : '';
      if (hoveredId !== null && hoveredLayer) {{
        map.setFeatureState({{source: hoveredLayer, id: hoveredId}}, {{hover: false}});
      }}
      if (features.length) {{
        hoveredLayer = features[0].source;
        hoveredId = features[0].id;
        if (hoveredId !== undefined && hoveredId !== null) {{
          map.setFeatureState({{source: hoveredLayer, id: hoveredId}}, {{hover: true}});
        }}
      }} else {{
        hoveredId = null;
        hoveredLayer = null;
      }}
    }});
"""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <link rel="stylesheet" href="{MAPLIBRE_CSS_CDN}">
  <script src="{MAPLIBRE_CDN}"></script>
  <script src="{PMTILES_CDN}"></script>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    html, body {{ width: 100%; height: 100%; }}
    #map {{ width: 100%; height: 100%; }}
    .maplibregl-popup-content table {{ font-size: 12px; }}
  </style>
</head>
<body>
  {_custom_select_js()}
  <div id="map"></div>
  <script>
    const protocol = new pmtiles.Protocol();
    maplibregl.addProtocol('pmtiles', protocol.tile);

    const map = new maplibregl.Map({{
      container: 'map',
      style: {json.dumps(style_obj)},
      center: {json.dumps(center)},
      zoom: {initial_zoom},
      maxZoom: 24,
      // Slightly higher render resolution than the device default (sharper lines / text / icons).
      pixelRatio: Math.min(3, Math.max(1.5, (window.devicePixelRatio || 1) * 1.25)),
      // The OSM/OpenMapTiles attribution is added below as a compact (collapsed, click to expand) control.
      attributionControl: false,
    }});
    window.__map = map;
    // Exposed on `window` (2026-09-01, for `code.combined_map`'s zoom-based
    // overview<->city auto-switch): `const map` alone is only reachable
    // from code inside this same `<script>` block. The combined page reads
    // a per-city `map.html`'s live zoom via same-origin
    // `iframe.contentWindow.__mainMap.getZoom()`/`.on('zoomend', ...)` to
    // know when to drop back to its own all-cities overview map.
    window.__mainMap = map;
    // 2026-09-06, explicit user request -- `code.combined_map` reads this
    // (regex-parsed straight out of the saved HTML, same as `zoom: N`
    // above) as the zoom threshold for dropping back to the all-cities
    // overview when zooming out of this city; see `_bbox_fit_zoom`'s
    // `pad_factor` comment for why it's deliberately much lower than the
    // map's own startup zoom, not just one step lower.
    window.__overviewExitZoom = {overview_exit_zoom};
    {_TOPLEFT_CONTROLS_JS}
    {basemap_bootstrap_js}
    {interaction_js}
  </script>
</body>
</html>
"""
        return html

    # ------------------------------------------------------------------
    def save(
        self,
        path: str,
        basemap: Union[str, Dict[str, Any]] = DEFAULT_BASEMAP,
        title: str = "Map",
    ) -> str:
        """Write the MapLibre HTML to ``path``.

        ``path`` must be a sibling of ``hmap.tiles_dir`` (same directory),
        matching the relative ``pmtiles://<tiles_dir_name>/<level>.pmtiles``
        URLs baked into the generated HTML -- exactly the convention
        Folium's own ``HierarchyMap.save()`` output already relies on for
        its XYZ tile URLs.

        Args:
            path: HTML file to write, next to ``hmap.tiles_dir``.
            basemap: Basemap name or spec.
            title: Page title.

        Returns:
            The written path.
        """
        html = self.build_html(basemap=basemap, title=title)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        return str(out)


def save_maplibre(
    hmap: HierarchyMap,
    path: str,
    basemap: Union[str, Dict[str, Any]] = DEFAULT_BASEMAP,
    title: str = "Map",
) -> str:
    """Convenience wrapper: ``save_maplibre(hmap, "map_maplibre.html")``.

    Args:
        hmap: A built :class:`~geohierarchy.maps.folium.render.HierarchyMap`.
        path: HTML file to write.
        basemap: Basemap name or spec.
        title: Page title.

    Returns:
        The written path.
    """
    return MapLibreHierarchyMap(hmap).save(path, basemap=basemap, title=title)
