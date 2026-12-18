"""``save_multi_maplibre``: several hierarchies in one page."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from ...folium.render import HierarchyMap

from .basemaps import (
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
from .hierarchy_map import (
    LIVE_LAYERS_JS,
    MapLibreHierarchyMap,
)
from .js_files import (
    _js_file,
    _js_template,
)
from .route_draw import (
    _route_draw_html_js,
)
from .zoom import (
    _bbox_fit_zoom,
)




def save_multi_maplibre(
    multi,
    path: str,
    basemap: Union[str, Dict[str, Any]] = DEFAULT_BASEMAP,
    title: str = "Map",
    radius_field_domains: Optional[Dict[str, tuple]] = None,
    opacity_field_domains: Optional[Dict[str, tuple]] = None,
    circle_fields: Optional[List[str]] = None,
    opacity_fields: Optional[List[str]] = None,
    default_circle_field: Optional[str] = None,
    field_labels: Optional[Dict[str, str]] = None,
    radius_field_domains_by_res: Optional[Dict[int, Dict[str, tuple]]] = None,
    circle_zoom_bands: Optional[Dict[int, tuple]] = None,
    special_group_levels: Optional[List[str]] = None,
    special_group_level_labels: Optional[Dict[str, str]] = None,
    special_group_name: str = "special",
    special_group_fallback_level: Optional[str] = None,
    special_group_fallback_zoom: int = 5,
) -> str:
    """Render a :class:`~geohierarchy.maps.folium.render.MultiHierarchyMap` via MapLibre.

    Combines every named/overlay group's sources+layers into one MapLibre
    style (each group's layer ids namespaced ``{group}:{level}_{gltype}``,
    matching :class:`MapLibreHierarchyMap`'s per-level id convention so
    popup/hover lookups stay correct within a group), and adds a small
    HTML/JS layer switcher: named groups as radio buttons (mutually
    exclusive, mirroring Folium's ``FeatureGroup(overlay=False)``
    semantics), overlay groups as checkboxes.

    `radius_field_domains`/`opacity_field_domains`/`circle_fields`/
    `opacity_fields`/`default_circle_field` (all optional, round-11 port of
    Folium's `_control_panel_html`'s "Circle size by"/"Hex/circle/census
    opacity"/"Opacity by"/"Contrast" controls -- see
    `transitlos.map.build._control_panel_js`/`_opacity_helper_js` for the
    formulas being matched):
      - when `radius_field_domains`/`circle_fields` are given, a "Circle
        size by" dropdown is added; changing it rebuilds the
        `_circle_radius_expr`-shaped interpolate expression client-side and
        applies it via `map.setPaintProperty(id, 'circle-radius', ...)` to
        every circle-type layer this call produced (only circle/point
        levels have a `circle-radius` paint property at all, so this never
        touches fill/line layers).
      - `opacity_field_domains`/`opacity_fields` add an "Opacity by"
        dropdown + "Contrast" slider, applying a data-driven
        `fill-opacity`/`circle-opacity` expression (gamma-shaped by
        contrast, exactly mirroring `opacityFromField`'s formula) to every
        fill/circle layer this call produced.
      - a "Hex/circle/census opacity" slider is always added (even with no
        fields passed) as a flat multiplier on top of whichever opacity
        rule (flat 0.75 baseline, or the opacity-by-field expression above)

    `field_labels`: optional `{column: display text}` map for the "Circle
    size by"/"Opacity by" `<option>` text -- e.g. `{"inegi_unemployment_rate":
    "Unemployment rate (%)"}`. This module is renderer-agnostic and has no
    concept of any study's naming conventions, so it never derives a display
    name itself; a field missing from this map (or the map being omitted
    entirely) falls back to the raw column name, unchanged from before.
        is currently active -- same "boost/fade on top of, not instead of"
        relationship Folium's own slider has.

    `special_group_levels` (2026-09-29, explicit user request: place/
    congressional-district/state-legislative-district/school-district-style
    levels are PEERS, not a coarse-to-fine zoom-banded hierarchy the way
    census admin levels are -- the default census dropdown auto-switches
    levels purely by zoom, but these "special" levels must require an
    explicit, manual pick instead). When given, names every level (within
    the named group `special_group_name`, default `"special"`) that should
    NOT all render simultaneously just because their `HierarchyMap` gives
    them an always-eligible zoom range -- only `special_group_levels[0]`
    starts visible, and a new dropdown (shown only while that group is the
    active shape) lets the user explicitly switch which ONE level's layers
    are visible, via `map.setLayoutProperty(..., 'visibility', ...)` on
    that level's own layer ids (`group_level_layer_ids`) -- the exact same
    mechanism the named-group radio buttons already use one level up,
    just scoped to layers within one group instead of whole groups.
    `special_group_level_labels` gives the dropdown's `<option>` text
    (falls back to the raw level name). Omitting `special_group_levels`
    (the default) leaves every other named group's behavior byte-for-byte
    unchanged -- this is purely additive.

    `special_group_fallback_level`/`special_group_fallback_zoom`: when set (a
    level named in `special_group_levels`, e.g. the states layer), picking any
    OTHER special level shows this fallback level below
    `special_group_fallback_zoom` and the picked level only from that zoom up
    (zoom ranges switched at runtime); picking the fallback level itself shows
    it at every zoom.

    `radius_field_domains_by_res`/`circle_zoom_bands` (2026-09-05, real bug
    fix -- "circle size legend does not change with zoom"): `radius_field_domains`
    above is a single FLAT domain, and `__applyCircleRadius` used to apply
    it to EVERY circle layer id -- every H3 resolution's circles -- with
    the SAME expression, unconditionally, on page load. This silently
    overwrote each resolution's own correctly-domain-calibrated static
    paint (`transitlos.map.build._score_maplibre_paint`, already computed
    per resolution) with one flat domain sized for whichever resolution's
    data happened to be passed in, the moment the page loaded -- so circle
    sizes (and the legend numbers) never actually varied by resolution/zoom
    in practice, confirmed live on Boston. When given, each circle layer's
    id is parsed for its H3 resolution (`h3_(\\d+)` in the layer id) and
    looked up in `radius_field_domains_by_res` for ITS OWN domain instead
    of the flat one; `circle_zoom_bands` (resolution -> `(minZoom, maxZoom)`)
    lets the legend TEXT pick the domain matching the map's current zoom.
    Both optional and additive -- omitting them keeps the old flat-domain
    behavior for a caller that doesn't pass them.

    Args:
        multi: A built :class:`~geohierarchy.maps.folium.render.MultiHierarchyMap`.
        path: HTML file to write.
        basemap: Basemap name or spec.
        title: Page title.
        radius_field_domains: ``{field: (min, max)}`` for the "Circle size by" control.
        opacity_field_domains: ``{field: (min, max)}`` for the "Opacity by" control.
        circle_fields: Fields offered in "Circle size by".
        opacity_fields: Fields offered in "Opacity by".
        default_circle_field: Field selected first in "Circle size by".
        field_labels: ``{field: display text}`` for those dropdowns.
        radius_field_domains_by_res: ``{H3 resolution: {field: (min, max)}}``: per-resolution circle domains.
        circle_zoom_bands: ``{H3 resolution: (min zoom, max zoom)}`` of each resolution's circles.
        special_group_levels: Levels of the special group shown one at a time (picked by hand, not by zoom).
        special_group_level_labels: ``{level: display text}`` for the special-level dropdown.
        special_group_name: Name of the special group.
        special_group_fallback_level: Special level shown below ``special_group_fallback_zoom`` while another special level is picked.
        special_group_fallback_zoom: Zoom below which the fallback level is shown.

    Returns:
        The written path.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_dir = out.parent

    all_sources: Dict[str, Any] = {}
    all_layers: List[Dict[str, Any]] = []
    popup_lookup_entries: List[str] = []
    group_layer_ids: Dict[str, List[str]] = {}
    interactive_layer_ids: List[str] = []
    # source name ("group:level") -> (column, stops) for every layer whose
    # color is a numeric-column interpolate expression -- lets the
    # scenario-editor computeAccess() port (transitLOS-side) turn a
    # recomputed score back into the exact tile color via
    # `window.__colorForValue`, see `_extract_score_interpolator`.
    score_interpolators: Dict[str, tuple[str, List[List[Any]]]] = {}
    # Logical "{group}:{level}" -> every real MapLibre source id backing it
    # (length 1 unless the level was tiled in H3-res4 chunks -- see
    # `geohierarchy.maps.folium.tiles.H3_CHUNK_ROW_THRESHOLD`). The
    # recolor API below (and `CENSUS_LEVEL`/`STREETS_LEVEL`-style JS
    # constants in transitlos/map/build.py) address levels by this logical
    # name, so a chunked level still behaves like one continuous
    # recolorable layer to callers.
    group_level_source_ids: Dict[str, List[str]] = {}
    # Parallel to `group_level_source_ids`, but LAYER ids (what
    # `map.setLayoutProperty` needs) rather than source ids -- populated
    # for every group, but only actually consumed by the manual
    # per-level toggle below (`special_group_levels`). Kept generic
    # (not special-cased to one group name) since any named group could
    # plausibly want this later.
    group_level_layer_ids: Dict[str, List[str]] = {}

    def _add_group(group_name: str, hmap: HierarchyMap, visible: bool) -> None:
        rel_tiles_dir = os.path.relpath(Path(hmap.tiles_dir).resolve(), out_dir)
        sub = MapLibreHierarchyMap(hmap)
        sources, layers, popup_js_by_level, level_source_ids, level_layer_ids = (
            sub._sources_and_layers(rel_tiles_dir)
        )
        layer_ids: List[str] = []
        for src_name, src in sources.items():
            all_sources[f"{group_name}:{src_name}"] = src
        for name, sids in level_source_ids.items():
            group_level_source_ids[f"{group_name}:{name}"] = [
                f"{group_name}:{sid}" for sid in sids
            ]
        seen_interp_for_level: set = set()
        for gl_layer in layers:
            gl_layer = dict(gl_layer)
            source_id = gl_layer["source"]
            full_source = f"{group_name}:{source_id}"
            # Plain level name -- NOT chunk-suffixed, since `source-layer`
            # is deliberately the same across every chunk of a level (see
            # `_sources_and_layers`).
            level_name = gl_layer["source-layer"]
            logical = f"{group_name}:{level_name}"
            # Round 18: `line-color` included too -- streets (`street_overlay`
            # layers) ARE colored by a real numeric score
            # (`_score_maplibre_paint("line", score_col, ...)`, see
            # `build_city_map`), same coalesce(feature-state, interpolate)
            # shape as fill/circle layers now that `_sources_and_layers` also
            # wraps line-color (see that method) -- so streets get a genuine
            # value-derived override color via `window.__colorForValue`,
            # not just a flat highlight.
            for color_prop in ("fill-color", "circle-color", "line-color"):
                paint_val = gl_layer.get("paint", {}).get(color_prop)
                if (
                    isinstance(paint_val, list)
                    and paint_val[:1] == ["coalesce"]
                    and len(paint_val) == 3
                ):
                    found = _extract_score_interpolator(paint_val[2])
                    # Every chunk of a level shares the identical paint
                    # expression, so only the first chunk's interpolator is
                    # kept per logical level (avoids redundant overwrites).
                    if found and logical not in seen_interp_for_level:
                        score_interpolators[logical] = found
                        seen_interp_for_level.add(logical)
            gl_layer["id"] = f"{group_name}:{gl_layer['id']}"
            gl_layer["source"] = full_source
            gl_layer["layout"] = {"visibility": "visible" if visible else "none"}
            all_layers.append(gl_layer)
            layer_ids.append(gl_layer["id"])
            group_level_layer_ids.setdefault(f"{group_name}:{level_name}", []).append(
                gl_layer["id"]
            )
        group_layer_ids[group_name] = layer_ids
        for level_name, popup_js in popup_js_by_level.items():
            for layer_id in level_layer_ids[level_name]:
                full_layer_id = f"{group_name}:{layer_id}"
                popup_lookup_entries.append(f"{json.dumps(full_layer_id)}: {popup_js}")
                interactive_layer_ids.append(full_layer_id)

    for group_name, hmap in multi.named_hierarchy_maps.items():
        _add_group(group_name, hmap, visible=(group_name == multi.default))
    for group_name, hmap in multi.overlay_hierarchy_maps.items():
        _add_group(group_name, hmap, visible=multi.overlay_show.get(group_name, True))

    # `special_group_levels`: override the whole-group visibility `_add_group`
    # just set -- every level in this group has an always-eligible zoom
    # range (see this function's own docstring), so left alone they'd all
    # render stacked on top of each other the instant the group itself is
    # visible. Only the first listed level starts visible; the dropdown
    # built below switches which ONE is, same `setLayoutProperty` mechanism,
    # scoped one level deeper than the group-level radio buttons.
    if special_group_levels:
        for level in special_group_levels[1:]:
            for layer_id in group_level_layer_ids.get(
                f"{special_group_name}:{level}", []
            ):
                for gl_layer in all_layers:
                    if gl_layer["id"] == layer_id:
                        gl_layer["layout"] = {"visibility": "none"}

    # Item 3/4 (round 11): every fill/circle layer this call produced (hex,
    # circle, census levels -- never streets/development, which are lines,
    # so `line` layers are naturally excluded) is a target for the "Hex/
    # circle/census opacity" slider and, when a field is selected, the
    # "Opacity by" data-driven expression. Circle-type layers additionally
    # get "Circle size by". Built here (not inline in the f-string below)
    # since `all_layers` is only fully populated after both `_add_group`
    # loops above finish.
    shape_layer_id_types: Dict[str, str] = {
        gl_layer["id"]: gl_layer["type"]
        for gl_layer in all_layers
        if gl_layer["type"] in ("fill", "circle")
    }
    circle_layer_ids: List[str] = [
        gl_layer["id"] for gl_layer in all_layers if gl_layer["type"] == "circle"
    ]

    # The basemap (raster OR vector-style) is no longer baked into the
    # initial style object -- it's added client-side by
    # `_client_basemap_js`'s `__applyBasemap()` right after map creation,
    # same as the single-group `build_html` path above (see that function's
    # comment and `_client_basemap_js`'s docstring for why: an OpenFreeMap
    # vector style can't be represented as this dict-literal's single
    # `sources`/`layers` pair).
    first = next(iter(multi.named_hierarchy_maps.values()))
    bounds = first.hierarchy.level_bounds(first.levels[0])
    center = [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2]
    # The DEFAULT group (not necessarily `first`, which is just whichever
    # group was added first) decides the initial zoom, since that's the
    # group actually visible on load -- census when available (coarsest
    # level = simplest choropleth, fastest to load), else hexagons.
    default_hmap = multi.named_hierarchy_maps.get(multi.default, first)
    default_bounds = default_hmap.hierarchy.level_bounds(default_hmap.levels[0])
    # 2026-09-06, explicit user request -- see `_bbox_fit_zoom`'s docstring
    # and the matching comment at the single-group call site above.
    initial_zoom = _bbox_fit_zoom(default_bounds)
    overview_exit_zoom = _bbox_fit_zoom(default_bounds, pad_factor=8.0)

    style_obj = {"version": 8, "sources": all_sources, "layers": all_layers}
    popup_lookup_js = "{\n" + ",\n".join(popup_lookup_entries) + "\n}"

    # Small per-group icons so the switcher isn't plain radio/checkbox text --
    # real reported gap ("layer control icons ... are different from the
    # original"). Folium itself has no per-layer-type icon set to match (its
    # own layer control is native-Leaflet text, see round-8-followup notes),
    # so these are a lightweight, recognizable mnemonic per shape/overlay
    # kind (matched by substring on the group name) rather than a port of
    # anything Folium renders.
    _GROUP_ICONS = [
        ("hex", "⬡"),  # ⬡ hexagon
        ("circ", "●"),  # ● circle
        ("census", "▦"),  # ▦ tiled square (census/GEOID polygons)
        ("street", "\U0001f6e3️"),  # 🛣️ road
        ("develop", "\U0001f3d7️"),  # 🏗️ construction/development overlay
    ]

    def _group_icon(group_name: str) -> str:
        lower = group_name.lower()
        for key, icon in _GROUP_ICONS:
            if key in lower:
                return icon
        return "□"  # ▢ generic fallback

    named_radio_html = "\n".join(
        f'<label><input type="radio" name="__base_group" value="{g}"'
        f'{" checked" if g == multi.default else ""}> {_group_icon(g)} {g}</label><br>'
        for g in multi.named_hierarchy_maps
    )
    # 2026-09-01 (explicit user request: "an option to select none so no
    # hexagons no circles and no census just nothing"): an extra radio with
    # no matching key in `namedGroupLayers` -- the change handler below
    # already does `setGroupVisible(namedGroupLayers[g], g === el.value)`
    # for every real group, so `el.value === 'none'` alone (true for no
    # real group) hides all of them with no special-case JS needed.
    named_radio_html += '\n<label><input type="radio" name="__base_group" value="none"> □ None</label><br>'
    # Manual per-level picker for `special_group_levels` -- only meaningful
    # (and only shown, via the JS below) while `special_group_name` is the
    # active named group.
    special_level_select_html = ""
    if special_group_levels:
        _special_labels = special_group_level_labels or {}
        special_options = "\n".join(
            f'<option value="{lvl}">{_special_labels.get(lvl, lvl)}</option>'
            for lvl in special_group_levels
        )
        special_level_select_html = f"""
<div id="specialLevelRow" style="display:none;margin-top:4px;">
  <select id="specialLevelSelect" style="width:100%;">
    {special_options}
  </select>
</div>
"""
    overlay_checkbox_html = "\n".join(
        f'<label><input type="checkbox" name="__overlay_group" value="{g}"'
        f'{" checked" if multi.overlay_show.get(g, True) else ""}> {_group_icon(g)} {g}</label><br>'
        for g in multi.overlay_hierarchy_maps
    )

    # Basemap switcher/opacity/B&W controls (deferred item 1/2 from round-10
    # audit -- Folium's `_control_panel_html` has a background-map dropdown,
    # a basemap-opacity slider, and a "Black & white basemap" checkbox
    # (`transitlos/map/build.py` lines ~1495-1560); MapLibre had one fixed
    # basemap and no controls at all. Now also handles OpenFreeMap-style
    # vector basemaps, not just raster ones -- see `_client_basemap_js`'s
    # docstring for the removal-tracking/opacity-approximation/B&W-disable
    # design that makes both basemap shapes swappable in every direction
    # without breaking the overlay layers stacked on top of "the basemap".
    _first_overlay_layer_id = all_layers[0]["id"] if all_layers else None
    basemap_options_html = "\n".join(
        f'<option value="{key}"{" selected" if key == basemap else ""}>{BASEMAP_LABELS.get(key, key)}</option>'
        for key in BASEMAP_STYLES
    )
    basemap_controls_html = f"""
    <hr>
    <div style="margin-top:4px;">
      <label style="display:block;">Basemap<br>
        <select id="basemapSelect" style="width:100%;">{basemap_options_html}</select>
      </label>
      <label style="display:block;margin-top:6px;">Basemap opacity <span id="basemapOpacityValue">100%</span><br>
        <input type="range" id="basemapOpacitySlider" min="0" max="100" value="100" style="width:100%;">
      </label>
      <label style="display:block;margin-top:4px;">
        <input type="checkbox" id="basemapBwCheckbox"> Black &amp; white basemap
        <span style="color:#888;">(raster basemaps only)</span>
      </label>
    </div>
"""
    if isinstance(basemap, str):
        _initial_basemap_key = basemap
        _basemap_styles_for_js = BASEMAP_STYLES
    else:
        _initial_basemap_key = "__initial"
        _bm_custom = dict(basemap)
        if "type" not in _bm_custom:
            _bm_custom["type"] = "raster" if "tiles" in _bm_custom else "vector-style"
        _basemap_styles_for_js = {**BASEMAP_STYLES, "__initial": _bm_custom}
    basemap_controls_js = _client_basemap_js(
        _basemap_styles_for_js,
        _initial_basemap_key,
        json.dumps(_first_overlay_layer_id),
        with_controls=True,
    )

    # Circle-size-by / hex-circle-census-opacity / opacity-by-field /
    # contrast controls (round-11 port of Folium's `_control_panel_html`'s
    # "Circle size by"/"Hex/circle/census opacity"/"Opacity by"/"Contrast"
    # rows -- see `transitlos.map.build._opacity_helper_js`'s docstring for
    # the exact formula this JS mirrors). All optional except the shape-
    # opacity slider, which is always shown (it needs no field data, just a
    # flat multiplier).
    circle_fields = circle_fields or []
    opacity_fields = opacity_fields or []
    radius_field_domains = radius_field_domains or {}
    opacity_field_domains = opacity_field_domains or {}
    field_labels = field_labels or {}
    circle_field_options_html = "\n".join(
        f'<option value="{f}"{" selected" if f == default_circle_field else ""}>{field_labels.get(f, f)}</option>'
        for f in circle_fields
        if f in radius_field_domains
    )
    opacity_field_options_html = "\n".join(
        f'<option value="{f}">{field_labels.get(f, f)}</option>'
        for f in opacity_fields
        if f in opacity_field_domains
    )
    style_controls_html = f"""
    <hr>
    <div style="margin-top:4px;">
      {"<div id='circleSizeByRow'><label style='display:block;'>Circle size by<br><select id='circleFieldSelect' style='width:100%;'>" + circle_field_options_html + "</select></label></div>" if circle_field_options_html else ""}
      <label id="circleScaleRow" style="display:block;margin-top:6px;">Circle size <span id="circleScaleValue">100%</span><br>
        <input type="range" id="circleScaleSlider" min="30" max="300" value="100" style="width:100%;">
      </label>
      <label style="display:block;margin-top:6px;">Hex/circle/census opacity <span id="shapeOpacityValue">75%</span><br>
        <input type="range" id="shapeOpacitySlider" min="0" max="100" value="75" style="width:100%;">
      </label>
      <label style="display:block;margin-top:6px;">Opacity by<br>
        <select id="opacitySelect" style="width:100%;">
          <option value="none">None (fixed)</option>
          {opacity_field_options_html}
        </select>
      </label>
      <label style="display:block;margin-top:6px;">Contrast <span id="opacityContrastValue">50%</span><br>
        <input type="range" id="opacityContrastSlider" min="0" max="200" value="50" style="width:100%;">
      </label>
    </div>
"""
    radius_field_domains_by_res = radius_field_domains_by_res or {}
    circle_zoom_bands = circle_zoom_bands or {}
    style_controls_js = _js_template("save_multi_maplibre_style_controls_js.js", [json.dumps({k: list(v) for k, v in radius_field_domains.items()}), json.dumps({str(res): {k: list(v) for k, v in d.items()} for res, d in radius_field_domains_by_res.items()}), json.dumps({str(res): list(band) for res, band in circle_zoom_bands.items()}), json.dumps({k: list(v) for k, v in opacity_field_domains.items()}), json.dumps(shape_layer_id_types), json.dumps(circle_layer_ids), json.dumps(default_circle_field)])

    switcher_js = _js_template("save_multi_maplibre_switcher_js.js", [json.dumps({g: ids for g, ids in group_layer_ids.items() if g in multi.named_hierarchy_maps}), json.dumps({g: ids for g, ids in group_layer_ids.items() if g in multi.overlay_hierarchy_maps}), json.dumps({lvl: group_level_layer_ids.get(f'{special_group_name}:{lvl}', []) for lvl in special_group_levels or []}), json.dumps(special_group_name), json.dumps(special_group_fallback_level), int(special_group_fallback_zoom)])

    # Live recolor API (scenario editor / computeAccess() hook), mirroring
    # `MapLibreHierarchyMap.build_html`'s single-group version -- see that
    # method's comment for the rationale. Here sources are namespaced
    # "{group}:{level}" (e.g. "hexagons:h3_8", "census:census_blockgroup"),
    # so callers pass that combined string as `level`.
    recolorable_source_map = {
        logical: sids
        for logical, sids in group_level_source_ids.items()
        if any(
            isinstance(all_sources.get(sid), dict) and "promoteId" in all_sources[sid]
            for sid in sids
        )
    }
    recolor_js = _js_template("save_multi_maplibre_recolor_js.js", [json.dumps(recolorable_source_map), json.dumps(score_interpolators)])

    interaction_js = _js_template("save_multi_maplibre_interaction_js.js", [recolor_js, popup_lookup_js, json.dumps(interactive_layer_ids), LIVE_LAYERS_JS])

    draw_html, draw_js = _route_draw_html_js()

    html = _js_template("save_multi_maplibre_html.html", [title, MAPLIBRE_CSS_CDN, MAPLIBRE_CDN, PMTILES_CDN, _custom_select_js(), named_radio_html, special_level_select_html, style_controls_html, '<hr>' + overlay_checkbox_html if overlay_checkbox_html else '', basemap_controls_html, draw_html, json.dumps(style_obj), json.dumps(center), initial_zoom, overview_exit_zoom, _TOPLEFT_CONTROLS_JS, switcher_js, basemap_controls_js, style_controls_js, interaction_js, draw_js])
    html = html.replace("/*__LAYER_PANEL__*/", _js_file("layer_panel_js.js"))   # the legend arrows and the page buttons (one source: also injected into pages built earlier)
    out.write_text(html, encoding="utf-8")
    return str(out)
