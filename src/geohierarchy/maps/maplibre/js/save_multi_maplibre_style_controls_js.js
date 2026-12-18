
    const __radiusFieldDomains = __PY_0__;
    const __radiusFieldDomainsByRes = __PY_1__;
    const __circleZoomBands = __PY_2__;
    const __opacityFieldDomains = __PY_3__;
    const __shapeLayerIdTypes = __PY_4__;
    const __circleLayerIds = __PY_5__;
    // Resolution each circle layer id belongs to (parsed from the id's
    // own "h3_<N>" segment, the same convention every level name uses) --
    // lets per-resolution domains be looked up per layer instead of one
    // flat domain applied to every resolution at once (see this
    // function's docstring, "real bug fix" note).
    function __resFromLayerId(id) {
      var m = /h3_(\d+)/.exec(id);
      return m ? m[1] : null;
    }
    function __resForZoom(z) {
      var best = null;
      Object.keys(__circleZoomBands).forEach(function(resKey) {
        var band = __circleZoomBands[resKey];
        // Layers are drawn for minzoom <= z < maxzoom + 1 (maxzoom exclusive), i.e. floor(z) inside the inclusive band.
        if (z + 1e-9 >= band[0] && z < band[1] + 1) best = resKey;   // bands may start at fractional zooms (see circle_bands.py)
      });
      if (best != null) return best;
      var keys = Object.keys(__circleZoomBands).map(Number);
      if (!keys.length) return null;
      // 2026-09-06 bug fix (see the matching comment in transitlos.map.build's
      // own __resForZoom -- same bug, same fix, both implementations kept
      // in lockstep): `z` past every band means either zoomed in past the
      // finest resolution's band, or zoomed OUT past the coarsest
      // resolution's lower bound (the common low-zoom case) -- H3
      // resolution numbers increase with granularity, so the coarsest
      // resolution is the lowest key, not the highest.
      var minKey = Math.min.apply(null, keys), maxKey = Math.max.apply(null, keys);
      var belowAll = z < __circleZoomBands[String(minKey)][0];
      return String(belowAll ? minKey : maxKey);
    }
    // Exposed on `window` (not just this script's local scope) for
    // test/automation use, matching `window.__mapLevelSources`'s own
    // precedent above.
    window.__circleLayerIds = __circleLayerIds;
    window.__shapeLayerIdTypes = __shapeLayerIdTypes;
    window.__opacityField = 'none';
    window.__opacityContrast = 0.5;
    // The opacity of the shown layer is the slider's value itself (what the slider says is what is drawn); each layer remembers its own: census polygons, circles and hexagons 70-80 %,
    // buildings higher. "Opacity by" then lowers the opacity of the cells with low values of the chosen column, from that value down to (1 - 0.95 x contrast) of it.
    window.__shapeOpacityByGroup = {hexagons: 0.7, circles: 0.8, census: 0.7, building: 0.9};
    window.__shapeOpacity = 0.7;
    window.__opacityTargets = {};   // a page can add a layer type: {group: function that applies the current opacity (slider and opacity-by) to its layers}
    window.__opacityFieldDomains = __opacityFieldDomains;
    window.__circleField = __PY_6__;

    function __domainsForLayer(id) {
      var res = __resFromLayerId(id);
      return (res != null && __radiusFieldDomainsByRes[res]) ? __radiusFieldDomainsByRes[res] : __radiusFieldDomains;
    }
    // 2026-09-29 bug fix ("circles maps load very very badly or
    // incompletely but hexagon view not"): this used to cap every
    // resolution's circle radius at the same flat 18px, same bug as
    // `_circle_radius_expr`/`_score_maplibre_paint` in
    // `transitlos.map.build` (see that file's `_CIRCLE_MAX_RADIUS_BY_RES`
    // comment for the full root-cause explanation) -- and since
    // `__applyCircleRadius()` below runs unconditionally on every page
    // load (whenever a "Circle size by" dropdown exists), it was
    // silently OVERWRITING that Python-side static per-resolution fix
    // with the same flat 18px the moment the page loaded. Kept in
    // lockstep with the Python tiers.
    var __circleMaxRadiusByRes = {'5': 18, '7': 17, '8': 16, '9': 14, '10': 12, '11': 11};
    function __maxRadiusForLayer(id) {
      var res = __resFromLayerId(id);
      var m = window.__circleMaxByRes || __circleMaxRadiusByRes;
      return (res != null && m[res] != null) ? m[res] : 18;
    }
    // radius = 3 px + (max - 3 px) * sqrt(share of the value in the resolution's own domain) -- identical to
    // `transitlos.map.build._circle_radius_expr`.
    function __circleRadiusExpr(field, domains, maxRadius, minRadius) {
      var r0 = minRadius == null ? __CIRC_MIN : minRadius;
      // radius = 3 px + (max - 3 px) * (value / domain max) ** 0.7 -- identical to `transitlos.map.build._circle_radius_expr`: starts at 0 and
      // stays near the minimum for low populations, so merging two small circles at a coarser zoom never makes a visibly thicker circle.
      var d = field && domains ? domains[field] : null;
      if (!d) return 5;
      var d1 = d[1] > 0 ? d[1] : 1e-9;
      var share = ['max', 0, ['min', 1, ['/', ['coalesce', ['get', field], 0], d1]]];
      return ['+', r0, ['*', maxRadius - r0, ['^', share, __CIRC_EXP]]];
    }
    // The SAME radius function in plain JS (legend circles): px radius of a value `v` in a domain whose max is `d1`.
    var __CIRC_MIN = 3, __CIRC_EXP = 0.7;
    function __circleRadiusPx(v, d1, maxRadius, minRadius) {
      var r0 = minRadius == null ? __CIRC_MIN : minRadius;
      var sh = Math.max(0, Math.min(1, (v || 0) / (d1 > 0 ? d1 : 1e-9)));
      return (r0 + (maxRadius - r0) * Math.pow(sh, __CIRC_EXP)) * (window.__circleScale || 1);
    }
    // Neighbouring H3 cell centres are ~this many km apart, a distance that doubles on screen with every zoom level. The radius range follows
    // that spacing at the zoom drawn: the largest circle 1.1x the spacing (capped by the resolution's fixed maximum; with the size domain ending at the 99.5th percentile only the densest cells get near it), the smallest 0.22x
    // (1.2-3 px) -- dense areas never merge into a solid carpet, sparse ones never vanish, and circles grow as one zooms in.
    var __H3_SPACING_KM = {3: 119.6, 4: 45.2, 5: 17.09, 6: 6.46, 7: 2.441, 8: 0.9227, 9: 0.3487, 10: 0.1318, 11: 0.04982, 12: 0.01883};
    function __radiusRangeAt(id, z) {   // [min, max] radius (px)
      var cap = __maxRadiusForLayer(id), km = __H3_SPACING_KM[__resFromLayerId(id)];
      if (!km) return [__CIRC_MIN, cap];
      var px = km * 256 * Math.pow(2, z) / (40075 * Math.cos(map.getCenter().lat * Math.PI / 180));
      var r0 = Math.max(1.2, Math.min(__CIRC_MIN, 0.22 * px));
      return [r0, Math.max(r0 + 1, Math.min(cap, 1.1 * px))];
    }
    function __applyCircleRadius() {
      __circleLayerIds.forEach(function(id) {
        var L = map.getLayer(id); if (!L) return;
        var lo = L.minzoom || 0, hi = Math.min(L.maxzoom == null ? lo + 4 : L.maxzoom, lo + 12), d = __domainsForLayer(id), f = window.__circleField, k = window.__circleScale || 1;   // k: the "Circle size" slider
        var sc = function(e) { return k === 1 ? e : ['*', k, e]; };   // inside each stop: a zoom curve must stay the top-level expression
        var zs = []; for (var zz = lo; zz < hi; zz++) zs.push(zz); zs.push(hi);   // a stop at every zoom level: the radius range follows the cell spacing on screen all the way to the layer's last zoom (the legend draws the same range)
        var expr = ['interpolate', ['exponential', 2], ['zoom']];
        zs.forEach(function(z) { var r = __radiusRangeAt(id, z); expr.push(z, sc(__circleRadiusExpr(f, d, r[1], r[0]))); });
        map.setPaintProperty(id, 'circle-radius', zs.length < 2 ? sc(__circleRadiusExpr(f, d, __radiusRangeAt(id, lo)[1], __radiusRangeAt(id, lo)[0])) : expr);
      });
    }
    // Legend sub-sections (`#circleLegend`/`#opacityLegend`/`#devLegend` --
    // see `transitlos.map.build._legend_html`, shared verbatim by both
    // renderers via `_inject_maplibre_legend_into_saved_html`) start
    // `display:none` and were never wired up for MapLibre -- only Folium's
    // `_control_panel_js` toggled/populated them. `__fmtLegendNum` is
    // defined by the stats-panel injection (`_inject_maplibre_stats_panel_into_saved_html`),
    // which always runs before a user can interact with these controls; the
    // inline fallback only matters for a page with no census/stats data.
    // Real bug: a share/rate field (e.g. `worldpop_male_share`) is stored
    // as a raw 0..1 fraction on the grid, same as everywhere else on this
    // map -- the click-popup (`__isPercentField`/`__shapePopupNum` in
    // `transitlos.map.build._shape_popup_js`) already rescales it to a
    // percentage for display, but this legend formatter didn't, so
    // "Opacity by: Worldpop male share (%)" showed a raw "0.5" instead of
    // "50%" even though the field's own label already promises "%".
    // `field` is optional (only `__updateOpacityLegend` passes it; circle
    // size/other legends calling `__fmtLeg(v)` alone keep their old plain
    // formatting) since not every `__fmtLeg` call site has a field name to
    // check. Falls back to plain formatting if `__isPercentField` isn't
    // defined yet (script load order) rather than throwing.
    // 2026-09-26 bug fix (live report: "on map start I see [raw
    // full-precision floats]... once I move the zoom it works"): this used
    // to defer to `window.__fmtLegendNum`, defined by a LATER-loading
    // script (`_inject_maplibre_stats_panel_into_saved_html`) -- correct
    // once that script has run (any zoom after page load), but the very
    // FIRST `__updateCircleLegend()` call happens before it, silently
    // hitting the `: String(v)` fallback and printing the raw unrounded
    // number. Self-contained now (never depends on load order), and
    // per explicit user request ("I dont want any decimals") always whole
    // numbers, with a k/M suffix past 1000/1e6 so a huge coarse-resolution
    // circle's population doesn't print as a long digit run.
    function __fmtLeg(v, field, refAbs) {
      if (field && window.__isPercentField && window.__isPercentField(field)) {
        return (Number(v) * 100).toFixed(1) + '%';
      }
      if (v == null || isNaN(v)) return '';
      var abs = Math.abs(v);
      if (abs >= 1e6) return Math.round(v / 1e6) + 'M';
      if (abs >= 1e3) return Math.round(v / 1e3) + 'k';
      return String(Math.round(v));
    }
    function __activeLegendDomains() {
      // Legend text tracks whichever resolution is actually on screen at
      // the current zoom, not a flat/finest-only domain -- see this
      // function's docstring's "real bug fix" note.
      var z = (typeof map !== 'undefined' && map.getZoom) ? map.getZoom() : null;
      if (z != null && Object.keys(__circleZoomBands).length) {
        var res = __resForZoom(z);
        if (res != null && __radiusFieldDomainsByRes[res]) return __radiusFieldDomainsByRes[res];
      }
      return __radiusFieldDomains;
    }
    function __updateCircleLegend() {
      var el = document.getElementById('circleLegend');
      if (!el) return;
      var activeGroup = document.querySelector('input[name="__base_group"]:checked');
      var field = window.__circleField;
      var domains = __activeLegendDomains();
      var d = field ? domains[field] : null;
      var show = !!(activeGroup && activeGroup.value === 'circles' && field && d);
      el.style.display = show ? 'block' : 'none';
      if (!show) return;
      var opt = __circleFieldSelect ? __circleFieldSelect.options[__circleFieldSelect.selectedIndex] : null;
      document.getElementById('circleLegendField').textContent = opt ? opt.textContent : field;
      // Legend circles: three representative NON-ZERO values of the distribution of the resolution on screen (class means,
      // `window.__legendByRes`); each legend circle is drawn with the very radius function the map layers use
      // (`__circleRadiusPx` == `__circleRadiusExpr`) for that resolution's domain and max radius, from the value as displayed.
      var res = __resForZoom(map.getZoom());
      var L = window.__legendByRes || {}, keys = Object.keys(L).map(Number).sort(function(a, b) { return a - b; }), best = null;
      keys.forEach(function(k) { if (best == null || Math.abs(k - Number(res)) < Math.abs(best - Number(res))) best = k; });
      var dom = (__radiusFieldDomainsByRes[res] && __radiusFieldDomainsByRes[res][field]) || d;
      var d1 = dom[1] > 0 ? dom[1] : 1e-9;
      var isPct = !!(window.__isPercentField && window.__isPercentField(field));
      var rr = __radiusRangeAt('h3_' + res, map.getZoom()), rmax = rr[1];
      var raw = best != null && L[best] && L[best][field] ? L[best][field].slice() : [d1 / 50, d1 / 8, d1 / 2];
      var shown = function(v) {   // the number the label prints (whole numbers, k / M), as a value
        if (isPct) return v;
        var a = Math.abs(v);
        if (a >= 1e6) return Math.round(v / 1e6) * 1e6;
        if (a >= 1e3) return Math.round(v / 1e3) * 1e3;
        return Math.round(v);
      };
      var floor = isPct ? Math.min.apply(null, raw.filter(function(x) { return x > 0; }).concat([d1 / 100])) : 1;
      var vals = raw.map(function(v) { v = shown(v); return v > 0 && v >= floor ? v : shown(Math.max(floor, 1e-9)); });
      for (var q = 1; q < 3; q++) if (vals[q] <= vals[q - 1]) vals[q] = shown(Math.max(vals[q - 1] * 2, vals[q - 1] + 1));   // strictly increasing
      var ids = ['circleLegendMin', 'circleLegendMid', 'circleLegendMax'];
      vals.forEach(function(v, i) {
        var c = document.getElementById('circleLegendC' + (i + 1));
        var r = __circleRadiusPx(v, d1, rmax, rr[0]);
        if (c) { c.style.width = c.style.height = (2 * r) + 'px'; c.dataset.value = v; c.dataset.radius = r; c.dataset.res = res; if (c.parentNode) c.parentNode.style.width = Math.max(30, Math.ceil(2 * r) + 4) + 'px'; }
        document.getElementById(ids[i]).textContent = __fmtLeg(v, field, 0);
      });
    }
    var __circleFieldSelect = document.getElementById('circleFieldSelect');
    if (__circleFieldSelect) {
      __circleFieldSelect.addEventListener('change', function(e) {
        window.__circleField = e.target.value;
        __applyCircleRadius();
        __updateCircleLegend();
      });
      if (map.loaded()) __applyCircleRadius(); else map.once('load', __applyCircleRadius);   // the layers exist only once the style has loaded
    }
    var __circleScaleSlider = document.getElementById('circleScaleSlider');
    if (__circleScaleSlider) {
      __circleScaleSlider.addEventListener('input', function(e) {
        window.__circleScale = parseInt(e.target.value, 10) / 100;
        document.getElementById('circleScaleValue').textContent = e.target.value + '%';
        __applyCircleRadius();
        __updateCircleLegend();
      });
    }
    if (typeof map !== 'undefined' && map.on && Object.keys(__circleZoomBands).length) {
      map.on('zoomend', __updateCircleLegend);
    }
    __updateCircleLegend();
    setTimeout(__updateCircleLegend, 1500);   // again once the stats data (the legend's means) has loaded
    window.addEventListener('load', function() { setTimeout(__updateCircleLegend, 500); });

    // Mirrors `opacityFromField` in `transitlos/map/build.py`'s
    // `_opacity_helper_js` exactly: percentile-clipped-domain normalize,
    // gamma-shape by contrast, then multiply by the flat shape-opacity
    // slider. Built as a MapLibre expression (not a JS function) since
    // paint properties are per-feature and MapLibre evaluates expressions
    // per-feature on the GPU/tile-worker side, not via a JS callback.
    function __shapeOpacityExpr(baseOp, layerId) {
      var field = window.__opacityField;
      var shape = window.__shapeOpacity;
      if (!field || field === 'none' || !__opacityFieldDomains[field]) {
        return Math.max(0, Math.min(1, baseOp * shape));
      }
      var d = __opacityFieldDomains[field];
      // count columns (2026-11-13: opacity by counts): each H3 resolution gets its own value range (a res-7 cell holds ~340x a res-10 one)
      var lr = layerId ? __resFromLayerId(layerId) : null;
      if (lr != null && __radiusFieldDomainsByRes[lr] && __radiusFieldDomainsByRes[lr][field]) d = __radiusFieldDomainsByRes[lr][field];
      else if (lr == null && layerId) {   // census polygons (sections / blocks ~ a mid resolution): the middle H3 resolution's range
        var ks = Object.keys(__radiusFieldDomainsByRes).filter(function(k) { return __radiusFieldDomainsByRes[k][field]; }).map(Number).sort(function(a, b) { return a - b; });
        if (ks.length) d = __radiusFieldDomainsByRes[ks[Math.floor(ks.length / 2)]][field];
      }
      var span = Math.max(d[1] - d[0], 1e-9);
      var c = Math.max(0, Math.min(2, window.__opacityContrast));   // 0..1 widens the opacity range, 1..2 additionally pushes the middle values toward transparent
      var minOp = 1 - 0.98 * Math.min(c, 1), maxOp = 1;
      var pw = 1 + 3 * Math.max(0, c - 1);
      // Bug fix: a bare `['get', field]` is `null` on any feature/level that
      // simply doesn't carry that property (e.g. coarse census levels --
      // state/municipality -- only carry the fields aggregated up to them,
      // while a finer field like an INEGI rate lives only on ageb/block; a
      // circle-source h3 chunk missing a column for some other reason hits
      // the same case). `to-number(null)` on a real MapLibre GL evaluation
      // throws ("Expected value to be of type number, but found null
      // instead"), which aborts the WHOLE style's paint-property update --
      // not just that one feature -- so `setPaintProperty` silently left the
      // PREVIOUS opacity in place for every layer this was applied to after
      // the failing one. Layer application order made hexagons (added
      // first, and whose fields are always present on every h3 cell) look
      // like the only shape the dropdown affected, while circles/census
      // (added later, and far more likely to hit a level missing the field)
      // never got their new opacity. `coalesce` to the field's own domain
      // minimum before the numeric cast removes the null entirely, matching
      // the same null-safety `_score_maplibre_paint`'s color expressions
      // already use via `coalesce`.
      return ['*',
        ['+', minOp, ['*', (maxOp - minOp),
          ['/', ['ln', ['+', 1, ['*', 9, ['^', ['max', 0, ['min', 1, ['/', ['-', ['to-number', ['coalesce', ['get', field], d[0]]], d[0]], span]]], pw]]]], Math.log(10)],   // a log curve: a skewed column (Black share) keeps a visible gradation over its usual range
        ]],
        shape,
      ];
    }
    function __applyShapeOpacity() {
      Object.keys(__shapeLayerIdTypes).forEach(function(id) {
        if (!map.getLayer(id)) return;
        var type = __shapeLayerIdTypes[id];
        var prop = type === 'circle' ? 'circle-opacity' : 'fill-opacity';
        map.setPaintProperty(id, prop, __shapeOpacityExpr(1, id));
      });
      Object.keys(window.__opacityTargets).forEach(function(g) { try { window.__opacityTargets[g](); } catch (e) { /* the layer is not on the page */ } });
    }
    // The opacity a value of the opacity-by column gets (the same mapping as the expression above, for layers that cannot read the column from their own tiles, such as the
    // buildings, which take the value of the cell they stand in): `null` when no column is chosen.
    window.__opacityOf = function(field, value) {
      var d = __opacityFieldDomains[field];
      if (!field || field === 'none' || !d) return null;
      var c = Math.max(0, Math.min(2, window.__opacityContrast)), minOp = 1 - 0.98 * Math.min(c, 1);
      var norm = Math.pow(Math.max(0, Math.min(1, (value - d[0]) / Math.max(d[1] - d[0], 1e-9))), 1 + 3 * Math.max(0, c - 1));
      return (minOp + (1 - minOp) * Math.log(1 + 9 * norm) / Math.log(10)) * window.__shapeOpacity;
    };
    function __activeGroup() { var r = document.querySelector('input[name="__base_group"]:checked'); return r ? r.value : null; }
    // each layer has its own base opacity: the slider shows and sets the one of the layer on screen
    window.__syncOpacityGroup = function(group) {
      var v = window.__shapeOpacityByGroup[group];
      if (v == null) return;
      window.__shapeOpacity = v;
      var sl = document.getElementById('shapeOpacitySlider'), lb = document.getElementById('shapeOpacityValue');
      if (sl) sl.value = Math.round(v * 100);
      if (lb) lb.textContent = Math.round(v * 100) + '%';
      __applyShapeOpacity();
    };
    document.getElementById('shapeOpacitySlider').addEventListener('input', function(e) {
      var pct = parseInt(e.target.value, 10);
      window.__shapeOpacity = pct / 100;
      var g = __activeGroup(); if (g) window.__shapeOpacityByGroup[g] = pct / 100;
      document.getElementById('shapeOpacityValue').textContent = pct + '%';
      __applyShapeOpacity();
    });
    function __updateOpacityLegend() {
      var el = document.getElementById('opacityLegend');
      if (!el) return;
      var field = window.__opacityField;
      var d = (field && field !== 'none') ? __opacityFieldDomains[field] : null;
      if (d && typeof map !== 'undefined' && map.getZoom) {   // the range of the resolution on screen (see __shapeOpacityExpr)
        var rz = __resForZoom(map.getZoom());
        if (rz != null && __radiusFieldDomainsByRes[rz] && __radiusFieldDomainsByRes[rz][field]) d = __radiusFieldDomainsByRes[rz][field];
      }
      el.style.display = d ? 'block' : 'none';
      if (!d) return;
      var sel = document.getElementById('opacitySelect');
      var opt = sel ? sel.options[sel.selectedIndex] : null;
      document.getElementById('opacityLegendField').textContent = opt ? opt.textContent : field;
      document.getElementById('opacityLegendMin').textContent = __fmtLeg(d[0], field);
      document.getElementById('opacityLegendMax').textContent = __fmtLeg(d[1], field);
    }
    document.getElementById('opacitySelect').addEventListener('change', function(e) {
      window.__opacityField = e.target.value;
      __applyShapeOpacity();
      __updateOpacityLegend();
    });
    map.on('zoomend', function() { if (window.__opacityField && window.__opacityField !== 'none') __updateOpacityLegend(); });
    document.getElementById('opacityContrastSlider').addEventListener('input', function(e) {
      var pct = parseInt(e.target.value, 10);
      window.__opacityContrast = pct / 100;
      document.getElementById('opacityContrastValue').textContent = pct + '%';
      if (window.__opacityField && window.__opacityField !== 'none') __applyShapeOpacity();
    });
