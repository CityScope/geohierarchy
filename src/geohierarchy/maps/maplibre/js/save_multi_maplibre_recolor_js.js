
    // Real MapLibre source ids can outnumber logical levels 1:N when a
    // level was tiled in H3-res4 chunks (see
    // `geohierarchy.maps.folium.tiles.H3_CHUNK_ROW_THRESHOLD`); `level`
    // here is always the logical "{group}:{level}" name callers already
    // use (e.g. `CENSUS_LEVEL`/`STREETS_LEVEL` in transitlos/map/build.py),
    // and every function below loops over that level's real source ids so
    // a chunked level keeps behaving like one continuous layer.
    window.__mapLevelSources = __PY_0__;
    // Membership test replacing the old `window.__mapLevelSources.indexOf(level) !== -1`
    // (back when `__mapLevelSources` was a flat array of source ids, before
    // chunked levels needed a level -> [source id, ...] map instead).
    window.__hasMapLevel = function(level) {
      return level in window.__mapLevelSources;
    };
    window.__setAccessOverride = function(level, featureId, colorHex) {
      if (!(level in window.__mapLevelSources)) return false;
      const sourceLayer = level.indexOf(':') === -1 ? level : level.slice(level.indexOf(':') + 1);
      window.__mapLevelSources[level].forEach(function(srcId) {
        map.setFeatureState({source: srcId, sourceLayer: sourceLayer, id: featureId}, {access_override: colorHex});
      });
      return true;
    };
    window.__clearAccessOverride = function(level, featureId) {
      if (!(level in window.__mapLevelSources)) return false;
      const sourceLayer = level.indexOf(':') === -1 ? level : level.slice(level.indexOf(':') + 1);
      window.__mapLevelSources[level].forEach(function(srcId) {
        map.removeFeatureState({source: srcId, sourceLayer: sourceLayer, id: featureId}, 'access_override');
      });
      return true;
    };
    window.__clearAllAccessOverrides = function(level) {
      if (!(level in window.__mapLevelSources)) return;
      const sourceLayer = level.indexOf(':') === -1 ? level : level.slice(level.indexOf(':') + 1);
      window.__mapLevelSources[level].forEach(function(srcId) {
        map.removeFeatureState({source: srcId, sourceLayer: sourceLayer}, 'access_override');
      });
    };
    // Aggregates `map.querySourceFeatures` across every real source id
    // backing a logical level -- replaces direct
    // `map.getSource(LEVEL)`/`map.querySourceFeatures(LEVEL, ...)` calls,
    // which assumed one source per level (broken once a level can be
    // tiled in H3-res4 chunks -- see `H3_CHUNK_ROW_THRESHOLD`). Pass an
    // explicit `sourceLayer` in `opts` when it differs from the plain
    // level name (e.g. a group namespace prefix already stripped).
    window.__mapLevelQueryFeatures = function(level, opts) {
      if (!(level in window.__mapLevelSources)) return [];
      const sourceLayer = (opts && opts.sourceLayer) ||
        (level.indexOf(':') === -1 ? level : level.slice(level.indexOf(':') + 1));
      let out = [];
      window.__mapLevelSources[level].forEach(function(srcId) {
        if (!map.getSource(srcId)) return;
        out = out.concat(map.querySourceFeatures(srcId, {sourceLayer: sourceLayer}));
      });
      return out;
    };

    // Same-ramp color lookup for a recomputed numeric score (scenario-editor
    // computeAccess() port) -- linear RGB interpolation between the exact
    // sample stops baked into this source's own fill/circle color
    // expression, so an override color matches the static ramp exactly at
    // the sample points and closely between them (16 samples => plenty
    // dense for this purpose).
    window.__scoreInterpolators = __PY_1__;
    function __hexToRgb(h) {
      h = h.replace('#', '');
      if (h.length === 3) h = h[0]+h[0]+h[1]+h[1]+h[2]+h[2];
      var n = parseInt(h, 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    function __rgbToHex(rgb) {
      return '#' + rgb.map(function(v) {
        return Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
      }).join('');
    }
    window.__colorForValue = function(level, value) {
      const stops = window.__scoreInterpolators[level];
      if (!stops || value == null || !isFinite(value)) return null;
      const pts = stops[1];
      if (!pts.length) return null;
      if (value <= pts[0][0]) return pts[0][1];
      if (value >= pts[pts.length - 1][0]) return pts[pts.length - 1][1];
      for (let i = 0; i < pts.length - 1; i++) {
        const [v0, c0] = pts[i], [v1, c1] = pts[i + 1];
        if (value >= v0 && value <= v1) {
          const t = v1 > v0 ? (value - v0) / (v1 - v0) : 0;
          const a = __hexToRgb(c0), b = __hexToRgb(c1);
          return __rgbToHex([a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t]);
        }
      }
      return pts[pts.length - 1][1];
    };
