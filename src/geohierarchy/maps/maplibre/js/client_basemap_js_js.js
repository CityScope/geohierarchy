
    const __basemapStyles = __PY_0__;
    const __basemapBeforeId = __PY_1__;
    const __bmVectorCache = {};
    let __bmCurrentSourceIds = [];
    let __bmCurrentLayerIds = [];
    let __bmCurrentType = null;

    function __bmOpacityPropsForType(type) {
      if (type === 'fill') return ['fill-opacity'];
      if (type === 'line') return ['line-opacity'];
      if (type === 'circle') return ['circle-opacity'];
      if (type === 'background') return ['background-opacity'];
      if (type === 'fill-extrusion') return ['fill-extrusion-opacity'];
      if (type === 'symbol') return ['icon-opacity', 'text-opacity'];
      if (type === 'raster') return ['raster-opacity'];
      return [];
    }

    function __bmRemoveCurrent() {
      __bmCurrentLayerIds.forEach(function(id) { if (map.getLayer(id)) map.removeLayer(id); });
      __bmCurrentSourceIds.forEach(function(id) { if (map.getSource(id)) map.removeSource(id); });
      __bmCurrentSourceIds = [];
      __bmCurrentLayerIds = [];
    }

    function __bmCurrentOpacityBwState() {
      var opEl = document.getElementById('basemapOpacitySlider');
      var bwEl = document.getElementById('basemapBwCheckbox');
      return {
        opacity: opEl ? opEl.value / 100 : 1,
        bw: bwEl ? bwEl.checked : false,
      };
    }

    function __bmApplyOpacityBw() {
      var state = __bmCurrentOpacityBwState();
      var bwEl = document.getElementById('basemapBwCheckbox');
      if (__bmCurrentType === 'raster') {
        if (bwEl) bwEl.disabled = false;
        if (map.getLayer('basemap')) {
          map.setPaintProperty('basemap', 'raster-opacity', state.opacity);
          map.setPaintProperty('basemap', 'raster-saturation', state.bw ? -1 : 0);
        }
      } else {
        // Vector style: no desaturation equivalent (see docstring) -- grey
        // out the B&W control rather than silently ignoring it.
        if (bwEl) bwEl.disabled = true;
        __bmCurrentLayerIds.forEach(function(id) {
          if (!map.getLayer(id)) return;
          var layer = map.getLayer(id);
          __bmOpacityPropsForType(layer.type).forEach(function(prop) {
            try { map.setPaintProperty(id, prop, state.opacity); } catch (err) { /* not all layers accept every prop */ }
          });
        });
      }
    }

    function __bmApplyRaster(bm) {
      map.addSource('basemap', {
        type: 'raster', tiles: bm.tiles, tileSize: 256, attribution: bm.attribution || '',
      });
      map.addLayer({id: 'basemap', type: 'raster', source: 'basemap'}, __basemapBeforeId || undefined);
      __bmCurrentSourceIds = ['basemap'];
      __bmCurrentLayerIds = ['basemap'];
      __bmCurrentType = 'raster';
      __bmApplyOpacityBw();
    }

    function __bmApplyVectorStyle(bm, styleJson) {
      const srcIds = [];
      const sourceNames = Object.keys(styleJson.sources || {});
      sourceNames.forEach(function(sid, i) {
        const nsid = '__bm_' + sid;
        const src = Object.assign({}, styleJson.sources[sid]);
        // OpenFreeMap style JSON doesn't embed a per-source `attribution`
        // field the way CARTO/OSM raster tiles do -- attach the
        // hand-supplied one (see `BASEMAP_STYLES`) to the first source so
        // MapLibre's default AttributionControl still surfaces it exactly
        // like the raster path does.
        if (i === 0 && bm.attribution) src.attribution = bm.attribution;
        map.addSource(nsid, src);
        srcIds.push(nsid);
      });
      try {
        if (styleJson.glyphs && typeof map.setGlyphs === 'function') map.setGlyphs(styleJson.glyphs);
        if (styleJson.sprite && typeof map.setSprite === 'function') map.setSprite(styleJson.sprite);
      } catch (err) { console.warn('basemap: could not set sprite/glyphs', err); }
      const layerIds = [];
      (styleJson.layers || []).forEach(function(l) {
        const nl = Object.assign({}, l);
        nl.id = '__bm_' + l.id;
        if (l.source) nl.source = '__bm_' + l.source;
        map.addLayer(nl, __basemapBeforeId || undefined);
        layerIds.push(nl.id);
      });
      __bmCurrentSourceIds = srcIds;
      __bmCurrentLayerIds = layerIds;
      __bmCurrentType = 'vector-style';
      __bmApplyOpacityBw();
    }

    function __applyBasemap(key) {
      const bm = __basemapStyles[key];
      if (!bm) return;
      const doApply = function() {
        __bmRemoveCurrent();
        if (bm.type === 'vector-style') {
          if (__bmVectorCache[bm.url]) {
            __bmApplyVectorStyle(bm, __bmVectorCache[bm.url]);
          } else {
            fetch(bm.url).then(function(r) { return r.json(); }).then(function(styleJson) {
              __bmVectorCache[bm.url] = styleJson;
              __bmApplyVectorStyle(bm, styleJson);
            }).catch(function(err) { console.error('basemap: failed to load vector style', bm.url, err); });
          }
        } else {
          __bmApplyRaster(bm);
        }
      };
      if (map.isStyleLoaded()) doApply(); else map.on('load', doApply);
    }

    __applyBasemap(__PY_2__);
