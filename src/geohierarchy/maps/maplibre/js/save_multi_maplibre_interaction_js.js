
    __PY_0__
    const popupFns = __PY_1__;
    const interactiveLayerIds = __PY_2__;
    __PY_3__
    // `maxWidth` explicit (2026-09-01, live user report): MapLibre's own
    // default (240px) was clamping this popup well below the 480px the
    // shape popup's own inner content (`_shape_popup_js` in transitLOS,
    // widened for exactly this table) already asks for -- the click popup
    // for hexagons/circles/census shapes was cramped regardless of the
    // inner CSS. 600px leaves margin around the 560px content.
    const popup = new maplibregl.Popup({closeButton: true, closeOnClick: true, maxWidth: '600px'});

    map.on('click', function(e) {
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
      if (window.__routeEditorMode && window.__routeEditorMode !== 'idle') return;
      const priorityLayers = (window.__mapClickPriorityLayers || []).filter((id) => map.getLayer(id));
      if (priorityLayers.length && map.queryRenderedFeatures(e.point, {layers: priorityLayers}).length) {
        return;
      }
      // No cell/hexagon popups at very low zoom (e.g. the whole-country view): cells are sub-pixel there.
      if (map.getZoom() < (window.__minCellPopupZoom != null ? window.__minCellPopupZoom : 6)) return;
      const features = (function(ls) { return ls.length ? map.queryRenderedFeatures(e.point, {layers: ls}) : []; })(window.__liveLayers(map, interactiveLayerIds, e.lngLat));
      if (!features.length) return;
      const f = features[0];
      // A page can take over the click popup (transitlos: always the H3 res-7 cell under the point, with percentiles).
      if (window.__openCellPopup && window.__openCellPopup(e.lngLat.lng, e.lngLat.lat, {feature: f})) return;
      const fn = popupFns[f.layer.id];
      const html = fn ? fn(f.properties) : JSON.stringify(f.properties);
      popup.setLngLat(e.lngLat).setHTML(html).addTo(map);
    });

    // Hover feature-state (parity with `MapLibreHierarchyMap.build_html`) --
    // this group-switcher build previously had no hover handling at all.
    let hoveredId = null;
    let hoveredLayer = null;
    let hoveredSourceLayer = null;
    map.on('mousemove', function(e) {
      if (!map.isStyleLoaded()) return;
      const features = (function(ls) { return ls.length ? map.queryRenderedFeatures(e.point, {layers: ls}) : []; })(window.__liveLayers(map, interactiveLayerIds, e.lngLat));
      map.getCanvas().style.cursor = features.length ? 'pointer' : '';
      if (hoveredId !== null && hoveredLayer) {
        map.setFeatureState({source: hoveredLayer, sourceLayer: hoveredSourceLayer, id: hoveredId}, {hover: false});
      }
      if (features.length) {
        hoveredLayer = features[0].source;
        hoveredSourceLayer = features[0].sourceLayer;
        hoveredId = features[0].id;
        if (hoveredId !== undefined && hoveredId !== null) {
          map.setFeatureState({source: hoveredLayer, sourceLayer: hoveredSourceLayer, id: hoveredId}, {hover: true});
        }
      } else {
        hoveredId = null;
        hoveredLayer = null;
        hoveredSourceLayer = null;
      }
    });
