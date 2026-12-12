
    const namedGroupLayers = __PY_0__;
    const overlayGroupLayers = __PY_1__;
    // Only populated when `special_group_levels` was passed -- level name
    // -> that level's own layer ids, within `special_group_name`'s group.
    // Not sliced from `namedGroupLayers[special_group_name]` at runtime
    // (that array has every level's ids flattened together) -- see this
    // function's own docstring for why the whole group can't just be
    // shown/hidden as one block like every other named group.
    const specialLevelLayerIds = __PY_2__;
    const specialGroupName = __PY_3__;

    function setGroupVisible(layerIds, visible) {
      layerIds.forEach(function(id) {
        map.setLayoutProperty(id, 'visibility', visible ? 'visible' : 'none');
      });
    }

    // Special group: show ONLY the currently-selected level's own layers,
    // never the whole group array (which spans every level at once).
    const specialFallbackLevel = __PY_4__;
    const specialFallbackZoom = __PY_5__;
    function __setSpecialGroupVisible(visible) {
      var sel = document.getElementById('specialLevelSelect');
      var level = sel ? sel.value : (Object.keys(specialLevelLayerIds)[0]);
      var useFallback = visible && specialFallbackLevel && specialLevelLayerIds[specialFallbackLevel]
                        && level !== specialFallbackLevel;
      Object.keys(specialLevelLayerIds).forEach(function(lvl) {
        var show = visible && lvl === level;
        var lo = 0, hi = 25;
        if (useFallback && lvl === specialFallbackLevel) { show = true; hi = specialFallbackZoom; }
        if (useFallback && lvl === level) { lo = specialFallbackZoom; }
        setGroupVisible(specialLevelLayerIds[lvl], show);
        specialLevelLayerIds[lvl].forEach(function(id) {
          if (map.getLayer(id)) map.setLayerZoomRange(id, lo, hi);
        });
      });
    }
    var __specialLevelRow = document.getElementById('specialLevelRow');
    if (document.getElementById('specialLevelSelect')) {
      document.getElementById('specialLevelSelect').addEventListener('change', function() {
        __setSpecialGroupVisible(true);
      });
    }

    // "Circle size by" only makes sense while the "circles" named group is
    // the active shape -- `circle-radius` is a paint property circle-TYPE
    // layers have, and every other named group (hexagons/census) is a
    // fill/line layer with no such property, so the control was previously
    // shown (and editable) even while pointing at layers it could never
    // actually affect.
    var __circleSizeByRow = document.getElementById('circleSizeByRow');
    var __circleScaleRow = document.getElementById('circleScaleRow');
    function __updateCircleSizeByVisibility(activeGroup) {
      if (__circleSizeByRow) __circleSizeByRow.style.display = (activeGroup === 'circles') ? '' : 'none';
      if (__circleScaleRow) __circleScaleRow.style.display = (activeGroup === 'circles') ? 'block' : 'none';
    }
    document.querySelectorAll('input[name="__base_group"]').forEach(function(el) {
      el.addEventListener('change', function() {
        Object.keys(namedGroupLayers).forEach(function(g) {
          if (g === specialGroupName) return;  // handled below, not as one flat block
          setGroupVisible(namedGroupLayers[g], g === el.value);
        });
        if (Object.keys(specialLevelLayerIds).length) {
          __setSpecialGroupVisible(el.value === specialGroupName);
        }
        if (__specialLevelRow) __specialLevelRow.style.display = (el.value === specialGroupName) ? '' : 'none';
        __updateCircleSizeByVisibility(el.value);
        if (typeof __updateCircleLegend === 'function') __updateCircleLegend();
        if (window.__syncOpacityGroup) window.__syncOpacityGroup(el.value);   // the slider follows the layer on screen
      });
    });
    (function() {
      var __checkedGroup = document.querySelector('input[name="__base_group"]:checked');
      __updateCircleSizeByVisibility(__checkedGroup ? __checkedGroup.value : null);
      if (__checkedGroup && window.__syncOpacityGroup) window.__syncOpacityGroup(__checkedGroup.value);
      if (__specialLevelRow) {
        __specialLevelRow.style.display = (__checkedGroup && __checkedGroup.value === specialGroupName) ? '' : 'none';
      }
    })();
    document.querySelectorAll('input[name="__overlay_group"]').forEach(function(el) {
      el.addEventListener('change', function() {
        setGroupVisible(overlayGroupLayers[el.value], el.checked);
        // "development" is the one overlay group `_legend_html` has its own
        // sub-legend for (`#devLegend`) -- see `transitlos.map.build`'s
        // `_legend_html`/`show_development`.
        if (el.value === 'development') {
          var devEl = document.getElementById('devLegend');
          if (devEl) devEl.style.display = el.checked ? 'block' : 'none';
        }
      });
    });
