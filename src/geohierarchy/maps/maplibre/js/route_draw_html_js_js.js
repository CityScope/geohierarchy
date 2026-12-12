
    (function() {
      var EXTEND_PX = 18; // click-tolerance (px) for hit-testing an existing point/edge
      var NODE_COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c'];
      var lines = [];       // [{id, color, mode, headway, points:[[lng,lat],...], stops:[bool,...]}, ...]
      var nextLineId = 1;
      var editingLineId = null; // id of the line currently open in the per-line edit view, or null (list view)
      var mode = 'idle';    // 'idle' | 'addstop' | 'movestop' | 'deletestop' | 'addnode' | 'movenode' | 'deletenode'
      // Two-step interaction state (add-node / move-node / move-stop all need
      // a first click to pick a target, then a second click to place it).
      var pendingEdgeIdx = null;  // add-node: index i means "insert between points[i] and points[i+1]"
      var pendingMoveIdx = null;  // move-node / move-stop: index of the point being relocated

      function currentLine() {
        for (var i = 0; i < lines.length; i++) if (lines[i].id === editingLineId) return lines[i];
        return null;
      }

      function addRouteLayers() {
        map.addSource('__route_draw', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
        // 2026-09-26, explicit user request: "User drawn lines should have
        // the same style as original routes but with a thicker border and
        // more width. And if user selects edits on one line then the
        // thickness and width should be even higher to highlight it even
        // more." Mirrors the base routes layer's own cased-line technique
        // (`_maplibre_stops_routes_js`'s `__routes_casing_*`/`__routes_line_*`
        // -- a wider plain-black casing drawn first, the route's own
        // colored line drawn narrower on top), just at bigger base widths,
        // and wider again specifically for whichever line is currently
        // being edited (`editing`, stamped by `render()`).
        map.addLayer({
          id: '__route_draw_casing', type: 'line', source: '__route_draw',
          filter: ['==', ['geometry-type'], 'LineString'],
          layout: { 'line-cap': 'round', 'line-join': 'round' },
          paint: {
            'line-color': '#000000',
            'line-width': ['case', ['==', ['get', 'editing'], true], 12, 8],
            'line-opacity': 0.85,
          },
        });
        map.addLayer({
          id: '__route_draw_line', type: 'line', source: '__route_draw',
          filter: ['==', ['geometry-type'], 'LineString'],
          layout: { 'line-cap': 'round', 'line-join': 'round' },
          paint: {
            'line-color': ['get', 'color'],
            'line-width': ['case', ['==', ['get', 'editing'], true], 8, 6],
            'line-opacity': 0.95,
          },
        });
        // Bug fix (user request): a line still being edited (the ONE
        // matching `editingLineId`) gets heavy edit-mode styling (large,
        // fully-black non-stop nodes, so shaping handles are easy to grab)
        // -- every other, already-finished line renders with the exact
        // same plain style as the rest of the map (small white-fill /
        // colored-stroke nodes), not the editor's heavy look. `editing` is
        // stamped onto each feature by `render()` below (declarative
        // MapLibre paint expressions can't reach into the JS closure for
        // the live `editingLineId` value directly).
        map.addLayer({
          id: '__route_draw_points', type: 'circle', source: '__route_draw',
          filter: ['all', ['==', ['geometry-type'], 'Point'], ['!=', ['get', 'is_stop'], true]],
          paint: {
            'circle-color': ['case', ['==', ['get', 'editing'], true], '#000000', '#ffffff'],
            'circle-stroke-color': ['get', 'color'],
            'circle-stroke-width': 2,
            'circle-radius': ['case', ['==', ['get', 'editing'], true], 5.5, 4],
          },
        });
        // 2026-09-25, explicit user request: "I want stop icons of edited
        // lines to be stop emojis once the line is not being edited and
        // compute has been clicked" -- a plain colored circle for every
        // OTHER stop (still-editing line, or a finished-but-not-yet-
        // computed line), a real stop emoji for a line that's both
        // finished editing AND had Compute run at least once (`computed`,
        // stamped by `render()` from `line.computed`, itself set by
        // `window.__markLinesComputed()` -- called from `computeAccess()`'s
        // success path in `_maplibre_compute_access_js`). The circle layer
        // excludes exactly those stops so the two layers never overlap.
        map.addLayer({
          id: '__route_draw_stops', type: 'circle', source: '__route_draw',
          filter: ['all', ['==', ['geometry-type'], 'Point'], ['==', ['get', 'is_stop'], true],
                   ['!', ['all', ['==', ['get', 'computed'], true], ['==', ['get', 'editing'], false]]]],
          paint: { 'circle-color': ['get', 'color'], 'circle-stroke-color': '#ffffff',
                    'circle-stroke-width': 2, 'circle-radius': 6.5 },
        });
        // 2026-09-26, explicit user request: "the icons of the stops after
        // compute should be the same and have the same label stop score
        // text and same colors and emojis as the normal stops from the
        // original map" -- supersedes the earlier plain-emoji version.
        // Reuses the EXACT SAME per-mode SDF icon images
        // (`__mode_icon_rail`/`__mode_icon_tram`/`__mode_icon_bus`,
        // registered on this same `map` instance by
        // `_maplibre_stops_routes_js` in transitlos/map/build.py, which
        // always runs before a user could possibly click Compute) and the
        // same 5-stop blue score ramp, rather than a separate flat emoji
        // glyph -- a finished, computed line's stop now looks pixel-for-
        // pixel identical to any other stop on the map. BRT has no
        // dedicated icon (same as the base layer's own `FA_GLYPH` mapping,
        // which only defines rail/tram/bus) so it shares the bus icon.
        map.addLayer({
          id: '__route_draw_stop_icons', type: 'symbol', source: '__route_draw',
          filter: ['all', ['==', ['geometry-type'], 'Point'], ['==', ['get', 'is_stop'], true],
                   ['==', ['get', 'computed'], true], ['==', ['get', 'editing'], false]],
          layout: {
            'icon-image': ['match', ['get', 'mode_label'],
              'rail', '__mode_icon_rail', 'tram', '__mode_icon_tram',
              'brt', '__mode_icon_bus', 'bus', '__mode_icon_bus', '__mode_icon_bus'],
            'icon-size': 0.48, 'icon-allow-overlap': true, 'icon-ignore-placement': true,
          },
          paint: {
            'icon-color': ['interpolate', ['linear'], ['coalesce', ['get', 'stop_score'], 0],
              0, '#deebf7', 25, '#9ecae1', 50, '#4292c6', 75, '#2171b5', 100, '#084594'],
            'icon-halo-color': '#000000', 'icon-halo-width': 1.6,
          },
        });
        // Same small stop-score text label under the icon as the base
        // stops layer's own `__stops_score_label`.
        map.addLayer({
          id: '__route_draw_stop_score_label', type: 'symbol', source: '__route_draw',
          filter: ['all', ['==', ['geometry-type'], 'Point'], ['==', ['get', 'is_stop'], true],
                   ['==', ['get', 'computed'], true], ['==', ['get', 'editing'], false]],
          layout: {
            'text-field': ['case', ['has', 'stop_score'],
              ['number-format', ['get', 'stop_score'], { 'min-fraction-digits': 2, 'max-fraction-digits': 2 }], ''],
            'text-size': 9, 'text-offset': [0, 1.15], 'text-anchor': 'top',
            'text-allow-overlap': true, 'text-ignore-placement': true,
          },
          paint: { 'text-color': '#000000', 'text-halo-color': '#ffffff', 'text-halo-width': 1.4 },
        });
        // Zoom-dependent stop-name labels, matching the base GTFS stops
        // layer's own `__stops_label` (high-zoom-only, `ovStopNamesCheckbox`
        // toggle -- see `_maplibre_stops_routes_js`/`_inject_maplibre_stops_routes_into_saved_html`
        // in transitlos/map/build.py) so a finished drawn line's stops
        // behave identically to every other stop on the map.
        map.addLayer({
          id: '__route_draw_stop_labels', type: 'symbol', source: '__route_draw',
          filter: ['all', ['==', ['geometry-type'], 'Point'], ['==', ['get', 'is_stop'], true]],
          minzoom: 16,
          layout: {
            'text-field': ['get', 'stop_label'],
            'text-size': 10,
            'text-offset': [0, 2.1],
            'text-anchor': 'top',
            'visibility': (document.getElementById('ovStopNamesCheckbox') &&
                            document.getElementById('ovStopNamesCheckbox').checked) ? 'visible' : 'none',
          },
          paint: { 'text-color': '#1a1a1a', 'text-halo-color': '#ffffff', 'text-halo-width': 1.2 },
        });
        var stopNamesCb = document.getElementById('ovStopNamesCheckbox');
        if (stopNamesCb) {
          stopNamesCb.addEventListener('change', function(e) {
            if (map.getLayer('__route_draw_stop_labels')) {
              map.setLayoutProperty('__route_draw_stop_labels', 'visibility', e.target.checked ? 'visible' : 'none');
            }
          });
        }
        // Stop-click popup, same look/behavior (maxWidth, closeButton) as
        // the base map's shape/stop popups -- a finished line's stops must
        // be clickable just like every other stop, not just draggable
        // edit-mode handles.
        var routeStopPopup = new maplibregl.Popup({ closeButton: true, closeOnClick: true, maxWidth: '600px' });
        function routeStopClickHandler(e) {
          if (mode !== 'idle') return; // editor's own click handler owns clicks while actively editing
          var f = e.features && e.features[0];
          if (!f) return;
          var p = f.properties;
          var html = '<div style="font-size:12px;"><b>' + (p.stop_label || 'Stop') + '</b><br>' +
            'Line mode: ' + (p.mode_label || '(unset)') + '<br>' +
            'Headway: ' + (p.headway != null ? p.headway + ' min' : '&mdash;') + '</div>';
          routeStopPopup.setLngLat(e.lngLat).setHTML(html).addTo(map);
        }
        // Same popup/cursor behavior on both the circle layer and the
        // stop-emoji icon layer (`__route_draw_stop_icons`) -- a finished,
        // computed line's stops are just as clickable as any other.
        ['__route_draw_stops', '__route_draw_stop_icons'].forEach(function(layerId) {
          map.on('click', layerId, routeStopClickHandler);
          map.on('mouseenter', layerId, function() { map.getCanvas().style.cursor = 'pointer'; });
          map.on('mouseleave', layerId, function() { map.getCanvas().style.cursor = ''; });
        });
      }
      if (map.isStyleLoaded()) { addRouteLayers(); } else { map.on('load', addRouteLayers); }
      window.__mapClickPriorityLayers = (window.__mapClickPriorityLayers || [])
        .concat(['__route_draw_stops', '__route_draw_stop_icons', '__route_draw_points']);

      // --- rendering: every line drawn at once, editing line drawn "on top" (layer order is fixed,
      // but its own color already makes it stand out) ---
      // Second-click-pending preview (user request: "I want the stop to
      // stick to the mouse and the edges to move to the mouse so that I can
      // see the result before the click"). `previewLngLat` tracks the
      // cursor while a two-step interaction (Add Node's placement click,
      // Move Node/Move Stop's destination click) is awaiting its second
      // click; `render()` substitutes it into the CURRENTLY-EDITED line's
      // points array (never the real committed `line.points`) so the
      // in-progress edge/point visibly follows the mouse until the click
      // that actually commits it.
      var previewLngLat = null;
      var previewAddStopAt = null;  // addstop mode: index to insert-after, or 'start'/'end' to extend that end

      function render() {
        if (!map.getSource('__route_draw')) return;
        var features = [];
        lines.forEach(function(line) {
          var isEditing = (line.id === editingLineId);
          var pts = line.points, stopsArr = line.stops;
          if (isEditing && previewLngLat) {
            if (mode === 'addnode' && pendingEdgeIdx !== null) {
              pts = line.points.slice();
              stopsArr = line.stops.slice();
              pts.splice(pendingEdgeIdx + 1, 0, previewLngLat);
              stopsArr.splice(pendingEdgeIdx + 1, 0, false);
            } else if ((mode === 'movenode' || mode === 'movestop') && pendingMoveIdx !== null) {
              pts = line.points.slice();
              pts[pendingMoveIdx] = previewLngLat;
            } else if (mode === 'addstop' && previewAddStopAt !== null) {
              pts = line.points.slice();
              stopsArr = line.stops.slice();
              if (previewAddStopAt === 'start') { pts.unshift(previewLngLat); stopsArr.unshift(true); }
              else if (previewAddStopAt === 'end') { pts.push(previewLngLat); stopsArr.push(true); }
              else { pts.splice(previewAddStopAt + 1, 0, previewLngLat); stopsArr.splice(previewAddStopAt + 1, 0, true); }
            }
          }
          if (pts.length > 1) {
            features.push({ type: 'Feature', geometry: { type: 'LineString', coordinates: pts },
                             properties: { color: line.color, lineId: line.id, editing: isEditing } });
          }
          var stopN = 0;
          pts.forEach(function(p, i) {
            var isStop = !!stopsArr[i];
            if (isStop) stopN += 1;
            features.push({ type: 'Feature', geometry: { type: 'Point', coordinates: p },
                             properties: { color: line.color, lineId: line.id, is_stop: isStop,
                                           editing: isEditing, computed: !!line.computed,
                                           mode_label: line.mode, headway: line.headway,
                                           stop_score: (line.stop_score != null ? line.stop_score : null),
                                           stop_label: line.id + ' stop ' + stopN } });
          });
        });
        map.getSource('__route_draw').setData({ type: 'FeatureCollection', features: features });
      }

      // Shared by addstop's live preview (mousemove) AND its actual click
      // handler, so "where it previews" and "where it lands" can never
      // drift apart.
      function addStopTarget(line, point, lngLat) {
        if (line.points.length === 0) return { at: 'end', lngLat: lngLat };
        var hit = closestOnLine(point);
        if (hit.idx >= 0) return { at: hit.idx, lngLat: lngLat };
        var startPx = map.project(line.points[0]);
        var endPx = map.project(line.points[line.points.length - 1]);
        var dStart = Math.hypot(point.x - startPx.x, point.y - startPx.y);
        var dEnd = Math.hypot(point.x - endPx.x, point.y - endPx.y);
        return { at: dStart < dEnd ? 'start' : 'end', lngLat: lngLat };
      }

      map.on('mousemove', function(e) {
        var line = currentLine();
        if (!line) return;
        var lngLat = [e.lngLat.lng, e.lngLat.lat];
        var pending = (mode === 'addnode' && pendingEdgeIdx !== null) ||
          ((mode === 'movenode' || mode === 'movestop') && pendingMoveIdx !== null);
        if (pending) {
          previewLngLat = lngLat;
          render();
        } else if (mode === 'addstop') {
          var target = addStopTarget(line, e.point, lngLat);
          previewAddStopAt = target.at;
          previewLngLat = target.lngLat;
          render();
        } else if (previewLngLat) {
          previewLngLat = null;
          previewAddStopAt = null;
          render();
        }
      });

      function setHint(text) { var el = document.getElementById('routeHint'); if (el) el.textContent = text; }

      function setMode(newMode) {
        mode = newMode;
        // Published so the base map's own click-to-popup handlers (registered
        // by `interaction_js` in this module, and any duplicate copy for the
        // group-switcher build) can suppress themselves while the route
        // editor owns clicks -- otherwise clicking a hexagon/census polygon
        // or an existing stop while adding/moving/deleting a stop or node
        // also popped open the base map's info popup underneath the editor.
        window.__routeEditorMode = mode;
        pendingEdgeIdx = null;
        pendingMoveIdx = null;
        previewLngLat = null;
        previewAddStopAt = null;
        ['AddStop', 'MoveStop', 'DeleteStop', 'AddNode', 'MoveNode', 'DeleteNode'].forEach(function(m) {
          var btn = document.getElementById('rtMode' + m);
          if (btn) btn.className = (mode === m.toLowerCase()) ? 'rt-active' : '';
        });
        var hints = {
          addstop: 'Click the map to add a stop at the end of the line.',
          movestop: 'Click a stop, then click its new position.',
          deletestop: 'Click a stop to delete it (its nodes are removed too; the line reconnects straight through).',
          addnode: 'Click on the line where the node should go, then click its exact position.',
          movenode: 'Click a node, then click its new position.',
          deletenode: 'Click a node to delete it (the line reconnects around it).',
          idle: '',
        };
        setHint(hints[mode] || '');
      }

      ['AddStop', 'MoveStop', 'DeleteStop', 'AddNode', 'MoveNode', 'DeleteNode'].forEach(function(m) {
        var btn = document.getElementById('rtMode' + m);
        if (!btn) return;
        btn.addEventListener('click', function() {
          if (!currentLine()) return;
          setMode(mode === m.toLowerCase() ? 'idle' : m.toLowerCase());
        });
      });

      // --- hit-testing helpers, scoped to the line currently being edited ---
      function nearestPointIdx(pt, onlyStops) {
        var line = currentLine();
        if (!line) return -1;
        var best = -1, bestD = EXTEND_PX;
        for (var i = 0; i < line.points.length; i++) {
          if (onlyStops != null && !!line.stops[i] !== onlyStops) continue;
          var px = map.project(line.points[i]);
          var d = Math.hypot(pt.x - px.x, pt.y - px.y);
          if (d <= bestD) { bestD = d; best = i; }
        }
        return best;
      }
      // Closest point on the closest segment (for Add Node's first click) --
      // returns {idx, lngLat} where idx means "between points[idx] and points[idx+1]".
      function closestOnLine(pt) {
        var line = currentLine();
        if (!line || line.points.length < 2) return { idx: -1, lngLat: null };
        var best = -1, bestD = Infinity, bestLngLat = null;
        for (var i = 0; i < line.points.length - 1; i++) {
          var a = map.project(line.points[i]), b = map.project(line.points[i + 1]);
          var abx = b.x - a.x, aby = b.y - a.y;
          var len2 = abx * abx + aby * aby;
          var t = len2 > 0 ? Math.max(0, Math.min(1, ((pt.x - a.x) * abx + (pt.y - a.y) * aby) / len2)) : 0;
          var cx = a.x + t * abx, cy = a.y + t * aby;
          var d = Math.hypot(pt.x - cx, pt.y - cy);
          if (d < bestD) {
            bestD = d; best = i;
            var ll = map.unproject([cx, cy]);
            bestLngLat = [ll.lng, ll.lat];
          }
        }
        if (bestD > 40) return { idx: -1, lngLat: null }; // too far from any segment
        return { idx: best, lngLat: bestLngLat };
      }

      // 2026-09-22, explicit user request: "If a stop is deleted then delete
      // all nodes of the deleted edges and add an edge from the stop before
      // to the stop after." Both adjoining edges' shaping nodes AND the stop
      // itself are removed in one splice, leaving the previous and next
      // stops directly adjacent (a straight edge between them by construction,
      // same as any other two consecutive points).
      function deleteStopAt(flatIdx) {
        var line = currentLine();
        if (!line) return;
        var stopIdxs = [];
        for (var i = 0; i < line.stops.length; i++) if (line.stops[i]) stopIdxs.push(i);
        var k = stopIdxs.indexOf(flatIdx);
        if (k === -1) return;
        var prevStop = k > 0 ? stopIdxs[k - 1] : -1;
        var nextStop = k < stopIdxs.length - 1 ? stopIdxs[k + 1] : line.points.length;
        var removeStart = prevStop + 1;
        var removeCount = nextStop - removeStart;
        line.points.splice(removeStart, removeCount);
        line.stops.splice(removeStart, removeCount);
        render();
      }

      map.on('click', function(e) {
        var line = currentLine();
        if (!line) return;
        var lngLat = [e.lngLat.lng, e.lngLat.lat];

        if (mode === 'addstop') {
          // Bug fix (user request): adding a stop to a line that already has
          // points must not always blindly append at the end of the array.
          // If the click lands near an existing edge (segment), split that
          // edge and insert the new stop there (mid-line insertion, same
          // "closest segment" hit-testing `closestOnLine` uses for Add
          // Node). Otherwise the click is beyond one of the line's two
          // ends -- extend the line at whichever end (start or end of the
          // points array) is geometrically nearer to the click.
          var target = addStopTarget(line, e.point, lngLat);
          if (target.at === 'start') { line.points.unshift(lngLat); line.stops.unshift(true); }
          else if (target.at === 'end') { line.points.push(lngLat); line.stops.push(true); }
          else { line.points.splice(target.at + 1, 0, lngLat); line.stops.splice(target.at + 1, 0, true); }
          previewAddStopAt = null;
          render();
          return;
        }

        if (mode === 'deletestop') {
          var dsIdx = nearestPointIdx(e.point, true);
          if (dsIdx !== -1) deleteStopAt(dsIdx);
          return;
        }

        if (mode === 'deletenode') {
          var dnIdx = nearestPointIdx(e.point, false);
          if (dnIdx !== -1) { line.points.splice(dnIdx, 1); line.stops.splice(dnIdx, 1); render(); }
          return;
        }

        if (mode === 'addnode') {
          if (pendingEdgeIdx === null) {
            var hit = closestOnLine(e.point);
            if (hit.idx >= 0) { pendingEdgeIdx = hit.idx; setHint('Click the node\'s exact position.'); }
            return;
          }
          line.points.splice(pendingEdgeIdx + 1, 0, lngLat);
          line.stops.splice(pendingEdgeIdx + 1, 0, false);
          pendingEdgeIdx = null;
          previewLngLat = null;
          setHint('Click on the line where the next node should go, then click its exact position.');
          render();
          return;
        }

        if (mode === 'movenode' || mode === 'movestop') {
          var onlyStops = (mode === 'movestop');
          if (pendingMoveIdx === null) {
            var mvIdx = nearestPointIdx(e.point, onlyStops);
            if (mvIdx !== -1) { pendingMoveIdx = mvIdx; setHint('Click the new position.'); }
            return;
          }
          line.points[pendingMoveIdx] = lngLat;
          pendingMoveIdx = null;
          previewLngLat = null;
          setHint(onlyStops ? 'Click a stop, then click its new position.' : 'Click a node, then click its new position.');
          render();
          return;
        }
      });

      // --- line list (default) view -----------------------------------------------
      var MODE_OPTIONS = []; // filled in by _maplibre_compute_access_js once params are known
      window.__setRouteModeOptions = function(opts) { MODE_OPTIONS = opts || []; refreshCreateFormModes(); };
      function refreshCreateFormModes() {
        var sel = document.getElementById('rtNewMode');
        if (!sel) return;
        sel.innerHTML = MODE_OPTIONS.map(function(o) { return '<option value="' + o.value + '">' + o.label + '</option>'; }).join('');
      }

      function refreshLineList() {
        var listEl = document.getElementById('routeLineList');
        var emptyEl = document.getElementById('routeLineListEmpty');
        if (!listEl) return;
        if (!lines.length) {
          listEl.innerHTML = '';
          if (emptyEl) emptyEl.style.display = '';
        } else {
          if (emptyEl) emptyEl.style.display = 'none';
          listEl.innerHTML = lines.map(function(line) {
            var modeOpts = MODE_OPTIONS.map(function(o) {
              return '<option value="' + o.value + '"' + (o.value === line.mode ? ' selected' : '') + '>' + o.label + '</option>';
            }).join('');
            return '<div class="rt-line-row" data-line="' + line.id + '">' +
              '<input type="color" data-line-color="' + line.id + '" value="' + line.color + '">' +
              '<select data-line-mode="' + line.id + '">' + modeOpts + '</select>' +
              '<input type="number" data-line-headway="' + line.id + '" value="' + line.headway + '" min="0.5" step="0.5" title="Headway (min)">' +
              '<button type="button" class="rt-icon-btn" data-line-edit="' + line.id + '" title="Edit">&#9998;</button>' +
              '<button type="button" class="rt-icon-btn" data-line-delete="' + line.id + '" title="Delete">&#128465;</button>' +
              '</div>';
          }).join('');
          Array.prototype.forEach.call(listEl.querySelectorAll('[data-line-color]'), function(el) {
            el.addEventListener('input', function() {
              var l = lineById(el.getAttribute('data-line-color')); if (l) { l.color = el.value; render(); }
            });
          });
          Array.prototype.forEach.call(listEl.querySelectorAll('[data-line-mode]'), function(el) {
            el.addEventListener('change', function() {
              var l = lineById(el.getAttribute('data-line-mode')); if (l) l.mode = el.value;
            });
          });
          Array.prototype.forEach.call(listEl.querySelectorAll('[data-line-headway]'), function(el) {
            el.addEventListener('change', function() {
              var l = lineById(el.getAttribute('data-line-headway')); if (l) l.headway = parseFloat(el.value) || l.headway;
            });
          });
          Array.prototype.forEach.call(listEl.querySelectorAll('[data-line-edit]'), function(el) {
            el.addEventListener('click', function() { openLineEditor(el.getAttribute('data-line-edit')); });
          });
          Array.prototype.forEach.call(listEl.querySelectorAll('[data-line-delete]'), function(el) {
            el.addEventListener('click', function() {
              var id = el.getAttribute('data-line-delete');
              lines = lines.filter(function(l) { return l.id !== id; });
              render();
              refreshLineList();
            });
          });
        }
      }
      function lineById(id) {
        for (var i = 0; i < lines.length; i++) if (lines[i].id === id) return lines[i];
        return null;
      }

      function showListView() {
        editingLineId = null;
        setMode('idle');
        document.getElementById('routeLineListView').style.display = '';
        document.getElementById('routeCreateForm').style.display = 'none';
        document.getElementById('routeLineEditView').style.display = 'none';
        refreshLineList();
        // Bug fix: `render()` stamps each feature's `editing` property from
        // the CURRENT `editingLineId` (see `render()`/`addRouteLayers()`
        // above) -- without a re-render here, a just-finished line's points
        // kept `editing: true` (and its heavy edit-mode paint style) until
        // some unrelated later edit happened to call render() again.
        render();
      }
      function openLineEditor(id) {
        editingLineId = id;
        document.getElementById('routeLineListView').style.display = 'none';
        document.getElementById('routeCreateForm').style.display = 'none';
        document.getElementById('routeLineEditView').style.display = '';
        setMode('addstop');
        render();
      }

      document.getElementById('routeCreateNewBtn').addEventListener('click', function() {
        document.getElementById('routeLineListView').style.display = 'none';
        document.getElementById('routeCreateForm').style.display = 'block';
        refreshCreateFormModes();
      });
      document.getElementById('rtNewCancelBtn').addEventListener('click', showListView);
      document.getElementById('rtNewStartBtn').addEventListener('click', function() {
        var color = document.getElementById('rtNewColor').value || NODE_COLORS[lines.length % NODE_COLORS.length];
        var modeSel = document.getElementById('rtNewMode');
        var newMode = modeSel && modeSel.value;
        var headway = parseFloat(document.getElementById('rtNewHeadway').value) || 10;
        var id = 'line' + (nextLineId++);
        lines.push({ id: id, color: color, mode: newMode, headway: headway, points: [], stops: [] });
        document.getElementById('routeCreateForm').style.display = 'none';
        openLineEditor(id);
      });
      document.getElementById('rtFinishEditBtn').addEventListener('click', showListView);

      var editModeBtn = document.getElementById('routeEditToggleBtn');
      var routeToolbarBox = document.getElementById('route-toolbar');
      editModeBtn.addEventListener('click', function() {
        var opening = !routeToolbarBox.classList.contains('rt-open');
        routeToolbarBox.classList.toggle('rt-open', opening);
        editModeBtn.className = opening ? 'rt-active' : '';
        if (opening) {
          showListView();
          if (window.__onDrawLineOpened) window.__onDrawLineOpened();
        }
      });

      // --- API surface for `_maplibre_compute_access_js` / tests -----------------
      window.__linesState = function() {
        return lines.map(function(l) {
          return { id: l.id, color: l.color, mode: l.mode, headway: l.headway,
                   points: l.points.map(function(p) { return [p[0], p[1]]; }),
                   stops: l.stops.slice() };
        });
      };
      // Called by `computeAccess()` (in `_maplibre_compute_access_js`) right
      // after a successful Compute -- stamps every real `lines` object (not
      // the `__linesState()` copy) so `render()`'s `computed` property
      // switches a finished, non-editing line's stops from plain colored
      // circles to the real stop-emoji icon layer.
      window.__markLinesComputed = function(scoresByLineId) {
        lines.forEach(function(l) {
          l.computed = true;
          if (scoresByLineId && scoresByLineId[l.id] != null) l.stop_score = scoresByLineId[l.id];
        });
        render();
      };
      // Test/automation hooks -- Playwright can't reliably synthesize real
      // mousedown/mousemove/mouseup/dblclick sequences against a WebGL canvas,
      // so these call the exact same code paths the real click handlers use.
      window.__createTestLine = function(color, modeName, headway) {
        var id = 'line' + (nextLineId++);
        lines.push({ id: id, color: color || '#e6194b', mode: modeName, headway: headway || 10, points: [], stops: [] });
        editingLineId = id;
        render();
        return id;
      };
      window.__addTestStop = function(lineId, lng, lat) {
        var l = lineById(lineId); if (!l) return false;
        l.points.push([lng, lat]); l.stops.push(true); render(); return true;
      };
      window.__addTestNode = function(lineId, afterIdx, lng, lat) {
        var l = lineById(lineId); if (!l) return false;
        l.points.splice(afterIdx + 1, 0, [lng, lat]); l.stops.splice(afterIdx + 1, 0, false); render(); return true;
      };
      window.__deleteTestStop = function(lineId, idx) {
        var savedEditing = editingLineId; editingLineId = lineId;
        deleteStopAt(idx); editingLineId = savedEditing; return true;
      };
      window.__finishTestEdit = function() { showListView(); };
      render();
    })();
