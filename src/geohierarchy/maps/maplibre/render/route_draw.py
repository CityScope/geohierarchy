"""The route drawing tool."""
from __future__ import annotations


from .js_files import (
    _js_file,
)




def _route_draw_html_js() -> tuple[str, str]:
    """Multi-line "Draw a new line" editor -- item 4 of the 2026-09-22 redesign.

    2026-09-22, explicit user request (full rewrite of the prior
    single-route draw tool): replaces the old scenario-list/single-current-
    route model with a flat list of user-drawn LINES, all belonging to the
    one implicit "with edits" scenario (`_maplibre_compute_access_js` now
    owns the original/with-edits scenario simplification; this module owns
    only the drawing/editing UI and the `lines` data model itself).

    Data model: `lines = [{id, color, mode, headway, points: [[lng,lat],...],
    stops: [bool,...]}]` -- `points[i]`/`stops[i]` are parallel arrays,
    `stops[i] === true` marks that point as a real transit stop, `false`
    marks it as a shaping-only node on the edge between its neighboring
    stops (this parallel-array shape already existed in the prior version;
    what's new here is that there are many such line objects, not one, and
    the six explicit add/move/delete-stop/node interactions below replace
    the old free-form "draw/extend from an endpoint" tool).

    UI flow (verbatim user request):
      1. "Draw a new line" button (`#routeEditToggleBtn`) opens the panel,
         which defaults to the LINE LIST view (`#routeLineList`): one row
         per line with its color swatch (native `<input type=color>`,
         "click on it allow user to change it"), mode `<select>`, headway
         `<input type=number>`, an edit (pencil) button and a delete (trash)
         button, plus a "+ Create new line" button at the bottom.
      2. "+ Create new line" opens a small inline form asking for color/
         mode/headway, then a "Start adding stops" button enters per-line
         edit mode for the brand-new (empty) line, defaulting to Add-Stop
         mode with the hint "click on the map to add stops".
      3. Per-line edit mode offers six explicit modes as icon buttons:
         Add Stop, Move Stop, Delete Stop, Add Node, Move Node, Delete Node
         (see each handler's own comment for its exact click sequence) plus
         a "Finish edits" button that returns to the line list (the line's
         current state is already live in `lines` -- there is no separate
         "save" step, editing IS the with-edits scenario's content).

    Deliberately NOT ported from the prior version: stop-snapping (the
    former `nearbyStop`/`STOP_SNAP_M`-equivalent never existed in this
    MapLibre port to begin with -- still true here, per explicit user
    request "Delete the functionality of when adding a stop adding it to
    an original stop") and free-form endpoint-extend drawing (replaced
    entirely by the explicit Add-Stop-appends-at-the-end model, which is
    simpler and matches "first user clicks on the stops and edges are
    added straight line").

    Exposes `window.__linesState()` (returns the full `lines` array, deep-
    copied) for `_maplibre_compute_access_js`'s `computeAccess()` to read,
    replacing the old single-route `window.__routeState()`/
    `window.__setRoutePoints()` pair (no longer needed -- there is no
    longer one "current" route to get/set, just the `lines` array this
    module owns end-to-end).
    """
    html = _js_file("route_draw_html_js_html.html")
    js = _js_file("route_draw_html_js_js.js")
    return html, js
