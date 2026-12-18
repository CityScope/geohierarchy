"""The legend panel's arrows and the dark-mode button in the map's control group, as a ``<script>`` for pages that were built without them."""
from __future__ import annotations

from .render.js_files import _js_file


def layer_panel_script() -> str:
    """``<script>`` defining ``window.__layerPanel`` and adding the legend panel's two arrows and moving the dark-mode button into the group of the zoom buttons (idempotent)."""
    return "<script>" + _js_file("layer_panel_js.js") + "</script>\n"
