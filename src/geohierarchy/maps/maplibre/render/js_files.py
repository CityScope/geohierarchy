"""Reading the JavaScript and html files of the map."""
from __future__ import annotations

from pathlib import Path



_ORIG_FILE = str(Path(__file__).resolve().parent.with_suffix(".py"))   # the path of the module this one was split from




_JS_DIR = Path(_ORIG_FILE).resolve().parent / "js"   # the JavaScript of the panels lives in files next to this module


def _js_file(name: str) -> str:
    """Text of the JavaScript file ``name`` of the ``js`` folder."""
    return (_JS_DIR / name).read_text(encoding="utf-8")


def _js_template(name: str, values: list) -> str:
    """JavaScript file ``name`` with ``__PY_k__`` replaced by ``values[k]``."""
    text = _js_file(name)
    for k, v in enumerate(values):
        text = text.replace(f"__PY_{k}__", str(v))
    return text
