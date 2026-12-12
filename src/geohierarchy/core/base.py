"""Base."""
from __future__ import annotations

from typing import Optional, Union, List





_LevelNames = Union[str, List[str]]


def _as_list(value: Optional[_LevelNames]) -> List[str]:
    """Normalize a ``None`` / ``str`` / ``list[str]`` argument to a list of names."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)
