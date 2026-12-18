"""GeoHierarchy: hierarchical spatial data management with controlled column propagation.

Key rules:
    - Geometry/meta columns are never propagated across levels.
    - Only user-defined attribute columns propagate.
    - Every propagating column must resolve to exactly one aggregation
      strategy for the level it propagates from.
    - A level's native (user-provided) non-null values are never
      overwritten by propagation. Null native values are the one
      exception: they are backfilled from a parent level (downscaled),
      since a null means "no value collected here", not "a real value
      of nothing" -- see :meth:`GeoHierarchy._fill_native_nulls`."""
from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Union, Any, Literal, Set, List, Sequence
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import polars as pl
from pyproj import CRS
from ..utils import (
    vectorize_raster_polars,
    get_id_mapping,
    get_knn_mapping,
    area,
    length,
)
from .._backend import array_module, to_numpy
from ..aggregation import AggregationStrategy, Sum, aggregation_strategy
from .base import (  # noqa: F401
    _LevelNames,
    _as_list,
)
from .columns import (  # noqa: F401
    _GeoHierarchyColumnsMixin,
)
from .data import (  # noqa: F401
    _GeoHierarchyDataMixin,
)
from .hierarchy import (  # noqa: F401
    GeoHierarchy,
    NON_PROPAGATABLE_COLS,
)
from .levels import (  # noqa: F401
    _GeoHierarchyLevelsMixin,
)
from .propagation import (  # noqa: F401
    _GeoHierarchyPropagationMixin,
)
