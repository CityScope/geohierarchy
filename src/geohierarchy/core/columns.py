"""Aggregation rules and which columns propagate."""
from __future__ import annotations

from typing import Optional, Set
import warnings
from ..aggregation import AggregationStrategy, aggregation_strategy






class _GeoHierarchyColumnsMixin:
    """Aggregation rules and which columns propagate."""

    def _init_column(self, col: str) -> None:
        """Ensure a column has an entry in the column registry.

        Args:
            col: Column name to register if not already present.
        """
        if col not in self.columns:
            self.columns[col] = {
                "native_levels": set(),
                "derived_levels": set(),
                "levels": set(),
            }

    def _is_propagatable(self, col: str) -> bool:
        """Check whether a column is eligible for cross-level propagation.

        Args:
            col: Column name to check.

        Returns:
            ``True`` unless the column is structurally non-propagable
            (geometry metadata, id columns, etc.) or has been opted out
            at runtime with :meth:`exclude_column`.
        """
        return (col not in self.non_propagable_cols) and (
            col not in self.excluded_columns
        )

    @property
    def propagation_columns(self) -> Set[str]:
        """The current set of columns eligible for cross-level propagation.

        This is the live "column list" :meth:`propagate` acts on: every
        registered column except geometry metadata/id columns and any
        column excluded with :meth:`exclude_column`.
        """
        return {c for c in self.columns if self._is_propagatable(c)}

    def _require_agg(
        self,
        column: Optional[str] = None,
        level: Optional[str] = None,
        _raise: bool = True,
    ) -> Optional[AggregationStrategy]:
        """Resolve the aggregation strategy registered for a column/level.

        Resolution order: an exact ``(column, level)`` match takes
        precedence, then a column-wide strategy, then a level-wide default.

        Args:
            column: Column name to resolve a strategy for.
            level: Level name to resolve a strategy for.
            _raise: If ``True``, raise when no strategy is found; if
                ``False``, emit a warning and return ``None`` instead.

        Returns:
            The resolved :class:`AggregationStrategy`, or ``None`` if none
            was found and ``_raise`` is ``False``.

        Raises:
            Exception: If neither ``column`` nor ``level`` is given.
            ValueError: If ``_raise`` is ``True`` and no strategy is found.
        """
        if (column is None) and (level is None):
            raise Exception("Keywords 'column', 'level' or both are required")

        if (column is not None) and (level is not None):
            value = f"column_{column}_-_level_{level}"
            if value in self.aggregations["column_level"]:
                return self.aggregations["column_level"][value]

        if (column is not None) and (column in self.aggregations["column"]):
            return self.aggregations["column"][column]

        if (level is not None) and (level in self.aggregations["level"]):
            return self.aggregations["level"][level]

        label = f"column '{column}' " if column is not None else ""
        label += f"level '{level}'" if level is not None else ""

        if _raise:
            raise ValueError(f"Missing aggregation strategy for {label}")

        warnings.warn(
            f"Missing aggregation strategy for {label}. "
            "Call .set_aggregation() to solve it.",
            category=UserWarning,
        )
        return None

    # ================================================================
    # AGGREGATION REGISTRY
    # ================================================================

    def set_aggregation(
        self,
        column: Optional[str],
        agg: Optional[AggregationStrategy] = None,
        level: Optional[str] = None,
        *,
        upscale: Optional[AggregationStrategy] = None,
        downscale: Optional[AggregationStrategy] = None,
        _auto_propagate: bool = True,
    ) -> None:
        """Register the aggregation strategy for a column.

        Call this with just ``column`` to set a column-wide default
        strategy, with just ``level`` (``column=None``) to set the default
        for every propagatable column native to that level, or with both
        to override the strategy for that specific column/level
        combination -- which takes precedence over the other two forms
        when resolving what to use during propagation.

        Changing an existing strategy invalidates any values already
        derived from it, and this call triggers :meth:`propagate` itself
        (unless the column doesn't exist at any level yet), so there's no
        need to call it manually afterward.

        Args:
            column: Column name the strategy applies to. May be ``None``
                only if ``level`` is given.
            agg: Aggregation strategy instance to register, used for both
                upscaling and downscaling. Omit if you pass ``upscale``
                and/or ``downscale`` instead.
            level: Level name the strategy applies to.
            upscale: Strategy whose upscale (fine -> coarse) behavior is
                used. Combine with ``downscale`` to give a column
                different upscale and downscale rules -- for example
                ``set_aggregation("income", upscale=Mean(weight_column="population"), downscale=Max())``.
                Ignored if ``agg`` is given.
            downscale: Strategy whose downscale (coarse -> fine) behavior
                is used, paired with ``upscale``. If ``upscale`` is given
                without ``downscale``, ``upscale``'s own downscale
                behavior is kept.

        Raises:
            Exception: If neither ``column`` nor ``level`` is provided, or
                if none of ``agg``/``upscale``/``downscale`` is given.
        """
        if agg is None:
            if upscale is None:
                raise Exception(
                    "One of 'agg' or 'upscale' (optionally with 'downscale') is required"
                )
            agg = aggregation_strategy(upscale, downscale)

        if (column is not None) and (level is not None):
            mode, key = "column_level", f"column_{column}_-_level_{level}"
        elif column is not None:
            mode, key = "column", column
        elif level is not None:
            mode, key = "level", level
        else:
            raise Exception("Keywords 'column', 'level' or both are required")

        if (column is not None) and (column not in self.columns):
            self._init_column(column)
            for lvl, df in self.levels.items():
                if column in df.columns:
                    self.columns[column]["native_levels"].add(lvl)
                    self.columns[column]["levels"].add(lvl)

        old = self.aggregations[mode].get(key)
        if (old is not None) and (old is not agg):
            if mode == "column_level":
                self.columns[column]["derived_levels"].discard(level)
                self.columns[column]["levels"].discard(level)
            elif mode == "column":
                self.columns[column]["derived_levels"].clear()
                self.columns[column]["levels"] = set(
                    self.columns[column]["native_levels"]
                )
            elif mode == "level":
                for col in self.columns:
                    self.columns[col]["derived_levels"].discard(level)
                    self.columns[col]["levels"].discard(level)

        self.aggregations[mode][key] = agg

        # Only auto-propagate if there's actually something to propagate:
        # a bare column-wide/level-wide strategy registered ahead of any
        # matching data would otherwise fail the "reached every level"
        # check in propagate() for a column that (correctly) exists
        # nowhere yet.
        if _auto_propagate and self.levels:
            if (column is None) or self.columns[column]["native_levels"]:
                self.propagate()

    # ================================================================
    # PROPAGATION COLUMN LIST
    # ================================================================

    def exclude_column(self, column: str) -> None:
        """Opt a column out of cross-level propagation.

        The column keeps its native values at whatever levels it already
        has them (from :meth:`add_level`, :meth:`add_vector_data`, or
        :meth:`add_raster_data`), but is dropped from every other level it
        had reached through a previous :meth:`propagate` call, and future
        calls to :meth:`propagate` skip it entirely. No aggregation
        strategy is required for an excluded column.

        Args:
            column: Column name to exclude.

        Raises:
            KeyError: If ``column`` is not a known column.
        """
        if column not in self.columns:
            raise KeyError(f"Unknown column '{column}'")

        self.excluded_columns.add(column)

        native = self.columns[column]["native_levels"]
        for lev in self.levels:
            if (lev not in native) and (column in self.levels[lev].columns):
                self.levels[lev] = self.levels[lev].drop(column)

        self.columns[column]["derived_levels"].clear()
        self.columns[column]["levels"] = set(native)

        if self.levels:
            self.propagate()

    def include_column(self, column: str) -> None:
        """Re-enable propagation for a column previously excluded.

        Has no effect if ``column`` was never excluded. Triggers
        :meth:`propagate` itself, which fills the column in at every
        reachable level using whichever aggregation strategy is
        registered for it (which must be set separately, e.g. with
        :meth:`set_aggregation`).

        Args:
            column: Column name to re-enable.
        """
        self.excluded_columns.discard(column)

        if self.levels:
            self.propagate()
