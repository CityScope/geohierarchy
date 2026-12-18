"""Propagating columns between levels."""
from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Set, List
import warnings
import numpy as np
import pandas as pd
import polars as pl
from ..utils import (
    get_id_mapping,
    get_knn_mapping,
)
from .._backend import array_module, to_numpy
from ..aggregation import AggregationStrategy, Sum






class _GeoHierarchyPropagationMixin:
    """Propagating columns between the levels of the hierarchy."""

    # ================================================================
    # PROPAGATION
    # ================================================================

    def _invalidate_derived(self, columns: Optional[List[str]] = None) -> None:
        """Drop propagated (non-native) values so the next propagate() redoes them.

        Used whenever the graph topology changes (a new parent/child edge
        added by :meth:`add_level`), since a newly linked level might now
        offer a higher-priority source for a column another level already
        derived a value from before that edge existed.

        Args:
            columns: Column names to invalidate. Defaults to every
                registered column.
        """
        for col in columns if columns is not None else list(self.columns):
            info = self.columns.get(col)
            if not info or not info["derived_levels"]:
                continue
            for lev in list(info["derived_levels"]):
                if (lev in self.levels) and (col in self.levels[lev].columns):
                    self.levels[lev] = self.levels[lev].drop(col)
            info["derived_levels"].clear()
            info["levels"] = set(info["native_levels"])

    def propagate(self) -> None:
        """Fill in missing columns across every level of the hierarchy graph.

        :meth:`add_level`, :meth:`set_aggregation`, :meth:`add_vector_data`,
        :meth:`add_raster_data`, :meth:`exclude_column`, and
        :meth:`include_column` all call this automatically after they
        change anything that could affect propagation, so it normally
        never needs to be called directly. The one exception is mutating
        ``hierarchy.levels[name]`` in place (e.g. for quick experiments):
        that bypasses the column registry entirely, so call
        :meth:`propagate` yourself afterward -- and prefer registering any
        new native data through :meth:`set_aggregation`, :meth:`add_level`,
        or :meth:`add_vector_data` instead, since a column that has
        already been registered once only has its native levels rescanned
        the first time, not on every :meth:`set_aggregation` call.

        Every propagatable column is pushed from each level to its parents
        (aggregation / "upscaling") and pushed from each level to its
        children (disaggregation / "downscaling"), repeating until no more
        levels can be filled in. Columns that already hold values at a
        level (native or previously derived) are left untouched, so
        calling this repeatedly is idempotent.

        The upscale pass always runs to completion before the downscale
        pass starts, so **when a level could receive a column both from a
        child (via aggregation) and from a parent (via disaggregation),
        the child's value wins**: the level is filled from its child
        before the downscale pass ever considers filling it from its
        parent.

        Any propagatable column stripped of its level membership (e.g.
        because its aggregation strategy changed) is dropped from that
        level's table before propagation resumes.

        A column that needs to cross an edge but has no aggregation
        strategy registered for the source level is never fatal: it's
        skipped (left missing at levels it couldn't reach) and a
        ``UserWarning`` is emitted pointing at :meth:`set_aggregation`.
        This matters because propagation now runs automatically after
        almost every call, so one column missing a strategy should never
        block unrelated changes elsewhere in the hierarchy.
        """

        columns = [c for c in self.columns if self._is_propagatable(c)]
        all_levels = set(self.levels.keys())

        for lev in self.levels:
            lev_cols = [c for c in self.levels[lev].columns if c in columns]
            delete_cols = [c for c in lev_cols if lev not in self.columns[c]["levels"]]
            if delete_cols:
                self.levels[lev] = self.levels[lev].drop(delete_cols)

        self._propagate_columns(columns, upscale=True)
        self._propagate_columns(columns, upscale=False)
        self._fill_native_nulls(columns)

        for c in columns:
            missing_levels = all_levels - self.columns[c]["levels"]
            if missing_levels:
                warnings.warn(
                    f"Column '{c}' did not reach level(s) {sorted(missing_levels)}. "
                    "This usually means an aggregation strategy is missing for "
                    "some level along the way -- call .set_aggregation() to solve it.",
                    category=UserWarning,
                )

    # ================================================================
    # EDGE PROPAGATION
    # ================================================================

    def _propagate_columns(self, columns: List[str], upscale: bool = True) -> None:
        """Propagate columns along every parent/child edge with a worklist.

        Rather than re-scanning the whole graph on every pass, this keeps
        a queue of levels whose available columns just changed and only
        re-examines the edges leaving those levels, so each edge is
        touched exactly as many times as it actually receives new
        columns. Column availability per level is tracked as an in-memory
        set instead of re-reading each Polars DataFrame's column list on
        every check.

        Walking the ``parents`` side of the graph alone is enough to reach
        every edge exactly once (each edge is recorded symmetrically in
        both ``parents`` and ``children`` by :meth:`_link`).

        Args:
            columns: Propagatable column names to consider.
            upscale: If ``True``, propagate from each level to its
                parent(s) (fine -> coarse); if ``False``, propagate from
                each level to its child(ren) (coarse -> fine).
        """
        columns_set = set(columns)
        available: Dict[str, Set[str]] = {
            lev: columns_set.intersection(self.levels[lev].columns)
            for lev in self.levels
        }

        queue = deque(self.levels.keys())
        queued = set(queue)

        while queue:
            level = queue.popleft()
            queued.discard(level)

            neighbors = self.parents[level] if upscale else self.children[level]
            for other in neighbors:
                if other not in self.levels:
                    continue

                # upscale: level's data flows up into its parent (other).
                # downscale: level's data flows down into its child (other).
                src, dst = level, other

                missing = available[src] - available[dst]
                if not missing:
                    continue

                propagated = self._propagate_edge(
                    list(missing), src, dst, upscale=upscale
                )
                if not propagated:
                    continue

                available[dst].update(propagated)
                for c in propagated:
                    self.columns[c]["levels"].add(dst)
                    self.columns[c]["derived_levels"].add(dst)

                if dst not in queued:
                    queue.append(dst)
                    queued.add(dst)

    def _propagate_edge(
        self, columns: List[str], src: str, dst: str, upscale: bool = True
    ) -> List[str]:
        """Propagate a batch of columns across a single graph edge.

        Builds (and caches) a geometric id mapping between ``src`` and
        ``dst``, joins the source columns through it, applies each
        column's aggregation strategy, and left-joins the result into the
        destination level's table. Columns with no aggregation strategy
        registered for ``src`` are skipped (with a warning emitted by
        :meth:`_require_agg`) rather than aborting the whole edge.

        Args:
            columns: Propagatable column names to move from ``src`` to
                ``dst``. All must share the same source level.
            src: Name of the level the columns currently exist on.
            dst: Name of the level receiving the columns.
            upscale: If ``True``, aggregate many ``src`` rows into each
                ``dst`` row (fine -> coarse); if ``False``, disaggregate
                each ``src`` row across matching ``dst`` rows (coarse ->
                fine).

        Returns:
            The subset of ``columns`` that actually had a strategy and
            were propagated.
        """
        resolved_columns = []
        aggs = []
        for col in columns:
            agg = self._require_agg(col, src, _raise=False)
            if agg is not None:
                resolved_columns.append(col)
                aggs.append(agg)

        if not resolved_columns:
            return []

        # Columns can mix mapping modes (e.g. a plain Sum column and a
        # SmoothMean column reaching the same edge in the same pass), so
        # each mode gets its own mapping and its own join/aggregate step.
        by_mapping: Dict[str, tuple] = {}
        for col, agg in zip(resolved_columns, aggs):
            by_mapping.setdefault(agg.mapping, ([], []))
            by_mapping[agg.mapping][0].append(col)
            by_mapping[agg.mapping][1].append(agg)

        results = []
        for mode, (mode_columns, mode_aggs) in by_mapping.items():
            mapping = self._get_or_build_mapping(mode, mode_aggs, src, dst, upscale)
            results.append(
                self._aggregate_edge_batch(
                    mode_columns, mode_aggs, mapping, src, dst, upscale
                )
            )

        result = results[0]
        for extra in results[1:]:
            result = result.join(extra, on=self.id_cols[dst], how="full", coalesce=True)

        self.levels[dst] = self.levels[dst].join(
            result.select([self.id_cols[dst], *resolved_columns]),
            on=self.id_cols[dst],
            how="left",
        )

        return resolved_columns

    def _get_or_build_mapping(
        self,
        mode: str,
        aggs: List[AggregationStrategy],
        src: str,
        dst: str,
        upscale: bool,
    ) -> pl.DataFrame:
        """Build (and cache) the id mapping for one mapping mode ("overlap" or "knn").

        Args:
            mode: ``"overlap"`` or ``"knn"``.
            aggs: Strategies sharing this mode for the current batch --
                used to read ``geoweighted``/``knn_k``/``knn_power``.
            src: Source level name.
            dst: Destination level name.
            upscale: Propagation direction.

        Returns:
            The mapping DataFrame for this mode.
        """
        if upscale:
            geo_a, geo_b, id_a, id_b = (
                self.geometries[src],
                self.geometries[dst],
                self.id_cols[src],
                self.id_cols[dst],
            )
        else:
            geo_a, geo_b, id_a, id_b = (
                self.geometries[dst],
                self.geometries[src],
                self.id_cols[dst],
                self.id_cols[src],
            )

        if mode == "knn":
            agg = aggs[0]
            cache_key = f"_knn_mapping_{id_a}_{id_b}_{agg.knn_k}_{agg.knn_power}"
            if cache_key not in self._mapping_cache:
                self._mapping_cache[cache_key] = get_knn_mapping(
                    geo_a, geo_b, id_a, id_b, k=agg.knn_k, power=agg.knn_power
                )
        else:
            geoweighted = any(agg.geoweighted for agg in aggs)
            how = self.geoweight_by[src] if upscale else self.geoweight_by[dst]
            intersection_mode = next(
                (agg.intersection_mode for agg in aggs if agg.intersection_mode),
                None,
            )
            cache_key = (
                f"_id_mapping_{id_a}_{id_b}_{geoweighted}_{how}_{intersection_mode}"
            )
            if cache_key not in self._mapping_cache:
                self._mapping_cache[cache_key] = get_id_mapping(
                    geo_a,
                    geo_b,
                    id_a,
                    id_b,
                    geoweighted=geoweighted,
                    how=how,
                    intersection_mode=intersection_mode,
                )

        return self._mapping_cache[cache_key]

    def _aggregate_edge_batch(
        self,
        columns: List[str],
        aggs: List[AggregationStrategy],
        mapping: pl.DataFrame,
        src: str,
        dst: str,
        upscale: bool,
    ) -> pl.DataFrame:
        """Join ``src`` data through ``mapping`` and aggregate one batch of same-mode columns.

        Args:
            columns: Column names to aggregate, all sharing one mapping mode.
            aggs: Their aggregation strategies, same order as ``columns``.
            mapping: Id mapping for this batch, from :meth:`_get_or_build_mapping`.
            src: Source level name.
            dst: Destination level name.
            upscale: Propagation direction.

        Returns:
            One row per destination id, with ``columns`` aggregated.
        """
        selected_cols = set(columns)
        selected_cols.add(self.id_cols[src])
        for agg in aggs:
            if getattr(agg, "weight_column", None):
                selected_cols.add(agg.weight_column)

        data = self.levels[src].select(list(selected_cols))
        joined = mapping.join(data, on=self.id_cols[src])

        if upscale:
            exprs = []
            for col, agg in zip(columns, aggs):
                exprs += agg.upscale_aggs([col])
            return joined.group_by(self.id_cols[dst]).agg(exprs)

        cap = [(c, a) for c, a in zip(columns, aggs) if a.mapping != "knn" and self._capacity_ok(a, src, dst)]
        if cap:   # additive columns: split by the area each child covers of its parent (see _capacity_share)
            cap_cols = {c for c, _ in cap}
            part = None
            for c, _a in cap:
                one = self._capacity_share(c, mapping, src, dst)
                part = one if part is None else part.join(one, on=self.id_cols[dst], how="full", coalesce=True)
            rest = [(c, a) for c, a in zip(columns, aggs) if c not in cap_cols]
            if not rest:
                return part
            columns, aggs = [c for c, _ in rest], [a for _, a in rest]
            tail = self._aggregate_edge_batch(columns, aggs, mapping, src, dst, upscale)
            return part.join(tail, on=self.id_cols[dst], how="full", coalesce=True)

        exprs = []
        for col, agg in zip(columns, aggs):
            exprs += agg.downscale_exprs([col], self.id_cols[src])
        result = joined.with_columns(exprs) if exprs else joined

        # A destination row can overlap more than one source row (e.g. a
        # street crossing two tracts, or several knn neighbors), which
        # leaves one fragment row per source it overlaps here. Collapse
        # those fragments back to a single row per destination id, letting
        # each strategy decide how (Sum/SmoothMean add them, most others
        # just keep one).
        consolidate_exprs = []
        for col, agg in zip(columns, aggs):
            consolidate_exprs += agg.consolidate_downscale([col])
        result = result.group_by(self.id_cols[dst]).agg(consolidate_exprs)

        return self._rescale_to_preserve_totals(result, columns, aggs, src)

    def _rescale_to_preserve_totals(
        self,
        result: pl.DataFrame,
        columns: List[str],
        aggs: List[AggregationStrategy],
        src: str,
    ) -> pl.DataFrame:
        """Correct a downscaled column back to matching its source total, where required.

        Most strategies (:class:`~geohierarchy.aggregation.Sum`'s proportional
        split) already reproduce the source total exactly by construction.
        :class:`~geohierarchy.aggregation.SmoothMean`'s spatial blending
        doesn't -- it optimizes for a smooth surface, not an exact
        partition -- so any column whose strategy has
        ``preserve_total=True`` (an absolute/additive quantity, as opposed
        to a relative one with no real total to preserve) gets uniformly
        rescaled here so its grand total across ``result`` matches its
        grand total in ``self.levels[src]``.

        Args:
            result: One row per destination id, columns already aggregated.
            columns: Column names in ``result`` to consider.
            aggs: Their aggregation strategies, same order as ``columns``.
            src: Source level name, to read the target total from.

        Returns:
            ``result`` with any ``preserve_total`` column rescaled in place.
        """
        rescale_exprs = []
        for col, agg in zip(columns, aggs):
            if not agg.preserve_total:
                continue

            src_total = self.levels[src][col].sum()
            dst_total = result[col].sum()
            if not src_total or not dst_total:
                continue

            rescale_exprs.append((pl.col(col) * (src_total / dst_total)).alias(col))

        return result.with_columns(rescale_exprs) if rescale_exprs else result

    # ================================================================
    # CAPACITY SPLIT (additive downscale over a grid that need not cover its parent)
    # ================================================================

    def _capacity_ok(self, agg: AggregationStrategy, src: str, dst: str) -> bool:
        """The capacity split applies to a plain additive (Sum) column between two polygon levels."""
        return (
            self.capacity_split
            and isinstance(agg, Sum)
            and agg.weight_column is None
            and self.geoweight_by.get(src) == "area"
            and self.geoweight_by.get(dst) == "area"
        )

    def _capacity_share(
        self, col: str, mapping: pl.DataFrame, src: str, dst: str, existing: Optional[pl.DataFrame] = None
    ) -> pl.DataFrame:
        """What each child row gets of its parents' totals, by the share of the parent's AREA it covers.

        The old split normalised over the child rows that *exist*: a parent only partly covered by the child level (e.g. a street-touching H3 grid with no cells over
        roads-less land, or a census unit reaching outside the study area) handed its WHOLE total to the few cells present, piling thousands of people onto a single cell.
        Here a child gets ``parent_total * (area of the child inside the parent) / (area of the parent)``: mass over missing cells is simply not allocated, and a fully
        tiled parent is split exactly as before.

        ``existing`` (child id, value) holds children that already have a value (native, or derived from a finer level). They keep it, and only the parent's
        *residual* (its total minus what those children already carry) is split, over the area they do not already cover; so backfilling nulls can no longer count a
        parent's mass twice.

        Pure array arithmetic on integer codes (``np.bincount`` / ``cupy.bincount``): linear in the mapping rows, no per-group Python, and on the GPU when one is usable and
        the mapping is large (see ``_backend``).
        """
        sid, did = self.id_cols[src], self.id_cols[dst]
        pairs = mapping.select([did, sid, "_geoweight"])
        c_codes, c_ids = pd.factorize(pairs[did].to_numpy())
        p_codes, p_ids = pd.factorize(pairs[sid].to_numpy())
        gw = pairs["_geoweight"].to_numpy().astype(np.float64)

        gc, gp = self.geometries[dst], self.geometries[src]
        child_area = pd.Series(gc["area"].to_numpy(), index=gc[did].to_numpy()).reindex(c_ids).to_numpy(dtype=np.float64)
        par_area = pd.Series(gp["area"].to_numpy(), index=gp[sid].to_numpy()).reindex(p_ids).to_numpy(dtype=np.float64)
        lv = self.levels[src]
        par_total = pd.Series(lv[col].to_numpy(), index=lv[sid].to_numpy()).reindex(p_ids).to_numpy(dtype=np.float64)
        has_child = np.zeros(len(c_ids), dtype=bool)
        child_val = np.zeros(len(c_ids))
        if existing is not None and len(existing):
            ev = pd.Series(existing[col].to_numpy(), index=existing[did].to_numpy()).reindex(c_ids).to_numpy(dtype=np.float64)
            has_child = np.isfinite(ev)
            child_val = np.where(has_child, ev, 0.0)

        xp = array_module(len(gw))
        nc, npar = len(c_ids), len(p_ids)
        c, p = xp.asarray(c_codes), xp.asarray(p_codes)
        a = xp.asarray(gw) * xp.asarray(child_area)[c]                 # area of the child inside this parent
        tot_a = xp.bincount(c, weights=a, minlength=nc)
        frac = a / xp.where(tot_a[c] > 0, tot_a[c], 1.0)                # a child straddling parents splits its own mass by area
        has = xp.asarray(has_child)[c]
        have_mass = xp.bincount(p, weights=xp.where(has, xp.asarray(child_val)[c] * frac, 0.0), minlength=npar)
        have_area = xp.bincount(p, weights=xp.where(has, a, 0.0), minlength=npar)
        free_area = xp.bincount(p, weights=xp.where(has, 0.0, a), minlength=npar)
        parea, total = xp.asarray(par_area), xp.asarray(par_total)
        resid = xp.maximum(total - have_mass, 0.0)
        left = parea - have_area
        # (a free area within 0.5% of what is left of the parent counts as tiling it: area is not exactly additive, and a fully tiled parent must split exactly)
        cap = xp.maximum(xp.where(free_area >= 0.995 * left, free_area, left), 1e-12)
        ok = xp.isfinite(total) & xp.isfinite(parea)                   # a parent without a total or an area allocates nothing
        share = xp.where(~has & ok[p], xp.nan_to_num(resid[p]) * a / cap[p], 0.0)
        out = xp.bincount(c, weights=share, minlength=nc)
        got = xp.bincount(c, weights=xp.where(~has & ok[p], 1.0, 0.0), minlength=nc) > 0   # children that received a share from at least one parent
        out, got = to_numpy(out), to_numpy(got)
        return pl.DataFrame({did: pl.Series(did, c_ids[got].tolist(), dtype=self.levels[dst].schema[did]), col: out[got]})   # (a numpy object array of ids would become polars' Object type and not join)

    # ================================================================
    # NULL BACKFILL (NATIVE NULLS ONLY)
    # ================================================================

    def _fill_native_nulls(self, columns: List[str]) -> None:
        """Backfill null cells in a present column from a parent, leaving real values untouched.

        A column can be present at a level (native, or already derived by
        :meth:`_propagate_columns`) while still holding nulls -- e.g. a
        source that legitimately has no value for some rows. Ordinary
        propagation never revisits that column for this level, since
        "present" is all it checks. This fills exactly the null rows, by
        downscaling from a parent that has the column, without touching any
        row that already holds a value. Runs coarsest-to-finest with a
        worklist so a grandparent's values can cascade down through a
        parent that itself just got backfilled.

        Args:
            columns: Propagatable column names to consider.
        """
        queue = deque(self.levels.keys())
        queued = set(queue)

        while queue:
            lev = queue.popleft()
            queued.discard(lev)
            changed = False

            for col in columns:
                if col not in self.levels[lev].columns:
                    continue
                remaining = self.levels[lev][col].null_count()
                if remaining == 0:
                    continue

                for parent in self.parents.get(lev, ()):
                    if (
                        parent not in self.levels
                        or col not in self.levels[parent].columns
                    ):
                        continue
                    agg = self._require_agg(col, parent, _raise=False)
                    if agg is None:
                        continue

                    filled = self._downscale_fill_column(col, agg, src=parent, dst=lev)
                    new_remaining = filled[col].null_count()
                    if new_remaining < remaining:
                        self.levels[lev] = filled
                        changed = True
                        remaining = new_remaining
                    if remaining == 0:
                        break

            if changed:
                for child in self.children.get(lev, ()):
                    if child in self.levels and child not in queued:
                        queue.append(child)
                        queued.add(child)

    def _downscale_fill_column(
        self, col: str, agg: AggregationStrategy, src: str, dst: str
    ) -> pl.DataFrame:
        """Compute ``col``'s downscaled values from ``src`` and coalesce them into ``dst``'s nulls.

        Args:
            col: Column to fill.
            agg: Aggregation strategy registered for ``col`` at ``src``.
                Its ``mapping`` mode (``"overlap"`` or ``"knn"``) picks
                which id-mapping function pairs the rows.
            src: Parent level to downscale from.
            dst: Level whose null ``col`` rows should be filled.

        Returns:
            ``dst``'s table with ``col``'s null rows filled wherever
            ``src`` had a value to offer; non-null rows are unchanged.
        """
        if agg.mapping == "knn":
            cache_key = f"_knn_mapping_{dst}_{src}_{agg.knn_k}_{agg.knn_power}"
            if cache_key not in self._mapping_cache:
                self._mapping_cache[cache_key] = get_knn_mapping(
                    self.geometries[dst],
                    self.geometries[src],
                    self.id_cols[dst],
                    self.id_cols[src],
                    k=agg.knn_k,
                    power=agg.knn_power,
                )
        else:
            cache_key = (
                f"_id_mapping_{dst}_{src}_{agg.geoweighted}_{self.geoweight_by[dst]}"
                f"_{agg.intersection_mode}"
            )
            if cache_key not in self._mapping_cache:
                self._mapping_cache[cache_key] = get_id_mapping(
                    self.geometries[dst],
                    self.geometries[src],
                    self.id_cols[dst],
                    self.id_cols[src],
                    geoweighted=agg.geoweighted,
                    how=self.geoweight_by[dst],
                    intersection_mode=agg.intersection_mode,
                )
        mapping = self._mapping_cache[cache_key]

        if agg.mapping != "knn" and self._capacity_ok(agg, src, dst) and {col, self.id_cols[src]}.issubset(self.levels[src].columns):
            existing = self.levels[dst].select([self.id_cols[dst], col]).drop_nulls(col)
            cand = self._capacity_share(col, mapping, src, dst, existing=existing).rename({col: "_fill_candidate"})
            return (
                self.levels[dst]
                .join(cand, on=self.id_cols[dst], how="left")
                .with_columns(
                    pl.coalesce([pl.col(col), pl.col("_fill_candidate")]).alias(col)
                )
                .drop("_fill_candidate")
            )

        selected_cols = {col, self.id_cols[src]}
        if getattr(agg, "weight_column", None):
            selected_cols.add(agg.weight_column)
        if not selected_cols.issubset(self.levels[src].columns):
            return self.levels[dst]

        data = self.levels[src].select(list(selected_cols))
        joined = mapping.join(data, on=self.id_cols[src])

        exprs = agg.downscale_exprs([col], self.id_cols[src])
        candidate = joined.with_columns(exprs) if exprs else joined
        consolidate_exprs = agg.consolidate_downscale([col])
        candidate = candidate.group_by(self.id_cols[dst]).agg(consolidate_exprs)
        candidate = candidate.select(
            [self.id_cols[dst], pl.col(col).alias("_fill_candidate")]
        )

        return (
            self.levels[dst]
            .join(candidate, on=self.id_cols[dst], how="left")
            .with_columns(
                pl.coalesce([pl.col(col), pl.col("_fill_candidate")]).alias(col)
            )
            .drop("_fill_candidate")
        )
