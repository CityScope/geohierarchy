# Levels and columns

## Core concepts

- **Level** — a named layer with its own geometry (polygons, lines, points,
  H3 cells, ...) and attribute table, added with `add_level`.
- **Graph** — levels are wired together with `parent=`/`child=`. A level can
  have any number of parents and children, so the graph can branch and
  merge — it does not have to be a tree.
- **Aggregation strategy** — describes how a column resamples in both
  directions: *upscale* (many fine rows → one coarse row, e.g. `Sum`,
  `Mean`, `Max`, `Min`) and *downscale* (one coarse row → many fine rows,
  e.g. splitting a `Sum` proportionally, or broadcasting a weighted
  `Mean`).
- **Propagation** — fills in every propagatable column at every level it's
  missing from. A level's own native values (set at `add_level` time or
  injected later) are **never overwritten**. This happens **automatically**:
  `add_level`, `set_aggregation`, `add_vector_data`, `add_raster_data`,
  `exclude_column`, and `include_column` all call `propagate()` for you
  after they change anything that could affect it, so there's normally no
  need to call it yourself (it stays available for explicit/idempotent use,
  e.g. after mutating `hierarchy.levels[...]` directly).
- **Non-layer data** — `add_vector_data` / `add_raster_data` bring in an
  external GeoDataFrame or raster as a one-off source of columns for a
  single level, without adding it to the hierarchy graph.

## Methods

### `GeoHierarchy(crs="EPSG:4326")`

Creates an empty hierarchy. Every level's geometry is reprojected to `crs`.

### `add_level(name, gdf, id_col=None, agg=None, parent=None, child=None, geoweight_by=None)`

Registers a level.

| Argument | Meaning |
|---|---|
| `name` | Unique level name. |
| `gdf` | Source geometries + attribute columns. |
| `id_col` | Existing unique-id column in `gdf`. Auto-generated if omitted. |
| `agg` | An `AggregationStrategy`, or `{column: strategy}`, applied to every propagatable column in `gdf`. Can be left `None` if strategies are registered separately with `set_aggregation`. |
| `parent` / `child` | A level name or list of names to link into the graph. Either side may have any number of links. |
| `geoweight_by` | `"area"` or `"length"`, used to weight spatial overlaps when this level is a source. Auto-detected from geometry type. |

Geometry-derived columns (`area`, `length`, bounds, centroid, geometry
type) are computed automatically and never propagate. `propagate()` runs
automatically at the end of this call -- if `parent`/`child` connects this
level to levels that already hold propagated (non-native) values, those
are dropped and recomputed first, since the new edge might now offer a
higher-priority (child) source for them.

### `set_aggregation(column, agg=None, level=None, *, upscale=None, downscale=None)`

The single place aggregation strategies are registered or changed:

- `set_aggregation("population", Sum())` — default for that column everywhere.
- `set_aggregation(None, Sum(), level="block")` — default for every column native to `"block"`.
- `set_aggregation("population", Max(), level="block")` — overrides the column default, but only when propagating *from* `"block"`.
- `set_aggregation("income", upscale=Mean(weight_column="population"), downscale=Max())` — different
  behavior for each direction, instead of a single `agg` used both ways.

Changing a column's (or level's) strategy invalidates any values already
derived from it and immediately calls `propagate()`, which recomputes them
with the new rule instead of leaving stale values behind. (The one case
this is skipped is registering a strategy for a column that doesn't exist
at any level yet -- nothing to propagate until it does.)

### `exclude_column(column)` / `include_column(column)`

Control which columns `propagate()` actually considers — the "propagation
column list" — independently of registering an aggregation strategy:

- `exclude_column("internal_notes")` — opts a column out. Its native
  values (wherever it was originally set) are kept, but any copies it
  had picked up at other levels are deleted immediately, and future
  propagation skips it — no aggregation strategy is required for an
  excluded column.
- `include_column("internal_notes")` — re-enables it and immediately
  fills it in everywhere again (a strategy must already be registered for
  that to succeed).
- `hierarchy.propagation_columns` — read-only set of columns currently
  eligible for propagation, i.e. every registered column minus geometry
  metadata/id columns and anything excluded.

### `propagate()`

Fills every propagatable column into every level it's missing from. Called
automatically by every method above -- see "Core concepts" -- so it's
rarely called directly. The one time you need it yourself is after
mutating `hierarchy.levels[name]` in place, which bypasses the column
registry entirely.

- **Upscaling**: a level's data is aggregated into its parent(s).
- **Downscaling**: a level's data is disaggregated into its child(ren).
- The upscale pass always finishes before the downscale pass starts, so
  **if a level could get a column from either a child or a parent, the
  child wins**.
- Native values are never overwritten. Calling `propagate()` repeatedly is
  a no-op once every level is filled.
- Never raises for a missing aggregation strategy: a column that needs one
  to cross an edge is skipped (left missing at the levels it couldn't
  reach) and a `UserWarning` is emitted pointing at `set_aggregation()`,
  so one column with no strategy yet can't block unrelated changes
  elsewhere in the hierarchy -- important since propagation now runs
  automatically after nearly every call.

### `add_vector_data(gdf, level, columns=None, agg=None, geoweight_by=None, upscale=None, buffer=0, fill_null=0)`

Injects columns from an external GeoDataFrame into one level, without
adding it to the graph. Direction (`upscale`) is auto-detected by comparing
typical geometry sizes unless given explicitly. `agg` is also registered
for the column going forward, so `propagate()` knows how to move it to
every other level afterward.

### `add_raster_data(raster, column, level, agg=None, upscale=True, transform=None, crs=None)`

Same idea as `add_vector_data`, but the source is a raster (file path or
in-memory array); it's vectorized to pixel-centroid points first.

### `get_level(name)` / `hierarchy[name]`

Returns a level's geometry joined with its full attribute table, as a
GeoDataFrame.
