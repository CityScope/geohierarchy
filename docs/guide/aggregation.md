# Aggregation strategies (`geohierarchy.aggregation`)

| Strategy | Use for | Upscale | Downscale |
|---|---|---|---|
| `Sum()` | Additive counts (population, vehicles) | Sum, optionally weighted | Proportional split |
| `Mean()` | Rates, scores, prices | (Weighted) average | Broadcast if weighted, otherwise left for the caller |
| `Max()` / `Min()` | Extremes | Max / min | Not defined (no meaningful split) |

Any strategy can be made `geoweighted=True` to additionally weight rows by
their fraction of geometric overlap (area or length) with the destination
geometry — the right choice whenever geometries don't align exactly.

`aggregation_strategy(upscale, downscale)` combines one strategy's upscale
behavior with another's downscale behavior, for the rare case where they
need to differ.

When a destination geometry overlaps more than one source row during a
downscale (e.g. a street crossing two tracts), each strategy decides how
to combine the resulting fragments via `consolidate_downscale`: `Sum`
adds them (so the total is still conserved), `Max`/`Min` take the
max/min, and everything else (including `Mean`) just keeps one -- correct
by construction, since a broadcast value is identical across fragments.

## Working with non-polygon and H3 layers

Any level's geometry can be polygons, lines, points, or H3 cells -- the
graph, propagation, and aggregation logic don't care, only `geoweight_by`
(`"area"` vs `"length"`) changes based on geometry type, and it's
auto-detected.

- `h3_cells(geometry, resolution)` vectorizes an H3 grid covering
  `geometry` into ordinary polygons (an `"h3"` id column + geometry), so
  the result works directly with `add_level` as a core layer, or with
  `add_vector_data`/`add_raster_data` as non-layer source data.
- A LineString level (e.g. street segments) can sit anywhere in the graph
  -- as a child receiving disaggregated polygon data, or as a source
  whose own columns upscale into a polygon parent.
- Real-world id columns are not always clean: some GIS exports (OSM
  street graphs in particular) have duplicate or list-valued id columns.
  Prefer leaving `id_col=None` (an auto-generated positional id) unless
  the source column is a genuine unique key.

## Non-linear graphs

A level is not limited to one parent and one child:

```python
gh.add_level("cells", cells_gdf, id_col="id", agg=Sum(), parent=["region_a", "region_b"])
```

Here `cells` feeds two unrelated parents — a column summed at `cells`
correctly reaches both `region_a` and `region_b`.
