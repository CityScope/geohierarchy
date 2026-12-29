# How levels connect, and which level a column comes from

Levels may be polygons, H3 cells or raster grids; `GeoHierarchy.add_level` detects the kind. How two levels relate is **measured**, never declared
(`geohierarchy.connections`; every unit is placed by its centre, so no polygons are made for cells or pixels):

```python
h.connection("block", "district", aoi)   # {'contained', 'crossing', 'ratio_min', 'ratio_max', 'complete'}  (cached; cleared when a level is replaced)
h.uncovered("district", "partial", aoi)  # share of the district's area, inside the AOI, that the other level leaves without data
```

`complete` means the fine units add up to the coarse ones within 2 % of their area, lie inside them and cross no border (100 m tolerance).

When several levels hold a column, `h.sources_for(column, target, aoi)` ranks them (`geohierarchy.source_choice`):
0. a level that already has the column is never overwritten; 1. a native download at the target is used as is; 2. finer sources before coarser ones;
3. a complete connection before an incomplete one; 4. the smallest uncovered share of the target.

`geohierarchy.layer_resample` moves values between any two kinds of layer (`assign`, `aggregate` with `sum` or weighted `mean`, `split` in proportion to weights, `lost`).
`geohierarchy.resolution.coalesce` chooses, cell by cell, among several sources of one quantity: submunicipal sources first if any has a value, then
real > survey > accurate model > model, then the best resolution label, then the given order.
