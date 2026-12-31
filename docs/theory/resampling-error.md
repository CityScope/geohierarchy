# Resampling error

Errors grow with uneven data and small targets ([Fisher & Langford 1995](references.md#fisher)).

Share of weight misplaced by assigning units by centre (`assignment.centroid_error`):

$$e=\frac{\sum_iw_i(1-a_i)}{\sum_iw_i}$$

$a_i$: fraction of unit $i$ inside the coarse unit of its centre; $w_i$: area or a column. `choose_method` takes the centroid if max fine area ≤ 2 % of min coarse area, the intersection if median fine ≥ 50 % of median coarse, else the centroid when $e\le2\%$.

Losses: `layer_resample.lost`, `connections.uncovered_fraction`; `polygons_to_cells` reports unplaced counts and `rescale_to_totals` restores them.

**Resolution label** (`resolution.polygon_resolution`): $E$ = sum of settlement weights (0 water to 4 urban centre) of 1 km cells in a polygon. `HIGH` if $E\le4$ (or ≤2 cells and <1.5 km²), `MEDIUM` ≤16, `LOW` ≤64, else `VERY_LOW`. Area limits of 5, 20, 100 km² can only lower it. The label belongs to the polygon, so a value keeps it when it is resampled.

**Example.** A Cambridge block with 70 % inside the neighbourhood of its centre: $e=0.3$, so intersect. A 3 km² polygon with three urban-centre cells ($E=12$) is `MEDIUM`.
