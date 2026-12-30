# Areal interpolation

Move a value $y_s$ from source areas $s$ to different target areas $t$ ([Goodchild et al. 1993](references.md#good)).

**Area weighting** (even spread):

$$\hat y_t=\sum_s y_s\frac{|s\cap t|}{|s|}$$

**Dasymetric** ([Wright 1936](references.md#wright); [Eicher & Brewer 2001](references.md#eicher); [Mennis 2003](references.md#mennis)): spread by a weight $w_i$ (e.g. floor area) on pieces $i$:

$$\hat y_i=y_s\frac{w_i}{\sum_{k\in s}w_k}$$

Source totals are kept (pycnophylactic property, [Tobler 1979](references.md#tobler)).

| Formula | Function |
|---|---|
| overlap fractions | `utils.get_id_mapping(intersection_mode="exact")` |
| split by weight | `aggregation.divide_expr` (`Sum`) |
| share by covered parent area | `GeoHierarchy(capacity_split=True)`, default |
| polygons to H3 by floor area | `cell_resample.polygons_to_cells` |
| by unit centres | `layer_resample.split` |

With `capacity_split`, child $i$ gets $y_s|i\cap s|/|s|$; area without a child stays unassigned. `polygons_to_cells` uses residential floor area for residents, non-residential for workplaces, else total, else equal parts.

!!! note
    Without weight and capacity split, `Sum` ignores child size. Set `weight_column`.

**Example.** A Cambridge tract with 4,000 residents; half A has 25 % of the area but 75 % of the homes. Area weighting: A = 1,000. Dasymetric: A = 3,000.
