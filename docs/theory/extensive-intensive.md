# Extensive and intensive variables

**Extensive** values add up (population). **Intensive** ones do not (income, rates, densities).

| Kind | Up | Down | Strategy |
|---|---|---|---|
| extensive | $\sum_i y_i$ | split by weight | `Sum` |
| intensive | $\sum w_ix_i/\sum w_i$ | child copies parent | `Mean(weight_column=...)` |
| extremes | max, min | none | `Max`, `Min` |

See `aggregation.sum_agg`, `mean_agg`. Missing rows are skipped; an empty group is missing, not 0. Unweighted `Mean` ignores population. `aggregation_strategy` mixes up and down rules.

`SmoothMean` blends the $k$ nearest sources with weights $d^{-p}$, to avoid blocky results. With `density=True` it blends $y/A$ and rescales to the total.

Medians cannot be rebuilt from parts; their mean is an approximation.

**Example.** Two Cambridge tracts: 1,000 people at income 60,000 and 3,000 at 100,000. Weighted mean: 90,000 (unweighted: 80,000, wrong).
