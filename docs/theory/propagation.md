# Propagation

Levels form a parent-child graph. **Native** columns are yours; **derived** ones are computed. `GeoHierarchy.propagate` runs:

1. **up**: aggregate children into parents;
2. **down**: split or copy parents into children;
3. **null fill**: fill missing cells from a parent.

Up first, so finer data win. Native values are never overwritten. A column without a strategy stays missing (warning). `source_choice.rank_sources` ranks native sources: finer, complete, least uncovered, closest size.

!!! note
    Splits outside the capacity split are rescaled to the grand total: the share of a childless parent goes to other children.

**Example.** Two Cambridge tracts of 400 and 600 people give a town total of 1,000; two equal blocks in the first get 200 each.
