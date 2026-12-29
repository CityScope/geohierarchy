---
title: geohierarchy
headline: "One dataset, every geographic level"
lead: "Counties, tracts, blocks, H3 cells and streets in one graph. Columns are filled at every level."
start: getting-started/installation/
examples: examples/cambridge_map/
art: "Cambridge covered by H3 hexagons of three sizes"
steps:
  - title: Add levels
    text: "Polygons, lines, points or H3 cells, linked as parents and children."
    code: "add_level()"
  - title: Choose rules
    text: "Sum, Mean, Max or Min, up and down."
    code: "set_aggregation()"
  - title: Read any level
    text: "Missing columns are filled; native values are never overwritten."
    code: "gh[name]"
install: |
  pip install "geohierarchy @ git+https://github.com/CityScope/geohierarchy.git"
usage: |
  from geohierarchy import GeoHierarchy, Sum
  
  gh = GeoHierarchy()
  gh.add_level("county", county, id_col="GEOID", agg=Sum())
  gh.add_level("tract", tract, id_col="GEOID", parent="county")
  gh["tract"]
---

## Map

Worcester County, Massachusetts: county, tracts and H3 cells by share of water.

<iframe src="maps/hierarchy.html" title="geohierarchy map" style="width:100%;height:420px;border:1px solid #e6e6e6"></iframe>
