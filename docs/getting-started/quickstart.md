# Quickstart

Two levels; a total given for the city is split between its halves.

```python
import geopandas as gpd
from shapely.geometry import box
from geohierarchy import GeoHierarchy, Sum

city = gpd.GeoDataFrame({"id": ["city"], "population": [1000]}, geometry=[box(-71.12, 42.36, -71.10, 42.37)], crs=4326)
halves = gpd.GeoDataFrame({"id": ["west", "east"]}, crs=4326,
                          geometry=[box(-71.12, 42.36, -71.11, 42.37), box(-71.11, 42.36, -71.10, 42.37)])

gh = GeoHierarchy(crs="EPSG:4326")
gh.add_level("city", city, id_col="id", agg=Sum())
gh.add_level("half", halves, id_col="id", parent="city")

print(gh["half"][["population"]])   # the city total, split
```

Next: [levels and columns](../guide/levels.md).
