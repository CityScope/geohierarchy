"""Write the small interactive map of the docs (`docs/maps/hierarchy.html` and its `tiles/` folder) from real US Census boundaries; offline, a few seconds.

    python docs/make_maps.py
"""
import shutil
from pathlib import Path

import geopandas as gpd

from geohierarchy import GeoHierarchy, Sum, h3_cells
from geohierarchy.maps.folium.render import HierarchyMap
from geohierarchy.maps.maplibre.render import save_maplibre

OUT = Path(__file__).resolve().parent / "maps"
FILES = Path(__file__).resolve().parents[1] / "tests" / "test_files"   # real US Census boundaries
CRS = 32619                                                            # UTM 19N, metres


def main() -> None:
    """Worcester County (Massachusetts): county > tracts > H3 cells, with the share of water of each tract handed down to the cells, saved as a map."""
    county = gpd.read_file(FILES / "county.gpkg").query("GEOID == 25027").to_crs(CRS)
    tract = gpd.read_file(FILES / "tract.gpkg").to_crs(CRS)
    tract = tract[tract["GEOID"].astype(str).str.startswith("25027")]
    for d in (county, tract):
        d["GEOID"] = d["GEOID"].astype(str)
        d["land_km2"] = d["ALAND"] / 1e6
        d["water_share"] = (d["AWATER"] / (d["ALAND"] + d["AWATER"])).round(3)
    gh = GeoHierarchy()
    gh.add_level("county", county[["GEOID", "land_km2", "water_share", "geometry"]], id_col="GEOID", agg=Sum())
    gh.add_level("tract", tract[["GEOID", "land_km2", "water_share", "geometry"]], id_col="GEOID", agg=Sum(), parent="county")
    gh.add_level("h3", h3_cells(county, resolution=6).assign(visits=1), id_col="h3", agg=Sum(), parent="tract")
    hmap = HierarchyMap(gh, levels=["county", "tract", "h3"], tiles_dir=str(OUT / "tiles"))
    colour = {"fill-color": ["interpolate", ["linear"], ["get", "water_share"], 0, "#1a9850", 0.04, "#fee08b", 0.12, "#2c7fb8"], "fill-opacity": 0.6, "fill-outline-color": "#555"}
    for level in ("county", "tract", "h3"):
        hmap.configure_level(level, maplibre_paint=colour, popup_fields=["water_share", "land_km2"])
    hmap.build()
    OUT.mkdir(exist_ok=True)
    save_maplibre(hmap, str(OUT / "hierarchy.html"), title="geohierarchy")
    for d in (OUT / "tiles").iterdir():   # the page reads the .pmtiles files only: drop the loose tile folders
        if d.is_dir():
            shutil.rmtree(d)


if __name__ == "__main__":
    main()
