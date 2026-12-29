"""add_vector_data with a buffer, downscaling."""
import geopandas as gpd
import pytest
from shapely.geometry import box

from geohierarchy import GeoHierarchy, Mean


@pytest.mark.parametrize("mode", [None, "intersects"])
def test_downscale_with_buffer_fills_the_interior(mode):
    # inside the coarse polygon, just past its edge (centre about 5 m out), and far away
    boxes = [box(0.005, 0.002, 0.006, 0.003), box(0.02, 0.002, 0.02009, 0.003), box(0.05, 0.002, 0.051, 0.003)]
    blocks = gpd.GeoDataFrame({"id": ["inside", "near", "far"]}, geometry=boxes, crs=4326)
    coarse = gpd.GeoDataFrame({"rate": [5.0]}, geometry=[box(0, 0, 0.02, 0.01)], crs=4326)
    gh = GeoHierarchy()
    gh.add_level("block", blocks, id_col="id")
    gh.add_vector_data(coarse, "block", columns="rate", agg=Mean(), upscale=False, buffer=10, intersection_mode=mode)
    assert gh.levels["block"]["rate"].to_list() == [5.0, 5.0, 0.0]
