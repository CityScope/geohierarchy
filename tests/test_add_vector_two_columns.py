"""add_vector_data must keep every column when one of them already exists in the hierarchy."""
import geopandas as gpd
import pytest
from shapely.geometry import box

from geohierarchy import GeoHierarchy, Mean, Sum


def test_second_column_already_known_is_kept():
    crs = "EPSG:3857"
    town = gpd.GeoDataFrame({"id": ["t"], "income": [10.0]}, geometry=[box(0, 0, 2, 1)], crs=crs)
    blocks = gpd.GeoDataFrame({"pop": [1.0, 3.0], "income": [10.0, 20.0]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=crs)
    gh = GeoHierarchy(crs=crs)
    gh.add_level("town", town, id_col="id", agg={"income": Mean(weight_column="pop")})   # "income" is already a column
    gh.add_level("cell", gpd.GeoDataFrame({"c": ["a"]}, geometry=[box(0, 0, 2, 1)], crs=crs), id_col="c")

    gh.add_vector_data(blocks, level="cell", columns=["pop", "income"], agg={"pop": Sum(), "income": Mean(weight_column="pop")})

    assert gh["cell"]["pop"].iloc[0] == pytest.approx(4.0)
    assert gh["cell"]["income"].iloc[0] == pytest.approx(17.5)
