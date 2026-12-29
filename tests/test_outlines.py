import h3
import shapely
from geohierarchy import outlines as o
from shapely.geometry import box

A, B = box(0, 0, 0.1, 0.1), box(0.3, 0, 0.4, 0.1)


def test_one_piece_joins_parts_and_fills_holes():
    ring = A.difference(box(0.04, 0.04, 0.06, 0.06))
    assert o.one_piece(ring).equals(A)
    joined = o.one_piece(shapely.union_all([A, B]))
    assert joined.geom_type == "Polygon" and joined.buffer(1e-6).contains(A) and joined.buffer(1e-6).contains(B)


def test_outline_keeps_islands_and_drops_slivers():
    g = shapely.union_all([A, B, box(1, 0, 1.0001, 0.0001)])
    assert len(o.outline(g).geoms) == 2


def test_land_outline_cuts_strips_and_empty_parts():
    g = shapely.union_all([A, B, box(0.1, 0.05, 0.3, 0.051)])      # a causeway joins them
    land = o.cells_cover([h3.latlng_to_cell(0.05, 0.05, 11)])
    out = o.land_outline(g, land)
    assert out.geom_type == "Polygon" and out.area < 1.05 * A.area
    assert o.land_outline(g, None).area >= g.area - 1e-12
