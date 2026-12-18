import numpy as np

from geohierarchy import resolution as rs


def test_equivalent_cells_and_labels():
    # polygon 0: 4 rural clusters | 1: 2 urban centres | 2: 3 urban centres | 3: 16 rural clusters | 4: 40 suburban | 5: 100 rural clusters | 6: only very low density | 7: 8 low density
    poly = np.concatenate([[0] * 4, [1] * 2, [2] * 3, [3] * 16, [4] * 40, [5] * 100, [6] * 5, [7] * 8])
    smod = np.concatenate([[13] * 4, [30] * 2, [30] * 3, [13] * 16, [21] * 40, [13] * 100, [11] * 5, [12] * 8])
    E, n = rs.equivalent_cells(poly, smod, 8)
    assert E.tolist() == [4, 8, 12, 16, 80, 100, 0, 6] and n.tolist() == [4, 2, 3, 16, 40, 100, 5, 8]
    lab = rs.polygon_resolution(E, n, [1.0] * 8)
    assert lab.tolist() == [rs.HIGH, rs.HIGH, rs.MEDIUM, rs.MEDIUM, rs.VERY_LOW, rs.VERY_LOW, rs.MEDIUM, rs.MEDIUM]   # 2 centre cells tolerated; 5 cells of very low density: medium
    assert rs.polygon_resolution([40.0, 64.0, 65.0], [20, 30, 30]).tolist() == [rs.LOW, rs.LOW, rs.VERY_LOW]
    assert rs.polygon_resolution([0.0, 0.0, 8.0], [0, 1, 2], [1.0, 1.4, 1.2]).tolist() == [rs.HIGH, rs.HIGH, rs.HIGH]   # no cell centre or at most 2 cells, below 1.5 km2: high
    assert rs.polygon_resolution([0.0, 0.0, 8.0], [0, 1, 2], [1.5, 3.0, 2.0]).tolist() == [rs.MEDIUM, rs.MEDIUM, rs.MEDIUM]   # the same polygons at 1.5 km2 or more
    assert rs.polygon_resolution([0.0], [3], [1.0]).tolist() == [rs.MEDIUM]                                           # 3 cells that all weigh 0
    assert rs.cell_weights([10, 11, 12, 13, 21, 22, 23, 30, 0]).tolist() == [0, 0, 0.75, 1, 2, 2.5, 3, 4, 0]


def test_cells_and_coalesce():
    lab = rs.polygon_resolution([2.0, 40.0], [2, 20])
    cells = rs.to_cells(lab, [0, 1, 1, -1])
    assert cells.tolist() == [rs.HIGH, rs.LOW, rs.LOW, -1]
    v, s, r = rs.coalesce([[0.4, 0.4, np.nan], [0.1, np.nan, 0.3]], [rs.MEDIUM, [rs.HIGH, rs.HIGH, rs.HIGH]])   # equal quality: the finest resolution
    assert v.tolist() == [0.1, 0.4, 0.3] and s.tolist() == [1, 0, 1] and r.tolist() == [rs.HIGH, rs.MEDIUM, rs.HIGH]
    assert rs.at_least(r).tolist() == [True, False, True]
    assert abs(rs.share_high(r, [1, 1, 2]) - 0.75) < 1e-9
    v, s, r = rs.coalesce([[np.nan], [np.nan]], [rs.MEDIUM, rs.HIGH])
    assert np.isnan(v[0]) and r[0] == -1 and s[0] == -1


def test_rules_are_configurable():
    r = rs.DEFAULT_RULES.replace(weights={13: 2.0, 30: 1.0}, high_max=2.0, medium_max=3.0, low_max=4.0, high_max_cells=0)
    E, n = rs.equivalent_cells([0, 0, 1, 1, 1], [13, 30, 13, 13, 11], 2, r)
    assert E.tolist() == [3.0, 4.0] and n.tolist() == [2, 3]
    assert rs.polygon_resolution(E, n, None, r).tolist() == [rs.MEDIUM, rs.LOW]
    assert rs.polygon_resolution(E, n).tolist() == [rs.HIGH, rs.HIGH]    # default limits and cell count (E <= 4)


def test_area_caps_the_label():
    # four polygons with no cells that count (cell rules alone: high): the area decides
    lab = rs.polygon_resolution([4.0] * 5, [10] * 5, [5.0, 5.1, 20.0, 100.0, 100.1])
    assert lab.tolist() == [rs.HIGH, rs.MEDIUM, rs.MEDIUM, rs.LOW, rs.VERY_LOW]
    assert rs.polygon_resolution([10.0], [10], [3.0]).tolist() == [rs.MEDIUM]    # the cells decide when the area is small


def test_coalesce_rule_submunicipal_then_quality_then_resolution():
    nan = np.nan
    real, survey, accurate, model = [1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, nan], [3.0, 3.0, nan, nan], [4.0, 4.0, 4.0, 4.0]
    q = [rs.COUNT, rs.SURVEY, rs.ACCURATE_MODEL, rs.MODEL]
    res = [rs.LOW, rs.MEDIUM, rs.HIGH, rs.HIGH]
    # every source submunicipal: real over survey over accurate model over model, whatever the resolution
    v, s, _ = rs.coalesce([real, survey, accurate, model], res, quality=q, submunicipal=[True] * 4)
    assert s.tolist() == [0, 0, 0, 0]
    # the real source is municipal: the submunicipal ones compete (survey first, then accurate model, then model)
    v, s, _ = rs.coalesce([real, survey, accurate, model], res, quality=q, submunicipal=[False, True, True, True])
    assert s.tolist() == [1, 1, 1, 3]
    # only the model is submunicipal: it wins over the municipal real and survey data
    v, s, _ = rs.coalesce([real, survey, model], [rs.LOW, rs.MEDIUM, rs.HIGH], quality=[rs.COUNT, rs.SURVEY, rs.MODEL], submunicipal=[False, False, True])
    assert s.tolist() == [2, 2, 2, 2]
    # nothing submunicipal: all compete by quality, then resolution
    v, s, _ = rs.coalesce([survey, real], [rs.HIGH, rs.LOW], quality=[rs.SURVEY, rs.COUNT], submunicipal=[False, False])
    assert s.tolist() == [1, 1, 1, 1]
    # equal quality and submunicipality: the finest resolution, then the order given
    v, s, r = rs.coalesce([[1.0, 1.0], [2.0, 2.0]], [[rs.MEDIUM, rs.HIGH], [rs.HIGH, rs.HIGH]], quality=[rs.SURVEY, rs.SURVEY], submunicipal=[True, True])
    assert s.tolist() == [1, 0] and r.tolist() == [rs.HIGH, rs.HIGH]
    v, s, r = rs.coalesce([[nan], [nan]], [rs.MEDIUM, rs.HIGH])
    assert np.isnan(v[0]) and s[0] == -1 and r[0] == -1
