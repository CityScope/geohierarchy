import h3
import numpy as np
import pytest

from geohierarchy.h3_convolution import dilate, disk_sum, spacing
from geohierarchy.h3_vector import cell_centres, cell_ids, disk_pairs
from geohierarchy.sphere import sphere_xyz


def _cells(lat, lon, resolution, k):
    ids = cell_ids(list(h3.grid_disk(h3.latlng_to_cell(lat, lon, resolution), k)))
    rng = np.random.default_rng(0)
    return rng.permutation(ids)[: int(0.8 * len(ids))], rng


def test_steps_as_pairs():
    for place in ((40.4, -3.7), (42.36, -71.1), (-36.8, -73.0)):
        ids, rng = _cells(*place, 9, 25)
        v = rng.random((len(ids), 2))
        s = np.argsort(ids)
        i, j = disk_pairs(ids[s], 4)
        want = np.column_stack([np.bincount(i, x[s][j], len(ids)) for x in v.T])
        assert np.allclose(disk_sum(ids, v, k=4)[s], want)


def test_tiles_join(monkeypatch):
    ids, rng = _cells(40.4, -3.7, 9, 40)
    v = rng.random(len(ids))
    whole = disk_sum(ids, v, k=6)
    monkeypatch.setattr("geohierarchy.h3_convolution.TILE", 8)
    assert np.allclose(disk_sum(ids, v, k=6), whole)


def test_radius_is_a_circle():
    ids, rng = _cells(40.4, -3.7, 10, 30)
    v = rng.random(len(ids))
    xyz = sphere_xyz(*cell_centres(ids))
    want = ((np.linalg.norm(xyz[:, None] - xyz[None], axis=2) <= 1000) * v).sum(1)
    assert np.abs(disk_sum(ids, v, 1000) / want - 1).mean() < 0.04


def test_near_a_pentagon():
    p = h3.get_pentagons(7)[0]
    ids = np.sort(cell_ids(list(h3.grid_disk(p, 6))))
    i, _ = disk_pairs(ids, 2)
    assert np.allclose(disk_sum(ids, np.ones(len(ids)), k=2), np.bincount(i))


def test_dilate():
    ids = cell_ids([h3.latlng_to_cell(40.4, -3.7, 11)])
    k = round(800 / spacing(ids))
    assert len(dilate(ids, 800)) == 3 * k * (k + 1) + 1
    assert len(dilate(ids[:0], 800)) == 0


def test_wrong_input():
    ids = cell_ids([h3.latlng_to_cell(40.4, -3.7, 11)])
    with pytest.raises(ValueError):
        disk_sum(ids, [1.0])
    with pytest.raises(ValueError):
        disk_sum(np.r_[ids, ids], [1.0, 1.0], k=1)
