import h3
import numpy as np
import pandas as pd
import polars as pl

from geohierarchy.h3_vector import cell_centres, cell_ids, cell_text, disk_pairs, parents


def test_as_the_h3_package():
    cells = sorted(h3.grid_disk(h3.latlng_to_cell(40.4, -3.7, 9), 12))
    ids = np.array([int(c, 16) for c in cells], np.uint64)
    for form in (cells, np.array(cells), pd.Series(cells), pl.Series(cells), ids):
        assert (cell_ids(form) == ids).all()
    assert len(cell_ids([])) == 0
    assert (cell_text(ids) == np.array(cells)).all()
    assert np.allclose(np.column_stack(cell_centres(ids)), [h3.cell_to_latlng(c) for c in cells])
    assert (parents(ids, 7) == [int(h3.cell_to_parent(c, 7), 16) for c in cells]).all()


def test_neighbours():
    ids = np.sort(cell_ids(list(h3.grid_disk(h3.latlng_to_cell(40.4, -3.7, 8), 5))))
    i, j = disk_pairs(ids, 2, block=30)
    text = cell_text(ids)
    want = {(a, b) for a in range(len(ids)) for b in range(len(ids)) if h3.grid_distance(text[a], text[b]) <= 2}
    assert set(zip(i.tolist(), j.tolist())) == want and len(i) == len(want) and (np.diff(i) >= 0).all()
