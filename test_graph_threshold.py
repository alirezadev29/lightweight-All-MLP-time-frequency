"""Sanity checks for threshold / top-k sparsification in build_graph."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_factory.graph_builder import build_graph, graph_summary


def main():
    train = np.load(os.path.join('dataset', 'SKAB', 'SKAB_train.npy'))
    corr = np.abs(np.corrcoef(train, rowvar=False))
    off = corr.copy()
    np.fill_diagonal(off, 0.0)

    # 1) threshold only (k=0): weak edges must be removed
    for th in (0.3, 0.5, 0.7):
        adj = build_graph(train, mode='sensor', threshold=th, k=0)['0']
        expected_off = int((off >= th).sum())
        nonzero_off = int((adj > 0).sum()) - adj.shape[0]  # subtract self-loops
        assert nonzero_off == expected_off, (th, nonzero_off, expected_off)
        assert np.allclose(adj.sum(axis=1), 1.0), 'rows must be normalized'
        assert np.all(np.diag(adj) > 0), 'self-loops must remain'
        print('threshold={:.1f}: off-diagonal non-zeros={} (expected {}), density={:.1f}%'.format(
            th, nonzero_off, expected_off, 100.0 * np.count_nonzero(adj) / adj.size))

    # 2) threshold + top-k: at most k off-diagonal entries per row
    for k in (1, 2, 3):
        adj = build_graph(train, mode='sensor', threshold=0.5, k=k)['0']
        for i in range(adj.shape[0]):
            row = adj[i].copy()
            row[i] = 0.0
            assert np.count_nonzero(row) <= k, (k, i, row)
        assert np.allclose(adj.sum(axis=1), 1.0)
        print('threshold=0.5, k={}: non-zeros={} -> {}'.format(
            k, np.count_nonzero(adj), graph_summary({'0': adj})))

    # 3) univariate temporal mode stays identity
    adj_uni = build_graph(train[:, :1], mode='temporal')['0']
    assert np.allclose(adj_uni, np.eye(1))
    print('univariate temporal mode: identity OK')

    print('All graph threshold/top-k checks passed.')


if __name__ == '__main__':
    main()
