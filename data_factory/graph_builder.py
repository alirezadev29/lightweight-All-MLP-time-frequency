import numpy as np


def build_graph(data, mode='auto', local_size=[5], global_size=[15], threshold=0.5,
                use_abs=True, self_loops=True, normalize=True, k=None):
    """Estimate a sparse adjacency matrix from the training split.

    Parameters
    ----------
    data : array-like
        Training samples.  ``[T, C]`` (or ``[N, L, C]``) where ``C`` is the
        number of sensors/channels.
    mode : {'auto', 'sensor', 'temporal'}
        ``sensor`` -> Pearson correlation between channels.
        ``temporal`` -> no cross-channel graph (identity); used for univariate
        datasets where a sensor graph would be trivial.

    Returns
    -------
    dict
        ``{'0': A}`` with ``A`` of shape ``[C, C]``, row-normalised when
        ``normalize=True``.
    """
    adj_dict = {}
    data = np.asarray(data, dtype=np.float64)

    if data.ndim == 1:
        data = data[:, None]
    # [samples, window, channels] -> [samples * window, channels]
    if data.ndim == 3:
        data = data.reshape(-1, data.shape[-1])

    num_features = data.shape[-1]

    if mode == 'auto':
        mode = 'sensor' if num_features > 1 else 'temporal'

    if mode == 'sensor' and num_features > 1:
        # Pearson correlation between sensors
        corr = np.corrcoef(data, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

        if use_abs:
            corr = np.abs(corr)

        # ---- Threshold sparsification (Idea #1) ----
        # Keep only edges whose |correlation| is at least ``threshold``.
        # Weak/near-zero correlations are removed before normalization.
        # (Before this fix the ``threshold`` argument was silently ignored in
        # sensor mode and only top-k sparsified the graph.)
        if threshold is not None and threshold > 0:
            keep = corr >= float(threshold)
            np.fill_diagonal(keep, True)  # self-loops are handled just below
            corr = corr * keep

        # ---- Sparse Graph Correlation (Idea #1): Top-k sparsification ----
        # Keep only the top-k strongest connections per sensor (row-wise),
        # while always preserving the self-loop (diagonal = 1).
        # This is more adaptive than a fixed threshold and works well across
        # datasets with different correlation distributions.
        if k is not None and k > 0:
            for i in range(num_features):
                # Create a copy of the row, exclude diagonal from top-k consideration
                row = corr[i].copy()
                row[i] = -np.inf  # exclude diagonal from top-k consideration
                # Get indices of top-k values (excluding diagonal), sorted descending
                sorted_idx = np.argsort(row)[::-1]
                topk_idx = sorted_idx[:k]
                # Create mask: keep top-k entries + diagonal
                mask = np.zeros(num_features, dtype=bool)
                mask[topk_idx] = True
                mask[i] = True  # always keep diagonal
                # Apply mask: zero out non-top-k entries
                corr[i, :] = corr[i, :] * mask

        if self_loops:
            np.fill_diagonal(corr, 1.0)

        if normalize:
            row_sum = np.sum(corr, axis=1)
            row_sum[row_sum == 0] = 1.0
            corr = corr / row_sum[:, np.newaxis]

        adj_dict['0'] = corr
    else:
        # univariate / temporal mode: identity (no cross-channel edges)
        adj_dict['0'] = np.eye(num_features)

    return adj_dict


def graph_summary(adj_np):
    lines = []
    for k, v in adj_np.items():
        nnz = int(np.count_nonzero(v))
        total = int(v.size)
        density = 100.0 * nnz / max(total, 1)
        lines.append('Adjacency {}: shape={}, non-zeros={} ({:.1f}% dense)'.format(
            k, tuple(v.shape), nnz, density))
    return '\n'.join(lines)
