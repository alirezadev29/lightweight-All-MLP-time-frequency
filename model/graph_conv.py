import torch
import torch.nn as nn


class GraphFeatureFusion(nn.Module):
    """Lightweight sparse-graph branch (no torch_geometric / dgl needed).

    The adjacency matrix is *not* a parameter: it is estimated once from the
    training split (see ``data_factory/graph_builder.py``) and injected through
    ``forward(..., adj)``.  The only learnable quantity here is a scalar gate
    that blends the graph-mixed features with the plain MLP features, so the
    branch adds a single parameter to the model.
    """

    def __init__(self, local_size, global_size, num_channels, mode='sensor', gate=1.0):
        super().__init__()
        self.mode = mode
        self.num_channels = num_channels
        self.gate = nn.Parameter(torch.tensor(float(gate), dtype=torch.float32))

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _get_adj(adj):
        """Accept either a dict ``{'0': A}`` or a bare tensor."""
        if adj is None:
            return None
        if isinstance(adj, dict):
            if '0' not in adj:
                return None
            adj = adj['0']
        if not torch.is_tensor(adj):
            return None
        return adj

    def prepare(self, index, x_local, x_global, adj):
        """Mix features across the channel (sensor) dimension.

        ``x_local`` / ``x_global`` are ``[B, L, C, N]``; the graph mixes ``C``:

            out[b, l, i, n] = sum_j A[i, j] * x[b, l, j, n]

        In ``temporal`` mode the channel graph is the identity for a
        univariate dataset, so the tensors are returned unchanged.
        """
        A = self._get_adj(adj)
        if A is None or self.mode != 'sensor':
            return x_local, x_global

        A = A.to(dtype=x_local.dtype, device=x_local.device)
        C = x_local.shape[2]
        if A.shape[0] != C or A.shape[1] != C:
            # graph was built for a different number of channels -> skip
            return x_local, x_global

        x_local = torch.einsum('ij,bljn->blin', A, x_local)
        x_global = torch.einsum('ij,bljn->blin', A, x_global)
        return x_local, x_global

    def merge(self, index, orig_local, orig_global, x_local, x_global, adj, freq=False):
        """Gated residual between the graph/MLP output and the raw input.

        ``x_local`` is the "series" branch (``local_size -> global_size``), so
        it is blended with ``orig_global``; ``x_global`` is the "prior" branch
        (``global_size -> local_size``) and is blended with ``orig_local``.
        Both are shape-compatible in the time layout ``[B, L, C, N]`` and in
        the frequency layout ``[B, C, L, N]`` as long as the caller passes the
        matching reference tensors.
        """
        gate = torch.sigmoid(self.gate)
        return (gate * x_local + (1.0 - gate) * orig_global,
                gate * x_global + (1.0 - gate) * orig_local)
