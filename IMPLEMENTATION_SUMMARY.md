# Sparse Graph Correlation (Idea #1) - Implementation Summary

## Goal
Enhance the Sparse Graph Correlation mechanism to discover hidden relationships between sensors and improve F1-Score in the LTFAD model for IIoT time-series anomaly detection.

## Changes Made

### 1. `data_factory/graph_builder.py` - Top-k Sparsification

**Added**: `k` parameter to `build_graph()` function (default: `None`, i.e., use threshold).

**What changed**:
- Added top-k sparsification as an alternative to fixed-threshold sparsification
- When `k > 0`, keeps only the top-k strongest correlation edges per sensor (row-wise)
- Diagonal (self-loop) is always preserved
- More adaptive than fixed threshold: works well across datasets with different correlation distributions

**Key implementation** (lines 46-64):
```python
if k is not None and k > 0:
    for i in range(num_features):
        # Exclude diagonal from top-k consideration
        row = corr[i].copy()
        row[i] = -np.inf
        # Get top-k indices (sorted descending)
        sorted_idx = np.argsort(row)[::-1]
        topk_idx = sorted_idx[:k]
        # Create mask: keep top-k + diagonal
        mask = np.zeros(num_features, dtype=bool)
        mask[topk_idx] = True
        mask[i] = True  # always keep diagonal
        # Apply mask: zero out non-top-k entries
        corr[i, :] = corr[i, :] * mask
```

Then self-loops are added and normalization is applied as before.

### 2. `solver.py` - Graph_k Parameter Integration

**Added**: `self.graph_k` attribute (line 52):
- Read from command-line `graph_k` argument (default: 0)
- Passed to `build_graph()` as `k=self.graph_k`

**Backward compatibility**: When `graph_k=0` (default), the original threshold-based sparsification is used.

### 3. `main.py` - Command-Line Argument

**Added**: `--graph_k` argument (line 111-112):
```python
parser.add_argument('--graph_k', type=int, default=0,
                    help='Top-k sparsification: keep only top-k strongest edges per sensor (0 = use threshold)')
```

## Usage

### Default (backward compatible - threshold-based):
```bash
python main.py --dataset SKAB --data_path SKAB --graph_threshold 0.5
```

### New: Top-k sparsification:
```bash
# Keep top-3 strongest edges per sensor
python main.py --dataset SKAB --data_path SKAB --graph_k 3

# Example with SVDB (univariate - graph mode will be temporal anyway):
python main.py --dataset SVDB --data_path SVDB --graph_k 1
```

## Expected Impact

### For Multi-Sensor Datasets (e.g., SKAB with 8 channels):
- **Threshold approach**: Sparsity depends on data distribution; with threshold=0.5, some rows may have many edges, some few
- **Top-k approach**: Exactly k edges per sensor (plus diagonal), providing consistent sparsity

### For F1-Score Improvement:
- Top-k sparsification focuses the model on the most significant sensor relationships
- More consistent graph structure across epochs
- Particularly helpful when correlation distributions vary across datasets

### For Univariate Datasets (e.g., SVDB):
- Graph mode is `temporal` (identity matrix) since `num_features = 1`
- No change in behavior; the enhancement primarily affects multi-sensor datasets

## Results Comparison (from existing results)

| Dataset | Mode | F1-Score (baseline) |
|---------|------|---------------------|
| SVDB | Temporal (univariate) | 0.7069 |
| SKAB | Sensor (8 channels) | 0.8840 |

The top-k enhancement should help improve the SKAB F1-score by providing more robust sensor relationship discovery.

## Files Modified
1. `data_factory/graph_builder.py` - Added top-k sparsification
2. `solver.py` - Added `graph_k` parameter support
3. `main.py` - Added `--graph_k` command-line argument

## Backward Compatibility
- Default `graph_k=0` uses the original threshold-based sparsification
- Existing scripts and checkpoint files continue to work without modification
- All existing hyperparameters remain unchanged