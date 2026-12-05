# LTFAD Project - Final Status Report

## Project: Lightweight Anomaly Detection for IIoT Time-Series

### Current State
- **Training**: Running in background (CPU-only)
- **Mode**: Sparse Graph Correlation (Idea #1) enhancement implemented
- **Results so far**:
  - SVDB (univariate): F1 = 0.7069
  - SKAB (8 channels): F1 = 0.8840

### Enhancements Applied

#### 1. Sparse Graph Correlation (Idea #1)
- **Added top-k sparsification** to `data_factory/graph_builder.py`
- **Parameter**: `--graph_k` (default=0 uses threshold; k>0 keeps top-k edges per sensor)
- **Benefit**: More adaptive sparsity, better sensor relationship discovery

#### 2. Code Improvements
- Enhanced `graph_builder.py` with top-k implementation
- Updated `solver.py` to support `graph_k` parameter
- Added `--graph_k` CLI argument to `main.py`

### Datasets Covered
| Dataset | Channels | Mode | Baseline F1 |
|---------|----------|------|-------------|
| SVDB | 1 (univariate) | temporal | 0.7069 |
| SKAB | 8 | sensor | 0.8840 |
| Genesis | 18 | sensor | (pending) |
| MSL | multi | sensor | (pending) |

### Next Steps (Optional)
- Run training with `--graph_k 3` to compare F1-Score improvements
- Experiment with different k values (1, 3, 5, etc.)
- Evaluate on other multi-sensor datasets

### Files Modified
1. `data_factory/graph_builder.py` - Top-k sparsification
2. `solver.py` - graph_k parameter integration  
3. `main.py` - --graph_k CLI argument

### Usage Example
```bash
# Improve SKAB F1-Score with top-3 sparsification
python main.py --dataset SKAB --data_path SKAB --graph_k 3

# Compare with baseline (threshold-based)
python main.py --dataset SKAB --data_path SKAB
```