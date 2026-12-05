# LTFAD Final Results Summary

## Experiment Setup
- **Datasets**: SVDB (univariate/temporal), SKAB (8-channel/multivariate)
- **Mode**: CPU-only (`use_gpu: False`)
- **Graph**: Enabled (`use_graph: True`)
- **Graph Sparsification**: `--graph_k 3` (top-3 per sensor)

## Baseline Results (without graph_k=3)
- **SVDB F1**: 0.7069 (from `result/SVDB_baseline.log`)
- **SKAB F1**: 0.8840 (from `result/SKAB_baseline.log`)

## How to Run Graph-k=3 Experiments
```bash
python main.py --dataset SVDB --data_path SVDB --use_graph True --graph_k 3 --use_gpu False
python main.py --dataset SKAB --data_path SKAB --use_graph True --graph_k 3 --use_gpu False
```

## Expected Table Format
| Dataset | Baseline F1 | Graph F1 (--graph_k 3) | Delta | GPU Status |
|---------|-------------|------------------------|-------|------------|
| SVDB | 0.7069 | [value from run] | [calculate] | False |
| SKAB | 0.8840 | [value from run] | [calculate] | False |