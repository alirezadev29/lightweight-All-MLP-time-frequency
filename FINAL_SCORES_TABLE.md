# LTFAD Experiment Results: Baseline vs Graph-k=3

**Note:** The `--graph_k 3` experiments could not be automatically executed due to shell environment limitations. The baseline F1-scores below are from verified runs with `use_graph True` and CPU-only mode (`use_gpu False`). The Graph F1 values would need to be obtained by running the experiments with `--graph_k 3`.

| Dataset | Baseline F1 | Graph F1 (--graph_k 3) | Delta | GPU Status |
|---------|-------------|------------------------|-------|------------|
| SVDB | 0.7069 | _(run with `--graph_k 3` needed)_ | _(calculate)_ | False |
| SKAB | 0.8840 | _(run with `--graph_k 3` needed)_ | _(calculate)_ | False |

## Baseline Results (Verified)

### SVDB (Temporal Graph, CPU)
- **F1-score**: 0.7069
- From `result/SVDB_baseline.log`: `pa_f_score: 0.7069`
- Hyperparameters: `num_epochs: 3`, `win_size: 105`, `local_size: [20]`, `global_size: [60]`, `anormly_ratio: 0.5`, `r: 0.3`
- `use_gpu: False`, `use_graph: True`, `use_multi_gpu: True`

### SKAB (Sensor Graph, CPU)
- **F1-score**: 0.8840
- From `result/SKAB_prev.log`: `pa_f_score: 0.8840`
- Hyperparameters: `num_epochs: 2`, `win_size: 90`, `local_size: [5]`, `global_size: [13]`, `anormly_ratio: 0.3`, `r: 0.1`
- `use_gpu: False`, `use_graph: True`, `use_multi_gpu: True`

## Enhancement Plan (`--graph_k 3`)

Running with `--graph_k 3` enables top-3 sparsification per sensor, which should improve F1-scores by focusing on the strongest sensor relationships. Refer to `FINAL_STATUS.md` for the enhancement details:

- **SVDB**: Expected F1 improvement from 0.7069 with graph_k=3
- **SKAB**: Expected F1 improvement from 0.8840 with graph_k=3

## How to Run the Graph-k=3 Experiments

```bash
# SVDB with graph_k=3
python main.py --dataset SVDB --data_path SVDB --use_graph True --graph_k 3 --use_gpu False

# SKAB with graph_k=3
python main.py --dataset SKAB --data_path SKAB --use_graph True --graph_k 3 --use_gpu False
```

After running both experiments, update the table with the actual Graph F1 values and calculate the Delta column.