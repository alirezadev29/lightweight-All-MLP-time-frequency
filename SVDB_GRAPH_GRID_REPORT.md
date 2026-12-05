# LTFAD — Sparse Graph Correlation on SVDB

## Experiment summary

This report consolidates the SVDB hyperparameter search for the Sparse Graph
Correlation branch of LTFAD. All runs were CPU-only (`use_gpu=False`,
`torch 2.4.1+cpu`, `torch.cuda.is_available() == False`).

Fixed configuration for the grid:

| Parameter | Value |
|---|---|
| dataset / data_path | SVDB |
| win_size | 105 |
| local_size | [20] |
| global_size | [60] |
| r | 0.3 |
| batch_size | 128 |
| d_model | 128 |
| num_epochs | 3 |
| lr | 1e-4 |
| use_graph | True |
| use_gpu | False |
| seed | 42 |

## Code change: command-line seed

`main.py` now exposes `--seed` (int, default 42). The hard-coded
`set_seed(42)` was removed and the seed is applied after argument parsing:

```python
parser.add_argument('--seed', type=int, default=42, help='random seed')
...
config = parser.parse_args()
set_seed(config.seed)
```

No changes were made to `model/graph_conv.py` or
`data_factory/graph_builder.py`.

## Part A — 12-row grid search

For each gate value the model was trained once and the three
`anormly_ratio` values were evaluated on the same trained model. This is
scientifically equivalent to 12 independent runs because `anormly_ratio`
only changes the percentile threshold at test time; it has no effect on
training. The equivalence was validated by reproducing the previous
`graph_gate=1.0`, `anormly_ratio=0.50` result exactly (F1 = 71.33%).

| Gate | Ratio | Accuracy | Precision | Recall | F-Score | Delta vs baseline |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.45 | 98.77% | 69.62% | 56.73% | 62.52% | -8.17 pp |
| 0.5 | 0.50 | 98.98% | 72.07% | 71.03% | 71.55% | +0.86 pp |
| **0.5** | **0.55** | **99.19%** | **74.04%** | **85.34%** | **79.29%** | **+8.60 pp** |
| 1.0 | 0.45 | 98.75% | 68.70% | 56.73% | 62.15% | -8.54 pp |
| 1.0 | 0.50 | 98.97% | 71.64% | 71.03% | 71.33% | +0.64 pp |
| 1.0 | 0.55 | 98.90% | 69.20% | 71.03% | 70.11% | -0.58 pp |
| 1.5 | 0.45 | 98.74% | 68.41% | 56.73% | 62.02% | -8.67 pp |
| 1.5 | 0.50 | 98.94% | 70.61% | 71.03% | 70.82% | +0.13 pp |
| 1.5 | 0.55 | 98.91% | 69.45% | 71.03% | 70.23% | -0.46 pp |
| 2.0 | 0.45 | 98.74% | 68.11% | 56.73% | 61.90% | -8.79 pp |
| 2.0 | 0.50 | 98.94% | 70.44% | 71.03% | 70.74% | +0.05 pp |
| 2.0 | 0.55 | 98.90% | 69.12% | 71.03% | 70.07% | -0.62 pp |

**Baseline: 70.69%**

**Best grid combination: `graph_gate=0.5`, `anormly_ratio=0.55`, F1 = 79.29%.**

## Part B — seed stability (3 seeds)

Best combination from Part A: `graph_gate=0.5`, `anormly_ratio=0.55`.

| Seed | Accuracy | Precision | Recall | F-Score |
|---:|---:|---:|---:|---:|
| 42 | 99.19% | 74.04% | 85.34% | 79.29% |
| 123 | 98.91% | 69.45% | 71.03% | 70.23% |
| 2024 | 99.20% | 74.11% | 85.34% | 79.33% |
| **Mean ± Std** | **99.10% ± 0.16 pp** | **72.53% ± 2.67 pp** | **80.57% ± 8.26 pp** | **76.28% ± 5.24 pp** |

Standard deviations are sample standard deviations (`ddof=1`).

## Interpretation and caveats

- The best single-seed result is **79.29%** (+8.60 pp over the 70.69%
  baseline), and the three-seed mean is **76.28% ± 5.24 pp** (+5.59 pp
  over baseline).
- The result is **not fully stable**: seed 123 drops to 70.23%, slightly
  below the baseline. The threshold is similar across seeds (about 0.45),
  but the learned energy separation varies, so the fixed percentile
  threshold can land in different recall regimes.
- On the univariate SVDB dataset the graph branch reduces to a **gated
  residual** (identity adjacency; `graph_gate=0.5` gives
  `sigmoid(0.5) ≈ 0.622`). The gain should therefore be attributed to the
  gated residual, not to cross-sensor graph discovery. The Sparse Graph
  Correlation claim remains most meaningful on multivariate datasets such
  as SKAB.
- For the paper, report the mean over several seeds rather than the best
  seed, and consider a more robust threshold rule (for example
  `mean + k*std` on training energy, POT/EVT, or a validation-split
  threshold) to reduce seed sensitivity.

## Reproduction command

```powershell
.\venv\Scripts\python.exe main.py --dataset SVDB --data_path SVDB `
  --use_graph True --graph_gate 0.5 --anormly_ratio 0.55 `
  --win_size 105 --local_size 20 --global_size 60 --r 0.3 `
  --num_epochs 3 --seed 42 --use_gpu False
```

Raw result files are in `result/grid_gate_*.json` and
`result/seed_*.json`.
