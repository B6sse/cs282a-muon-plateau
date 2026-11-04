# Does the optimizer change when in-context retrieval emerges?

CS 182/282A final project (UC Berkeley, fall 2026). We train small transformers on the
single-location retrieval task of Zucchet et al. (2025) with **AdamW** and **Muon**, measure
how long the loss plateau lasts before attention becomes sparse, and fit power laws in input
dimension `d` and context length `T`.

The training code is the authors' (see `NOTICE.md`); what we added is listed below.

## Setup

```bash
pip install -r requirements.txt           # PyTorch >= 2.9 is needed for torch.optim.Muon
python -m pytest tests/test_muon.py -q    # 2 tests pass now; the rest once optim/muon_ours.py is written
```

On a rented GPU machine: `bash scripts/setup_vast.sh` (installs a torch build matching the
driver, then runs the checks).

## Running experiments

All runs go through one launcher that spreads jobs over GPUs and skips finished jobs on restart:

```bash
python scripts/run_grid.py grids/smoke_cpu.yaml --gpus cpu --per-gpu 2   # 3 min on a laptop
python scripts/run_grid.py grids/timing.yaml    --gpus 0                 # sec/step at the hardest setting
bash   scripts/report_timing.sh 0.20                                     # projects GPU-hours and cost
python scripts/run_grid.py grids/lr_sweep.yaml  --gpus 0,1 --per-gpu 2   # experiment 1 (40 runs)
python analysis/plateau.py out/lr_sweep --best-lr                        # pick lr per optimizer
# -> write the chosen lrs into grids/main_grid.yaml and grids/controls.yaml
python scripts/run_grid.py grids/main_grid.yaml --gpus 0,1 --per-gpu 2   # experiment 2 (96 runs)
python scripts/run_grid.py grids/controls.yaml  --gpus 0,1 --per-gpu 2   # experiment 3 (12 runs)
```

A single run is plain Hydra:

```bash
python sl_lr_learning.py training.opt=muon training.lr=3e-3 training.muon_groups=attention \
    dataset.dimension=64 dataset.sequence_length=128 dataset.show_relevant_token=true \
    dataset.random_relevant_token_positions=true training.stop_threshold=0.1 training.stop_multiple=2
```

Every run writes `out/<grid>/<hash>/metrics.csv` (loss curves, cumulative update norm) and
`summary.json` (plateau length at thresholds 0.6/0.4/0.2/0.1, in steps and in update norm).

## Analysis

```bash
python analysis/plateau.py out/main_grid --table                  # mean +- s.e.m. per (opt, d, T)
python analysis/plateau.py out/main_grid --fit                    # a, b with 95% seed-bootstrap CIs
python analysis/plateau.py out/main_grid --fit --update-norm      # control (i): plateau in parameter movement
python analysis/plateau.py out/main_grid --curves figures/curves.png
```

Runs that never reached the threshold are listed, never silently dropped.

## Optimizer options (`conf/training/defaults.yaml`)

| option | values | meaning |
|---|---|---|
| `training.opt` | `adamw`, `adam`, `sgd`, `muon`, `muon_ours` | `muon` = `torch.optim.Muon` on hidden matrices + AdamW elsewhere; `muon_ours` = our implementation |
| `training.muon_groups` | `all`, `attention`, `mlp` | which hidden matrices Muon updates (control ii) |
| `training.adamw_lr` | float or null | lr for the non-Muon parameters (null = same as `training.lr`) |
| `training.stop_threshold` | float or null | early stop once ID eval loss <= threshold ... |
| `training.steps_after_emergence`, `training.stop_multiple` | int, float | ... after this many more steps / until this multiple of the emergence step |

## What we changed relative to Zucchet et al.

- `optim/factory.py`: optimizer factory with Muon + AdamW parameter groups and group-wise variants.
- `optim/muon_ours.py`: **our own Muon** (to be completed by us; `tests/test_muon.py` checks it against `torch.optim.Muon`).
- `experiments/single_location_linear_regression/train.py`: cumulative update norm, early stopping, CSV logging.
- `sl_lr_learning.py`: uses the factory; writes `summary.json` for every run (not only with W&B).
- `exp_utils/metrics_logger.py`, `scripts/run_grid.py`, `grids/*.yaml`, `analysis/plateau.py`, `scripts/setup_vast.sh`: new.
- Removed an unused `aim` import; fixed `.gitignore` so the `models/` code directory is tracked.

## Team

Johannes E. Bastiansen, Leo Lie McGrath, Paul H. Morud, Levon (fill in).
