# Does Muon shorten the plateau before sparse attention emerges?

CS 182/282A final project (UC Berkeley, fall 2026), Topic (1) Optimizers.
Johannes E. Bastiansen, Leo Lie McGrath, Paul H. Morud, Levon Martirosian.

When a transformer has to find one relevant token among `T` inputs, the loss stays almost flat for
a long time and then drops sharply once attention becomes sparse. Zucchet et al. (NeurIPS 2025)
showed that the length of this plateau follows a power law in the input dimension `d` and the
sequence length `T`. We measure how the plateau changes when the hidden weight matrices are
trained with **Muon** instead of **Adam**.

This repository is a fork of the authors' code (see `NOTICE.md`). It contains what we added, the
saved output of all our runs, and one script that regenerates every figure and table in our report.

## Results in short (report draft 1)

- Adam at the learning rate of Zucchet et al. (1e-4) reproduces their power law: exponents 1.25 in
  `d` and 0.77 in `T`, against their 1.29 and 0.80.
- With one tuned learning rate per optimizer (Adam 3e-4, Muon 1e-3), neither is faster everywhere.
  Adam leaves the plateau up to 2.1x sooner on the smallest tasks, Muon up to 1.7x sooner on
  larger ones.
- Measured in distance moved in weight space instead of steps, the two are close on small tasks
  and Muon needs 1.1x to 1.6x less on larger ones.
- For both optimizers the plateau becomes several times longer than the power law predicts once
  the task is large for the chosen learning rate.

These numbers rest on three seeds per setting. The report lists the caveats.

## Reproduce every figure and table

No GPU is needed and it takes under a minute.

```bash
pip install -r requirements.txt
python analysis/make_report.py --results results --out report_assets
```

This writes `fig_*.pdf` (loss curves, scaling plot, Adam/Muon ratios, learning-rate sweep, training
against validation loss), `tab_*.tex` (the tables the report includes) and `numbers.txt` (every
number quoted in the text).

## Saved runs (`results/`)

One sub-folder per run with `summary.json` (plateau length and final losses), `metrics.csv`
(losses and cumulative update norm every 50 steps) and `config.yaml`.

| Folder | Runs | What |
|---|---|---|
| `lr_sweep` | 40 | 5 learning rates per optimizer at (d, T) = (32, 64) and (64, 128), 2 seeds |
| `main_grid` | 96 | 16 task sizes, 3 seeds: Adam 1e-4 (setting of Zucchet et al.) and Muon 3e-3 (untuned) |
| `main_tuned` | 96 | 16 task sizes, 3 seeds: Adam 3e-4 and Muon 1e-3 (tuned in the sweep) |
| `controls_tuned` | 18 | Muon 1e-3 on attention matrices only, MLP matrices only, or both; Adam 3e-4 on the rest |
| `controls` | 12 | first run of the control above at 3e-3; discarded, see the report's appendix |
| `timing` | 2 | 1000-step timing runs |

The 16 task sizes are `d` in {16, 32, 64, 128} times `T` in {32, 64, 128, 256}.

## Second round (final report)

The first round used one learning rate per optimizer for all task sizes. The second round
chooses the rate separately for every `(d, T)` and reports on seeds that were not used for the
choice. One script runs everything, most important first:

```bash
bash scripts/run_v2.sh                      # inside tmux on the GPU machine
bash scripts/run_v2.sh select final         # or only some stages
GPUS=0,1,2,3 PER_GPU=3 bash scripts/run_v2.sh
```

| Stage | Grid | What |
|---|---|---|
| `select` | `v2_select_adam`, `v2_select_muon` | at every size the fastest first-round rate and its two neighbours, 3 selection seeds; one more rate is added while the best one is the lowest or highest tried |
| `final` | `v2_final` | both optimizers at their selected rates, 5 new seeds, cap 200,000 steps |
| `controls` | `v2_controls` | Muon on every subset of query/key, value/output and MLP matrices, at (32, 64) and (64, 128) |
| `batch` | `v2_batch` | batch size 32 / 128 / 512 at (64, 64) and (128, 128), with gradient signal and noise measured |
| `highrate` | `v2_highrate` | Muon at 1e-3 to 3e-2 at (64, 128), 5 seeds |
| `split` | `v2_select_split`, `v2_final_split` | third arm, run separately with `bash scripts/run_v2.sh split`: Adam with two learning rates, selected and reported like the other two |
| `extra` | `v2_final_extra`, `v2_controls_extra` | added after looking at the final runs, run with `bash scripts/run_v2.sh extra`: Muon at 1e-2 at the five smallest sizes and Adam at 3e-4 at (64, 128) and (128, 64), because at the first selected rates the loss rose again or diverged in some runs; and the control repeated at rates at which every arm can finish |

`scripts/make_grids_v2.py` writes the grid files (its docstring explains the rate windows and
the step caps), `analysis/select_lr.py` applies the selection rule and stores the choice in
`grids/v2_selected.json`. In all second-round Muon runs the parameters that Muon does not
update use Adam at the rate selected for Adam at that size, so an Adam run and a Muon run
differ only in how the 12 hidden matrices are trained.

That still leaves Muon with two learning rates (hidden matrices, everything else) against one
for Adam. The third arm, "Adam with two rates" (`training.opt=adamw_split`), closes this gap:
Adam on the hidden matrices at its own selected rate, and the other parameters at the same rate
as in the Muon runs. It differs from a Muon run only in the update rule of the hidden matrices.
With both rates equal it is exactly plain Adam (checked in `tests/test_muon.py`).

Every run now also logs, at each evaluation:

- the attention that the last position puts on the relevant token (`attn_rel_*`, per layer,
  mean and most focused head), next to uniform attention `1/T`;
- the cumulative update norm per parameter group (`update_norm_qk`, `_vo`, `_mlp`, `_other`);
- the distance from the initial weights (`displacement_*`), in total and per group.

`python analysis/plot_run.py out/v2_final/<run folder>` plots these against the loss for one run.

## Rerun the first-round experiments

```bash
pip install -r requirements.txt
python -m pytest tests -q                       # parameter groups, optimizer factory, rate-selection rule
```

`torch.optim.Muon` needs PyTorch 2.9 or newer. On a rented GPU machine, `bash scripts/setup_vast.sh`
installs a matching PyTorch build and runs the checks.

All runs go through one launcher. It spreads jobs over the GPUs, and on restart it skips jobs that
already finished.

```bash
python scripts/run_grid.py grids/smoke_cpu.yaml      --gpus cpu --per-gpu 2    # small end-to-end check, a few minutes
python scripts/run_grid.py grids/smoke_v2_cpu.yaml   --gpus cpu --per-gpu 2    # the same for the second-round options
python scripts/run_grid.py grids/lr_sweep.yaml       --gpus 0,1 --per-gpu 3
python scripts/run_grid.py grids/main_grid.yaml      --gpus 0,1 --per-gpu 3
python scripts/run_grid.py grids/main_tuned.yaml     --gpus 0,1 --per-gpu 3
python scripts/run_grid.py grids/controls_tuned.yaml --gpus 0,1 --per-gpu 3
python analysis/make_report.py --results out --out report_assets
```

Output goes to `out/<grid name>/`. Everything together took about ten hours on two RTX 3090 Ti.
The data are generated by the code, so there is no dataset to download.

A single run is plain Hydra. The defaults in `conf/` are those of the original code (batch size
128, evaluation every 10,000 steps), so the settings of the report have to be passed:

```bash
python sl_lr_learning.py training.opt=muon training.lr=1e-3 \
    dataset.dimension=64 dataset.sequence_length=128 dataset.show_relevant_token=true \
    dataset.random_relevant_token_positions=true dataset.train_data_size=4096 dataset.test_data_size=2048 \
    model.pos_enc=sin_cos training.batch_size=32 training.eval_interval=50 training.iters=50000 \
    training.save_checkpoint=false training.stop_threshold=0.1 training.stop_multiple=2 \
    training.steps_after_emergence=500
```

`python scripts/run_grid.py <grid file> --dry-run` prints the exact command of every run in a grid.

Positional encodings: `sl_lr_learning.py` always builds fixed sin/cos encodings, whatever
`model.pos_enc` says. The `config.yaml` files saved in the first round therefore show the
unused default `pos_enc: learned`. The second-round grids pass `model.pos_enc=sin_cos`, and
`summary.json` records the encoding that was used.

`analysis/plateau.py` prints quick tables and fits for one output folder while experiments are
running, for example `python analysis/plateau.py out/lr_sweep --best-lr`.

## Options we added (`conf/training/defaults.yaml`)

| Option | Values | Meaning |
|---|---|---|
| `training.opt` | `adamw`, `adam`, `sgd`, `muon`, `adamw_split` | `muon` = `torch.optim.Muon` on the hidden weight matrices and AdamW on all other parameters; `adamw_split` = AdamW on both, with `training.lr` for the hidden matrices and `training.adamw_lr` for the rest |
| `training.muon_groups` | `all`, `attention`, `qk`, `vo`, `mlp`, or several joined by `+` (`qk+mlp`) | which hidden matrices Muon updates (query/key, value/output, MLP); the others go to AdamW |
| `training.adamw_lr` | number or null | learning rate of the parameters outside the hidden matrices, for `muon` and `adamw_split` (null = same as `training.lr`) |
| `training.stop_threshold` | number or null | stop early once the validation loss is at or below this value ... |
| `training.steps_after_emergence`, `training.stop_multiple` | int, float | ... after this many more steps, or at this multiple of the step where it happened, whichever is later |
| `training.grad_noise_every` | int or null | every this many steps, measure signal and noise of the mini-batch gradient on the test set (off by default) |

"Adam" in the report is `adamw` with weight decay 0, which is the same update.

## What we changed relative to Zucchet et al.

- `optim/factory.py`: builds the optimizer; Muon on the hidden matrices plus AdamW on the rest, and
  the attention-only and MLP-only variants.
- `experiments/single_location_linear_regression/train.py`: cumulative update norm (total and per
  parameter group), distance from the initial weights, early stopping, logging to CSV, optional
  gradient-noise measurement.
- `experiments/single_location_linear_regression/evaluate.py`: returns the attention on the
  relevant token (the original code computed it only for Weights & Biases).
- `sl_lr_learning.py`: uses the factory and writes `summary.json` for every run.
- New: `exp_utils/metrics_logger.py`, `scripts/`, `grids/`, `analysis/`, `tests/`, `results/`.
- Removed an unused `aim` import and fixed `.gitignore` so that the `models/` code folder is tracked.

The model, the data generation and the training loop are otherwise the authors'.
