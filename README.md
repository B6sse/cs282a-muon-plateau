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

## Results in short

The learning rate is chosen separately for each optimizer and each task size on three seeds. The
numbers below come from five other seeds (second round of experiments).

- Muon leaves the plateau sooner than Adam at all 16 task sizes: 1.2x sooner at
  `(d, T) = (16, 32)`, 10.2x at `(128, 256)`, 2.2x at the median.
- The difference grows with the task. A power law `c * d^a * T^b` fitted to the plateau length
  has exponents `a = 1.70`, `b = 1.26` for Adam and `a = 1.20`, `b = 0.89` for Muon.
- At the two sizes where we tested it, the gain comes from the value and output matrices of the
  attention layers: with Muon on these alone the plateau is 3x to 5x shorter than with Adam.
  Adding Muon on the query and key matrices made every combination slower.
- Giving Adam a separate learning rate for the hidden matrices, as Muon has, does not help it.
  The selected rate is the same as for plain Adam at 13 of the 16 sizes, and at the other three
  the plateau is not clearly shorter.
- The first round had very long plateaus at large sizes. At `(64, 128)` with Muon at 3e-3 the
  plateau is 15,856 steps when the parameters that Muon does not update train at the same rate
  (as in the first round) and 1,436 steps when they train at 3e-4. At `(128, 128)` with Adam at
  3e-4 it is 72,936 steps at batch size 32 and 6,262 at batch size 128.

Five seeds per setting, three for the batch sizes. The rule for choosing the learning rate was
tightened after the final runs, see "Rerun the second-round experiments" below. The report
lists the other caveats.

### First round (report draft 1)

One learning rate per optimizer for all task sizes, three seeds.

- Adam at the learning rate of Zucchet et al. (1e-4) reproduces their power law: exponents 1.25 in
  `d` and 0.77 in `T`, against their 1.29 and 0.80.
- With one tuned learning rate per optimizer (Adam 3e-4, Muon 1e-3), neither is faster everywhere.
  Adam leaves the plateau up to 2.1x sooner on the smallest tasks, Muon up to 1.7x sooner on
  larger ones.
- Measured in distance moved in weight space instead of steps, the two are close on small tasks
  and Muon needs 1.1x to 1.6x less on larger ones.
- For both optimizers the plateau becomes several times longer than the power law predicts once
  the task is large for the chosen learning rate.

The second round replaces these conclusions: with the rate chosen per size, Muon is faster at
every size, and its path through weight space is longer than Adam's at 13 of the 16 sizes.

## Reproduce every figure and table

No GPU is needed and it takes under a minute.

```bash
pip install -r requirements.txt
python analysis/make_report.py --results results --out report_assets
```

Second round (`analysis/report_v2.py`, called by the command above):

| File | What |
|---|---|
| `v2_fig_scaling.pdf` | plateau length against `T` for every `d`, Adam and Muon, with the fitted power laws |
| `v2_fig_ratio.pdf` | plateau of Adam divided by plateau of Muon at the 16 sizes |
| `v2_fig_curves.pdf` | validation loss and attention on the relevant token against training step |
| `v2_fig_controls.pdf` | Muon on every subset of the hidden matrices |
| `v2_fig_highrate.pdf` | Muon at `(64, 128)`: effect of the learning rate of the other parameters |
| `v2_fig_batch.pdf` | plateau length against batch size |
| `v2_tab_main.tex`, `v2_tab_fits.tex` | plateau lengths and rates at the 16 sizes; fitted exponents |
| `v2_tab_select_*.tex` | the learning-rate selection runs of the three arms |
| `v2_tab_also_run.tex` | runs on the report seeds at rates that are not the reported ones |
| `v2_tab_two_rate.tex` | Adam with two learning rates against plain Adam |
| `v2_tab_controls.tex`, `v2_tab_controls_first.tex` | the control and its first run |
| `v2_tab_batch.tex`, `v2_tab_movement.tex` | batch sizes with gradient signal/noise; update norm and distance moved |
| `v2_numbers.txt` | every number quoted in the text |

First round: `fig_*.pdf` (loss curves, scaling plot, Adam/Muon ratios, learning-rate sweep,
training against validation loss), `tab_*.tex` and `numbers.txt`.

## Saved runs (`results/`)

One sub-folder per run with `summary.json` (plateau length, final losses and the settings),
`metrics.csv` (one row per evaluation, every 50 steps) and `config.yaml`. In the second round
`metrics.csv` also has the attention on the relevant token, the update norm per parameter group
and the distance from the initial weights. `results/run_logs/` has the console output of the
three second-round launches, with the selection tables as they were printed at the time.

Second round, 1,039 runs:

| Folder | Runs | What |
|---|---|---|
| `v2_select_adam` | 183 | learning-rate selection for Adam, 3 selection seeds (100-102) |
| `v2_select_muon` | 201 | the same for Muon |
| `v2_select_split` | 144 | the same for Adam with two learning rates |
| `v2_final` | 160 | Adam and Muon at the rates first selected, 16 sizes, 5 report seeds (0-4) |
| `v2_final_extra` | 35 | the next lower rate where a rate in `v2_final` did not hold: Muon 1e-2 at five small sizes, Adam 3e-4 at (64, 128) and (128, 64) |
| `v2_final_split` | 80 | Adam with two learning rates at its selected rates, 16 sizes, 5 seeds |
| `v2_controls_extra` | 80 | Muon on every subset of query/key, value/output and MLP matrices at (32, 64) and (64, 128), 5 seeds |
| `v2_controls` | 80 | first run of that control, at rates at which not every arm finishes; shown in the appendix only |
| `v2_batch` | 36 | batch size 32 / 128 / 512 at (64, 64) and (128, 128), 3 seeds, gradient signal and noise measured |
| `v2_highrate` | 40 | Muon at 1e-3 to 3e-2 at (64, 128), other parameters at Muon's rate or at 3e-4, 5 seeds |

First round, 264 runs:

| Folder | Runs | What |
|---|---|---|
| `lr_sweep` | 40 | 5 learning rates per optimizer at (d, T) = (32, 64) and (64, 128), 2 seeds |
| `main_grid` | 96 | 16 task sizes, 3 seeds: Adam 1e-4 (setting of Zucchet et al.) and Muon 3e-3 (untuned) |
| `main_tuned` | 96 | 16 task sizes, 3 seeds: Adam 3e-4 and Muon 1e-3 (tuned in the sweep) |
| `controls_tuned` | 18 | Muon 1e-3 on attention matrices only, MLP matrices only, or both; Adam 3e-4 on the rest |
| `controls` | 12 | first run of the control above at 3e-3; discarded, see the report's appendix |
| `timing` | 2 | 1000-step timing runs |

The 16 task sizes are `d` in {16, 32, 64, 128} times `T` in {32, 64, 128, 256}.

## Rerun the second-round experiments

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
| `extra` | `v2_final_extra`, `v2_controls_extra` | added after looking at the final runs, run with `bash scripts/run_v2.sh extra`: Muon at 1e-2 at five small sizes and Adam at 3e-4 at (64, 128) and (128, 64), because at the first selected rates the loss rose again or diverged in some runs; and the control repeated at rates at which every arm can finish |

`scripts/make_grids_v2.py` writes the grid files (its docstring explains the rate windows and
the step caps), `analysis/select_lr.py` applies the selection rule and stores the choice in
`grids/v2_selected.json`. In all second-round Muon runs the parameters that Muon does not
update use Adam at the rate selected for Adam at that size, so an Adam run and a Muon run
differ only in how the 12 hidden matrices are trained.

The rule we fixed before the runs was: among the rates at which all three selection seeds leave
the plateau, take the one with the shortest mean plateau. The final runs showed that this is
not enough. With Muon at 3e-2 on small tasks the loss reaches 0.1 and then rises again, and with
Adam at 1e-3 the loss diverged in one of five runs at (64, 128) and in two of five at (128, 64).
The reported numbers therefore also require that the loss stays below 0.1 until the run ends,
and the `extra` stage ran the next lower rate at the seven sizes where that was needed.
`analysis/report_v2.py` applies this rule and states it in its docstring. `v2_tab_main.tex`
marks the sizes where the rate changed, and `v2_tab_also_run.tex` lists the runs at the rates
that were dropped. At (64, 128) and (128, 64) the Muon runs keep Adam at 1e-3 on the other
parameters, the rate first selected for Adam there, while the reported Adam runs use 3e-4.

The default stages took about 8 hours and `split` about 4 hours on two RTX 5080 with two runs
per GPU (`PER_GPU=2`; a run at `T = 256` needs about 6 GB of GPU memory). `extra` took 43 minutes
on a second rented machine. The grids of the rate extensions were temporary files; the settings
of every run are in its `config.yaml`.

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
