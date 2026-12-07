#!/usr/bin/env python3
"""Write the grid files for the second round of experiments (final report).

The second round selects the learning rate separately for every task size (d, T) and then
reports results on new seeds. The steps, in the order they are run (scripts/run_v2.sh does
all of them):

  python scripts/make_grids_v2.py select --opt adamw
      -> grids/v2_select_adam.yaml    3 rates x 16 sizes x 3 selection seeds
  python analysis/select_lr.py out/v2_select_adam --opt adamw
      -> grids/v2_selected.json       best Adam rate per size
  python scripts/make_grids_v2.py select --opt adamw --extend
      -> grids/v2_select_adam_ext.yaml   one more rate for the sizes where the best rate was
                                         the lowest or highest tried; repeat until none is
  python scripts/make_grids_v2.py select --opt muon          (same three steps for Muon)
      -> grids/v2_select_muon.yaml    the parameters Muon does not update use Adam at the
                                      rate chosen above for that size
  python scripts/make_grids_v2.py final
      -> grids/v2_final.yaml          both optimizers at their selected rates, 5 new seeds
  python scripts/make_grids_v2.py controls
      -> grids/v2_controls.yaml       Muon on every subset of {qk, vo, mlp} at two sizes
  python scripts/make_grids_v2.py batch
      -> grids/v2_batch.yaml          batch size 32 / 128 / 512 at a short- and a long-plateau size
  python scripts/make_grids_v2.py highrate
      -> grids/v2_highrate.yaml       Muon at high rates, with and without a separate Adam rate

Third arm, added after the first selection results (scripts/run_v2.sh split). A Muon run has
two learning rates, one for the hidden matrices and one for the other parameters, while a
plain Adam run has a single rate for everything. "Adam with two rates" (training.opt =
adamw_split) removes that difference: Adam on the hidden matrices at its own rate, and the
other parameters at the same rate as in the Muon runs.

  python scripts/make_grids_v2.py select --opt adamw_split      (+ select_lr.py and --extend)
      -> grids/v2_select_split.yaml   rate of the hidden matrices: starts from Adam's selected
                                      rate, which is the plain Adam run, and the next rate up;
                                      rates are added until the best has a slower neighbour on
                                      both sides. Cap: SPLIT_CAP_FACTOR x Adam's plateau.
  python scripts/make_grids_v2.py final_split
      -> grids/v2_final_split.yaml    Adam with two rates at the selected rates, 5 new seeds

Which rates are tried. For every size the selection starts from the rate of the fastest
finished first-round setting of that optimizer (results/) and its two neighbours, a factor of
about 3 below and above. If the best of the three is the lowest or the highest, the next rate
on that side is added, until the best rate has a slower neighbour on both sides.

Step cap of the selection runs. A selection run only has to tell us whether its rate is the
best one, so it is stopped at CAP_FACTOR times the shortest first-round plateau of that
optimizer at that size, and never before MIN_CAP steps. A rate that has not left the plateau
by then is at least CAP_FACTOR times slower than a rate we already know, so it cannot be the
best. Sizes where no first-round setting finished get NO_REFERENCE_CAP. The final runs always
use the full cap of 200,000 steps.

Runs added after looking at the final runs (scripts/run_v2.sh extra). The selection rule only
asked when the validation loss first reached 0.1, not whether it stayed there:

  python scripts/make_grids_v2.py extra
      -> grids/v2_final_extra.yaml
           Muon at 1e-2 at the five smallest sizes. The rule had picked 3e-2 there; in most of
           those runs the loss reaches 0.1 and then rises again. With the added requirement
           that the loss stays below 0.1 for the rest of a selection run, four of the five
           sizes move to 1e-2; at (16, 32) 3e-2 passes on the selection seeds but rises again
           in three of the five report seeds, so the next lower rate is run there as well.
           Adam at 3e-4 at (64, 128) and (128, 64). Its selected rate 1e-3 diverged in one
           and two of the five report seeds, so the next lower rate is run as well.
      -> grids/v2_controls_extra.yaml
           The control (Muon on every subset of qk, vo, mlp) again, at rates at which every
           arm can finish: at (32, 64) with Muon 1e-2 instead of 3e-2, and at (64, 128) with
           Adam 3e-4 instead of 1e-3 on the parameters Muon does not update.

Every command prints the number of runs and an estimate of the compute.
"""
import argparse
import glob
import json
import math
import os

D_VALUES = [16, 32, 64, 128]
T_VALUES = [32, 64, 128, 256]
LADDER = [m * 10.0 ** e for e in range(-6, 1) for m in (1, 3)]  # 1e-6, 3e-6, 1e-5, ..., 1, 3
START_RATE = {"adamw": 1e-4, "muon": 1e-3}  # centre of the window where the first round has nothing
SELECT_SEEDS = [100, 101, 102]  # used only to choose learning rates
REPORT_SEEDS = [0, 1, 2, 3, 4]  # used for every reported number
FULL_CAP = 200000
CAP_FACTOR = 3
MIN_CAP = 3000
NO_REFERENCE_CAP = 100000
SPLIT_CAP_FACTOR = 2  # the reference here is Adam on the same seeds and code, so a tighter cap is safe
SELECT_NAMES = {"adamw": "v2_select_adam", "muon": "v2_select_muon", "adamw_split": "v2_select_split"}
CONTROL_SIZES = [(32, 64), (64, 128)]
MUON_SUBSETS = ["qk", "vo", "mlp", "qk+vo", "qk+mlp", "vo+mlp", "all"]
SELECTED_FILE = "grids/v2_selected.json"

# Settings shared by all runs. Identical to the first round except for model.pos_enc, which is
# only cosmetic: sl_lr_learning.py always builds sin/cos encodings, and passing it here makes
# the saved config.yaml say so.
FIXED = {
    "dataset": "single_location_linear_regression",
    "dataset.show_relevant_token": "true",
    "dataset.random_relevant_token_positions": "true",
    "dataset.burstiness": 1,
    "dataset.p_repeat": 0,
    "dataset.iters": 64,
    "dataset.train_data_size": 4096,
    "dataset.test_data_size": 2048,
    "model": "transformer",
    "model.n_layers": 2,
    "model.n_heads": 4,
    "model.embedding_dim": 256,
    "model.pos_enc": "sin_cos",
    "training.wd": 0.0,
    "training.scheduler": "none",
    "training.eval_interval": 50,
    "training.save_checkpoint": "false",
    "training.csv_log": "true",
    "training.stop_threshold": 0.1,
    "training.steps_after_emergence": 500,
    "run.det_run": "false",
    "run.wandb_writer": "false",
}

# Seconds per step measured in the first round with three runs per GPU on two RTX 3090 Ti
# (median of elapsed_sec / final_step by sequence length). Only used for the estimates.
SEC_PER_STEP = {"adamw": {32: 0.018, 64: 0.019, 128: 0.025, 256: 0.040},
                "muon": {32: 0.027, 64: 0.027, 128: 0.031, 256: 0.045}}


def fmt(x):
    return f"{x:g}"


def next_rate(lr, up):
    """Neighbour of lr on the 1-3-10 ladder, or None at the end of the ladder."""
    i = min(range(len(LADDER)), key=lambda k: abs(math.log(LADDER[k] / lr)))
    j = i + 1 if up else i - 1
    return LADDER[j] if 0 <= j < len(LADDER) else None


def first_round_best(results_root):
    """{(opt, d, T): (mean plateau, lr)} of the fastest first-round setting in which every seed emerged."""
    by_setting = {}
    for path in glob.glob(os.path.join(results_root, "*", "*", "summary.json")):
        grid = path.split(os.sep)[-3]
        if grid not in ("lr_sweep", "main_grid", "main_tuned"):
            continue
        with open(path) as f:
            s = json.load(f)
        key = (s["opt"], s["dimension"], s["sequence_length"], grid, s["lr"])
        by_setting.setdefault(key, []).append(float(s["plateau_steps@0.1"]))
    if not by_setting:
        raise SystemExit(f"no first-round runs under {results_root}/ (needed to place the rate windows)")
    best = {}
    for (opt, d, T, _, lr), values in by_setting.items():
        if all(math.isfinite(v) for v in values):
            mean = sum(values) / len(values)
            if mean < best.get((opt, d, T), (math.inf, None))[0]:
                best[(opt, d, T)] = (mean, lr)
    return best


def load_selected(path, need):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run analysis/select_lr.py first")
    with open(path) as f:
        selected = json.load(f)
    for opt in need:
        missing = [f"{d},{T}" for d in D_VALUES for T in T_VALUES if f"{d},{T}" not in selected.get(opt, {})]
        if missing:
            raise SystemExit(f"{path} has no {opt} rate for sizes {missing}: run analysis/select_lr.py --opt {opt}")
    return selected


def cell(d, T):
    return {"dataset.dimension": [d], "dataset.sequence_length": [T]}


def write_grid(path, name, header, fixed, subgrids):
    """Sub-grids are written longest first, so the long runs start first. Keys starting with
    '_' are notes for the estimate and are not written."""
    subgrids = sorted(subgrids, key=lambda sub: -max(sub["training.iters"]))
    lines = ["# " + line for line in header] + ["# Written by scripts/make_grids_v2.py; do not edit by hand."]
    lines += [f"name: {name}", "program: sl_lr_learning.py", "fixed:"]
    lines += [f"  {k}: {v}" for k, v in fixed.items()]
    lines.append("grids:")
    for sub in subgrids:
        first = True
        for k, values in sub.items():
            if k.startswith("_"):
                continue
            rendered = ", ".join(fmt(v) if isinstance(v, float) else str(v) for v in values)
            lines.append(f"  {'- ' if first else '  '}{k}: [{rendered}]")
            first = False
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    report(path, subgrids)


def report(path, subgrids):
    runs, cap_hours, expected_hours, have_expected = 0, 0.0, 0.0, True
    for sub in subgrids:
        n = 1
        for k, values in sub.items():
            if not k.startswith("_"):
                n *= len(values)
        cap = max(sub["training.iters"])
        opt, T = sub["training.opt"][0], sub["dataset.sequence_length"][0]
        batch = max(sub.get("training.batch_size", [32]))
        sec = SEC_PER_STEP.get(opt, SEC_PER_STEP["adamw"])[T] * max(1.0, batch / 64)  # rough for the large batches
        runs += n
        cap_hours += n * cap * sec / 3600
        if "_expected_steps" in sub:
            expected_hours += n * min(cap, sub["_expected_steps"]) * sec / 3600
        else:
            have_expected = False
    msg = f"{path}: {runs} runs, at most {cap_hours:.0f} run-hours if every run trained to its cap"
    if have_expected:
        msg += f", about {expected_hours:.0f} run-hours expected"
    print(msg + ". With six runs at a time on two RTX 3090 Ti, wall-clock time is about run-hours / 3.6.")


def selection_subgrid(opt, d, T, rates, cap, adam_rate, expected_steps=None):
    sub = {"training.opt": [opt], "training.lr": rates}
    if opt != "adamw":  # two-rate setups: the other parameters use Adam's selected rate
        sub["training.adamw_lr"] = [adam_rate]
    sub.update(cell(d, T))
    sub["training.iters"] = [cap]
    sub["run.random_seed"] = SELECT_SEEDS
    if expected_steps is not None:
        sub["_expected_steps"] = expected_steps
    return sub


def make_select(opt, results_root, selected_path):
    best = first_round_best(results_root)
    selected = load_selected(selected_path, ["adamw"]) if opt == "muon" else None
    subgrids = []
    for d in D_VALUES:
        for T in T_VALUES:
            if (opt, d, T) in best:
                plateau, centre = best[(opt, d, T)]
                cap = int(min(FULL_CAP, max(MIN_CAP, 100 * math.ceil(CAP_FACTOR * plateau / 100))))
                # centre rate about one plateau, slower neighbour about 2.5 plateaus, faster one unknown
                expected = min(cap, (1 + 2.5 + CAP_FACTOR) / 3 * plateau + 500)
            else:
                centre, cap, expected = START_RATE[opt], NO_REFERENCE_CAP, NO_REFERENCE_CAP
            rates = [r for r in (next_rate(centre, False), centre, next_rate(centre, True)) if r is not None]
            adam_rate = selected["adamw"][f"{d},{T}"]["lr"] if opt == "muon" else None
            subgrids.append(selection_subgrid(opt, d, T, rates, cap, adam_rate, expected))
    name = SELECT_NAMES[opt]
    header = [
        f"Second round, learning-rate selection for {'Adam' if opt == 'adamw' else 'Muon'}: at every task size the",
        f"fastest first-round rate and its two neighbours, {len(SELECT_SEEDS)} selection seeds.",
        f"training.iters is {CAP_FACTOR} x the shortest first-round plateau of this optimizer at that size",
        f"(at least {MIN_CAP}; {NO_REFERENCE_CAP} where no first-round setting finished).",
        "Runs stop 500 steps after the loss reaches 0.1. See the docstring of scripts/make_grids_v2.py.",
    ]
    if opt == "muon":
        header.append("training.adamw_lr is the rate selected for Adam at the same size (grids/v2_selected.json).")
    write_grid(f"grids/{name}.yaml", name, header, dict(FIXED, **{"training.batch_size": 32}), subgrids)


def make_select_extension(opt, selected_path):
    """For sizes whose selected rate is the lowest or highest tried: one more rate beyond it."""
    selected = load_selected(selected_path, ["adamw"] if opt == "adamw" else ["adamw", opt])
    name = SELECT_NAMES[opt]
    path = f"grids/{name}_ext.yaml"
    subgrids = []
    for d in D_VALUES:
        for T in T_VALUES:
            entry = selected[opt][f"{d},{T}"]
            if not entry["status"].startswith("edge"):
                continue
            new = next_rate(entry["lr"], up=entry["status"] == "edge-high")
            if new is None:
                continue
            adam_rate = selected["adamw"][f"{d},{T}"]["lr"] if opt != "adamw" else None
            subgrids.append(selection_subgrid(opt, d, T, [new], entry["cap"], adam_rate))
    if not subgrids:
        if os.path.exists(path):
            os.remove(path)
        print(f"{opt}: every selected rate has a slower neighbour on both sides, nothing to extend.")
        return
    header = [
        f"Second round, extension of the {opt} selection: one more rate beyond the edge of the range",
        "for the sizes where the selected rate was the lowest or highest rate tried.",
        "Same name as the base grid, so the runs land in the same output folder.",
    ]
    write_grid(path, name, header, dict(FIXED, **{"training.batch_size": 32}), subgrids)


def make_select_split(selected_path):
    """Adam with two rates: select the rate of the hidden matrices at every size."""
    selected = load_selected(selected_path, ["adamw"])
    subgrids = []
    for d in D_VALUES:
        for T in T_VALUES:
            adam = selected["adamw"][f"{d},{T}"]
            reference = adam["mean_plateau"]
            if math.isfinite(reference):
                cap = int(min(FULL_CAP, max(MIN_CAP, 100 * math.ceil(SPLIT_CAP_FACTOR * reference / 100))))
            else:
                cap = FULL_CAP
            rates = [r for r in (adam["lr"], next_rate(adam["lr"], True)) if r is not None]
            subgrids.append(selection_subgrid("adamw_split", d, T, rates, cap, adam["lr"]))
    header = [
        "Second round, third arm: Adam with two learning rates (training.opt = adamw_split).",
        "training.lr is the rate of the hidden matrices, training.adamw_lr the rate of all other",
        "parameters, fixed to the rate selected for plain Adam at that size, as in the Muon runs.",
        "Starts from Adam's selected rate (both rates equal: this is the plain Adam run) and the",
        f"next rate up, {len(SELECT_SEEDS)} selection seeds. training.iters is {SPLIT_CAP_FACTOR} x the plateau of plain Adam",
        "at that size in its selection runs.",
    ]
    name = SELECT_NAMES["adamw_split"]
    write_grid(f"grids/{name}.yaml", name, header, dict(FIXED, **{"training.batch_size": 32}), subgrids)


def make_final_split(selected_path):
    selected = load_selected(selected_path, ["adamw", "adamw_split"])
    fixed = dict(FIXED, **{"training.batch_size": 32, "training.stop_multiple": 2.0})
    subgrids = []
    for d in D_VALUES:
        for T in T_VALUES:
            adam, split = selected["adamw"][f"{d},{T}"], selected["adamw_split"][f"{d},{T}"]
            expected = 2 * split["mean_plateau"] + 500 if math.isfinite(split["mean_plateau"]) else FULL_CAP
            subgrids.append({"training.opt": ["adamw_split"], "training.lr": [split["lr"]],
                             "training.adamw_lr": [adam["lr"]], **cell(d, T),
                             "training.iters": [FULL_CAP], "run.random_seed": REPORT_SEEDS,
                             "_expected_steps": expected})
    header = [
        "Second round, third arm of the main comparison: Adam with two learning rates at the rates",
        f"selected for each task size (grids/v2_selected.json), the same {len(REPORT_SEEDS)} seeds and stopping rule as",
        "grids/v2_final.yaml. It differs from the Muon runs there only in the update rule (and the",
        "selected rate) of the 12 hidden matrices.",
    ]
    write_grid("grids/v2_final_split.yaml", "v2_final_split", header, fixed, subgrids)


def make_final(selected_path):
    selected = load_selected(selected_path, ["adamw", "muon"])
    fixed = dict(FIXED, **{"training.batch_size": 32, "training.stop_multiple": 2.0})
    subgrids = []
    for d in D_VALUES:
        for T in T_VALUES:
            adam, muon = selected["adamw"][f"{d},{T}"], selected["muon"][f"{d},{T}"]

            def expected(entry):  # runs train to twice the plateau
                return 2 * entry["mean_plateau"] + 500 if math.isfinite(entry["mean_plateau"]) else FULL_CAP

            subgrids.append({"training.opt": ["adamw"], "training.lr": [adam["lr"]], **cell(d, T),
                             "training.iters": [FULL_CAP], "run.random_seed": REPORT_SEEDS,
                             "_expected_steps": expected(adam)})
            subgrids.append({"training.opt": ["muon"], "training.lr": [muon["lr"]],
                             "training.adamw_lr": [adam["lr"]], **cell(d, T),
                             "training.iters": [FULL_CAP], "run.random_seed": REPORT_SEEDS,
                             "_expected_steps": expected(muon)})
    header = [
        "Second round, main comparison: each optimizer at the rate selected for that task size",
        f"(grids/v2_selected.json), {len(REPORT_SEEDS)} seeds that were not used for the selection, cap {FULL_CAP} steps.",
        "In the Muon runs the parameters that Muon does not update use Adam at Adam's selected rate, so",
        "an Adam run and a Muon run differ only in how the 12 hidden matrices are trained.",
        "Training stops at twice the emergence step (at least 500 steps after it).",
    ]
    write_grid("grids/v2_final.yaml", "v2_final", header, fixed, subgrids)


def make_controls(selected_path):
    selected = load_selected(selected_path, ["adamw", "muon"])
    fixed = dict(FIXED, **{"training.batch_size": 32, "training.stop_multiple": 2.0})
    subgrids = []
    for d, T in CONTROL_SIZES:
        adam, muon = selected["adamw"][f"{d},{T}"], selected["muon"][f"{d},{T}"]
        slower = max(adam["mean_plateau"], muon["mean_plateau"])  # a subset should lie between the two
        expected = 2 * slower + 500 if math.isfinite(slower) else 50000
        subgrids.append({"training.opt": ["adamw"], "training.lr": [adam["lr"]], **cell(d, T),
                         "training.iters": [50000], "run.random_seed": REPORT_SEEDS,
                         "_expected_steps": expected})
        subgrids.append({"training.opt": ["muon"], "training.lr": [muon["lr"]], "training.adamw_lr": [adam["lr"]],
                         "training.muon_groups": MUON_SUBSETS, **cell(d, T),
                         "training.iters": [50000], "run.random_seed": REPORT_SEEDS,
                         "_expected_steps": expected})
    header = [
        "Second round, control: which hidden matrices does Muon have to update?",
        "Muon on every subset of query/key (qk), value/output (vo) and MLP matrices, Adam on all",
        "other parameters at Adam's selected rate, at two task sizes where all runs finish, 5 seeds.",
        "The Adam-only run is the empty subset, so this is a full 2 x 2 x 2 design.",
    ]
    write_grid("grids/v2_controls.yaml", "v2_controls", header, fixed, subgrids)


def make_batch():
    # First-round rates, so the batch-size-32 runs repeat known cells: (64, 64) is on the power
    # law for both optimizers, (128, 128) has the long plateaus of Section 6.5 of the draft.
    fixed = dict(FIXED, **{"training.stop_multiple": 2.0, "training.grad_noise_every": 500})
    subgrids = []
    for d, T in [(64, 64), (128, 128)]:
        for batch, cap in [(32, 200000), (128, 100000), (512, 50000)]:
            subgrids.append({"training.opt": ["adamw"], "training.lr": [3e-4], "training.batch_size": [batch],
                             **cell(d, T), "training.iters": [cap], "run.random_seed": [0, 1, 2]})
            subgrids.append({"training.opt": ["muon"], "training.lr": [1e-3], "training.adamw_lr": [3e-4],
                             "training.batch_size": [batch], **cell(d, T), "training.iters": [cap],
                             "run.random_seed": [0, 1, 2]})
    header = [
        "Second round, long plateaus: does a larger batch remove them?",
        "Fixed first-round rates (Adam 3e-4; Muon 1e-3 with Adam 3e-4 on the other parameters),",
        "batch size 32 / 128 / 512, at (64, 64) where the first-round plateau follows the power law",
        "and at (128, 128) where it is several times longer. 3 seeds. Every 500 steps the gradient",
        "signal and noise are measured (training.grad_noise_every).",
    ]
    write_grid("grids/v2_batch.yaml", "v2_batch", header, fixed, subgrids)


def make_highrate():
    fixed = dict(FIXED, **{"training.batch_size": 32})
    subgrids = [{"training.opt": ["muon"], "training.lr": [1e-3, 3e-3, 1e-2, 3e-2],
                 "training.adamw_lr": ["null", 3e-4], **cell(64, 128),
                 "training.iters": [50000], "run.random_seed": REPORT_SEEDS}]
    header = [
        "Second round, check of a first-round sweep result: at (64, 128) Muon was slower at 3e-3",
        "than at 1e-2, with two seeds. Here: 5 seeds, and each rate once with the other parameters",
        "at the same rate as Muon (adamw_lr null, as in the first round) and once at Adam 3e-4.",
    ]
    write_grid("grids/v2_highrate.yaml", "v2_highrate", header, fixed, subgrids)


def make_extra():
    """Runs added after the final runs; the reasons are in the module docstring."""
    fixed = dict(FIXED, **{"training.batch_size": 32, "training.stop_multiple": 2.0})
    final = []
    for d, T in [(16, 32), (16, 64), (16, 128), (32, 32), (32, 64)]:
        final.append({"training.opt": ["muon"], "training.lr": [1e-2], "training.adamw_lr": [1e-3], **cell(d, T),
                      "training.iters": [FULL_CAP], "run.random_seed": REPORT_SEEDS, "_expected_steps": 1000})
    for (d, T), expected in [((64, 128), 9000), ((128, 64), 12000)]:
        final.append({"training.opt": ["adamw"], "training.lr": [3e-4], **cell(d, T),
                      "training.iters": [FULL_CAP], "run.random_seed": REPORT_SEEDS, "_expected_steps": expected})
    header = [
        "Second round, added to the main comparison after looking at the final runs. Same seeds,",
        "cap and stopping rule as grids/v2_final.yaml.",
        "Muon at 1e-2 at the five smallest sizes: at the first selected rate, 3e-2, the loss reaches",
        "0.1 and then rises again in most runs.",
        "Adam at 3e-4 at (64, 128) and (128, 64): at its selected rate, 1e-3, one and two of the five",
        "runs diverged.",
    ]
    write_grid("grids/v2_final_extra.yaml", "v2_final_extra", header, fixed, final)

    controls = []
    for (d, T), lr_muon, lr_adam in [((32, 64), 1e-2, 1e-3), ((64, 128), 3e-3, 3e-4)]:
        controls.append({"training.opt": ["adamw"], "training.lr": [lr_adam], **cell(d, T),
                         "training.iters": [50000], "run.random_seed": REPORT_SEEDS})
        controls.append({"training.opt": ["muon"], "training.lr": [lr_muon], "training.adamw_lr": [lr_adam],
                         "training.muon_groups": MUON_SUBSETS, **cell(d, T),
                         "training.iters": [50000], "run.random_seed": REPORT_SEEDS})
    header = [
        "Second round, the control (Muon on every subset of qk, vo and mlp) at rates at which every",
        "arm can finish. In grids/v2_controls.yaml the Muon rate at (32, 64) was 3e-2, where the loss",
        "rises again after reaching 0.1, and at (64, 128) the parameters outside the Muon subset used",
        "Adam at 1e-3, which diverged in some runs. Here: (32, 64) with Muon 1e-2 and Adam 1e-3,",
        "(64, 128) with Muon 3e-3 and Adam 3e-4. 5 seeds, cap 50,000 steps.",
    ]
    write_grid("grids/v2_controls_extra.yaml", "v2_controls_extra", header, fixed, controls)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["select", "final", "final_split", "controls", "batch", "highrate", "extra"])
    ap.add_argument("--opt", choices=["adamw", "muon", "adamw_split"], help="for 'select'")
    ap.add_argument("--results", default="results", help="first-round runs, used to place the rate windows and caps")
    ap.add_argument("--selected", default=SELECTED_FILE)
    ap.add_argument("--extend", action="store_true",
                    help="for 'select': write the extension grid for sizes whose selected rate is on the edge")
    args = ap.parse_args()
    if args.what == "select":
        if not args.opt:
            ap.error("select needs --opt adamw, muon or adamw_split")
        if args.extend:
            make_select_extension(args.opt, args.selected)
        elif args.opt == "adamw_split":
            make_select_split(args.selected)
        else:
            make_select(args.opt, args.results, args.selected)
    elif args.what == "final":
        make_final(args.selected)
    elif args.what == "final_split":
        make_final_split(args.selected)
    elif args.what == "controls":
        make_controls(args.selected)
    elif args.what == "batch":
        make_batch()
    elif args.what == "extra":
        make_extra()
    else:
        make_highrate()


if __name__ == "__main__":
    main()
