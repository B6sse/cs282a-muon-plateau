#!/usr/bin/env python3
"""Collect summary.json files, pick learning rates, fit power laws, plot loss curves.

Usage:
    python analysis/plateau.py out/lr_sweep --best-lr             # best lr per (opt, d, T)
    python analysis/plateau.py out/main_grid --fit                 # power-law fit per optimizer
    python analysis/plateau.py out/main_grid --fit --threshold 0.4
    python analysis/plateau.py out/main_grid --curves figures/curves.png
    python analysis/plateau.py out/main_grid --table               # mean +- s.e.m. per cell

This is a quick-look tool for use while experiments run. The figures, tables and numbers in the
report come from analysis/make_report.py.

Every run directory produced by sl_lr_learning.py contains summary.json with
plateau_steps@<thr> (first step with ID eval loss <= thr, interpolated) and
plateau_update_norm@<thr> (cumulative ||delta theta||_F at that point). A run that never
reached the threshold has value inf and is reported separately, never silently dropped.

The power-law fit is the one used by Zucchet et al.: least squares on
    log T_plateau = log c + a log d + b log T
over per-cell means, using only cells in which every seed reached the threshold. Confidence intervals come from a seed bootstrap: resample the
seeds within every (d, T) cell with replacement, refit, repeat B times, report the
2.5 and 97.5 percentiles.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd


def load_runs(root):
    rows = []
    for path in glob.glob(os.path.join(root, "*", "summary.json")):
        with open(path) as f:
            s = json.load(f)
        s["run_dir"] = os.path.dirname(path)
        rows.append(s)
    if not rows:
        sys.exit(f"no summary.json under {root}")
    df = pd.DataFrame(rows)
    df["opt_label"] = df["opt"] + np.where(df["muon_groups"].astype(str) != "all", "/" + df["muon_groups"].astype(str), "")
    return df


def metric_col(args):
    base = "plateau_update_norm" if args.update_norm else "plateau_steps"
    return f"{base}@{args.threshold}"


def best_lr(df, col):
    g = df.groupby(["opt_label", "dimension", "sequence_length", "lr"])
    table = g[col].agg(["mean", "count"]).reset_index()
    n_inf = g[col].apply(lambda s: int(np.isinf(s).sum())).reset_index(name="never_emerged")
    table = table.merge(n_inf, on=["opt_label", "dimension", "sequence_length", "lr"])
    print("\nMean plateau per learning rate (inf = never reached the threshold):")
    print(table.to_string(index=False, float_format=lambda x: f"{x:g}"))
    best = table[np.isfinite(table["mean"])].sort_values("mean").groupby(["opt_label", "dimension", "sequence_length"]).head(1)
    print("\nBest learning rate per setting:")
    print(best[["opt_label", "dimension", "sequence_length", "lr", "mean"]].to_string(index=False, float_format=lambda x: f"{x:g}"))
    return best


def fit_power_law(cell_means):
    """cell_means: DataFrame with columns dimension, sequence_length, value (all finite)."""
    X = np.column_stack([np.ones(len(cell_means)), np.log(cell_means["dimension"]), np.log(cell_means["sequence_length"])])
    y = np.log(cell_means["value"].values)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return coef, r2  # coef = [log c, a, b]


def fit_with_bootstrap(sub, col, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    # Use only cells in which every seed reached the threshold; averaging the seeds that happened
    # to finish would bias the mean of an incomplete cell downwards.
    complete = sub.groupby(["dimension", "sequence_length"])[col].transform(lambda s: np.isfinite(s).all())
    sub = sub[complete]
    cells = sub.groupby(["dimension", "sequence_length"])[col]
    means = cells.mean().reset_index().rename(columns={col: "value"})
    coef, r2 = fit_power_law(means)
    groups = {k: v.values for k, v in cells}
    boots = []
    for _ in range(n_boot):
        rows = []
        for (d, t), vals in groups.items():
            rows.append((d, t, rng.choice(vals, size=len(vals), replace=True).mean()))
        bm = pd.DataFrame(rows, columns=["dimension", "sequence_length", "value"])
        boots.append(fit_power_law(bm)[0])
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return coef, r2, lo, hi, len(sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="e.g. out/main_grid")
    ap.add_argument("--threshold", default="0.1", help="0.6, 0.4, 0.2 or 0.1 (default 0.1)")
    ap.add_argument("--update-norm", action="store_true", help="measure plateau in cumulative update norm")
    ap.add_argument("--best-lr", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--curves", metavar="PNG", help="plot ID eval loss curves per optimizer")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    df = load_runs(args.root)
    col = metric_col(args)
    print(f"{len(df)} runs under {args.root}; metric: {col}")
    never = df[np.isinf(df[col])]
    if len(never):
        print(f"{len(never)} runs never reached the threshold (reported, not dropped):")
        print(never[["opt_label", "lr", "dimension", "sequence_length", "seed", "final_step"]].to_string(index=False))

    if args.best_lr:
        best_lr(df, col)

    if args.table:
        t = df.groupby(["opt_label", "dimension", "sequence_length"])[col].agg(
            mean="mean", sem=lambda s: s.std(ddof=1) / math.sqrt(len(s)) if len(s) > 1 else np.nan, n="count")
        print("\nPlateau per cell (mean, s.e.m. over seeds, n):")
        print(t.to_string(float_format=lambda x: f"{x:g}"))

    if args.fit:
        print("\nPower-law fit  T_plateau = c * d^a * T^b  (95% bootstrap CI over seeds)")
        for label, sub in df.groupby("opt_label"):
            coef, r2, lo, hi, n = fit_with_bootstrap(sub, col, args.n_boot)
            print(f"  {label:16s} n={n:3d}  c={math.exp(coef[0]):8.2f}  "
                  f"a={coef[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]  b={coef[2]:.2f} [{lo[2]:.2f}, {hi[2]:.2f}]  R^2={r2:.3f}")

    if args.curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cells = sorted(df.groupby(["dimension", "sequence_length"]).groups.keys())
        ncol = min(4, len(cells))
        nrow = math.ceil(len(cells) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.8 * nrow), squeeze=False)
        colors = {}
        for ax, (d, t) in zip(axes.flat, cells):
            sub = df[(df.dimension == d) & (df.sequence_length == t)]
            for _, run in sub.iterrows():
                m = pd.read_csv(os.path.join(run.run_dir, "metrics.csv"))
                c = colors.setdefault(run.opt_label, f"C{len(colors)}")
                ax.plot(m["step"], m["eval_loss_ID"], color=c, alpha=0.6, lw=1, label=run.opt_label)
            ax.axhline(float(args.threshold), ls="--", color="gray", lw=0.8)
            ax.set_title(f"d={d}, T={t}", fontsize=9)
            ax.set_yscale("log")
        handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
        fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles), fontsize=8)
        fig.supxlabel("training step")
        fig.supylabel("validation loss (ID)")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        os.makedirs(os.path.dirname(args.curves) or ".", exist_ok=True)
        fig.savefig(args.curves, dpi=150)
        print(f"saved {args.curves}")


if __name__ == "__main__":
    main()
