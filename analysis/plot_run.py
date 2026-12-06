#!/usr/bin/env python3
"""Quick look at single runs of the second round: loss, attention and update norm against steps.

Usage:
    python analysis/plot_run.py out/v2_final/<run folder> [more run folders] --out figures/run.png

One row per run, three panels:
  loss       training and validation loss (log scale, because the loss falls by orders of
             magnitude after the plateau); the dotted line is the threshold 0.1
  attention  attention that the last position puts on the relevant token, for the most
             focused head of each layer; the dashed line is uniform attention, 1/T
  movement   cumulative update norm of each parameter group (qk = query/key, vo = value/output,
             mlp, other = embedding, biases and output layer)

The panels share the step axis, so one can read off whether attention sharpens when the loss
drops. Needs runs made with the second-round code (first-round runs have no attention columns).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
THRESHOLD = 0.1


def style(ax, title):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("training step", fontsize=8, color=MUTED)


def lines(ax, x, series):
    """series: list of (label, values, colour). Draws the lines, with the legend below the
    axes so that it can never cover a curve."""
    for label, values, colour in series:
        ax.plot(x, values, color=colour, linewidth=2, label=label)
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=len(series), handlelength=1.6, columnspacing=1.4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (each with metrics.csv and summary.json)")
    ap.add_argument("--out", default="figures/run.png")
    args = ap.parse_args()

    fig = plt.figure(figsize=(11, 3.5 * len(args.runs)), layout="constrained")
    subfigures = fig.subfigures(len(args.runs), 1, squeeze=False)[:, 0]
    for subfigure, run in zip(subfigures, args.runs):
        row = subfigure.subplots(1, 3)
        m = pd.read_csv(os.path.join(run, "metrics.csv"))
        with open(os.path.join(run, "summary.json")) as f:
            s = json.load(f)
        if "attn_rel_L0_max" not in m.columns:
            raise SystemExit(f"{run}: no attention columns (run made with the first-round code?)")
        m = m[m.step > 0]  # the loss before the first update is far above the plateau
        name = {"adamw": "Adam", "adamw_split": "Adam, two rates"}.get(s["opt"], "Muon")
        if s["opt"] != "adamw" and s["muon_groups"] != "all":
            name += f" on {s['muon_groups']}"
        plateau = s["plateau_steps@0.1"]
        ended = f"plateau ends at step {plateau:,.0f}" if plateau != float("inf") else "plateau did not end"
        label = f"{name}, lr {s['lr']:g}, d = {s['dimension']}, T = {s['sequence_length']}, seed {s['seed']}: {ended}"

        ax = row[0]
        lines(ax, m.step, [("training loss (current batch)", m.train_loss, ORANGE),
                           ("validation loss", m.eval_loss_ID, BLUE)])
        ax.set_yscale("log")
        ax.axhline(THRESHOLD, color=MUTED, linewidth=1, linestyle=":")
        style(ax, "loss (dotted: threshold 0.1)")
        ax.set_ylabel("loss (log scale)", fontsize=8, color=MUTED)
        subfigure.suptitle(label, fontsize=10, color=INK, x=0.01, ha="left")

        ax = row[1]
        layers = sorted(c for c in m.columns if c.startswith("attn_rel_L") and c.endswith("_max"))
        lines(ax, m.step, [(f"layer {i + 1}, most focused head", m[c], colour)
                           for i, (c, colour) in enumerate(zip(layers, (BLUE, ORANGE, AQUA, YELLOW)))])
        ax.axhline(1 / s["sequence_length"], color=MUTED, linewidth=1, linestyle="--")
        ax.set_ylim(-0.02, 1.02)
        style(ax, "attention on the relevant token (dashed: uniform, 1/T)")
        ax.set_ylabel("attention weight", fontsize=8, color=MUTED)

        ax = row[2]
        lines(ax, m.step, [(g, m[f"update_norm_{g}"], colour)
                           for g, colour in zip(("qk", "vo", "mlp", "other"), (BLUE, ORANGE, AQUA, YELLOW))])
        style(ax, "cumulative update norm per parameter group")
        ax.set_ylabel("sum of update norms", fontsize=8, color=MUTED)

        if plateau != float("inf"):
            for ax in row:
                ax.axvline(plateau, color=MUTED, linewidth=1, linestyle=":")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
