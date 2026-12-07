"""Figures and tables for the second round of experiments (learning rate chosen per task size).

Called by analysis/make_report.py; can also be run on its own:

    python analysis/report_v2.py --results results --out report_assets

Needs the run folders results/v2_* (each run = one sub-folder with summary.json and metrics.csv).

Outputs (in --out):
    v2_fig_scaling.pdf     plateau length against T for every d, Adam and Muon, with the fitted laws
    v2_fig_ratio.pdf       plateau(Adam) / plateau(Muon) for the 16 task sizes
    v2_fig_curves.pdf      validation loss and attention on the relevant token against training step
    v2_fig_controls.pdf    Muon on every subset of the hidden matrices
    v2_fig_highrate.pdf    Muon at (64, 128): effect of the learning rate of the other parameters
    v2_fig_batch.pdf       plateau length against batch size
    v2_tab_*.tex           LaTeX tables
    v2_numbers.txt         every number quoted in the text

Conventions
  plateau length  first step at which the validation loss is <= 0.1, linear interpolation between
                  evaluations (every 50 steps), as in the first round.
  emerged         the run reached 0.1 before its step cap.
  stays           the run emerged and its validation loss never went above 0.1 again until the run
                  ended (final runs train to twice the plateau length, at least 500 more steps).
  selection       per optimizer and task size, from the three selection seeds: among the learning
                  rates at which all seeds stay, the one with the shortest mean plateau. The rule
                  that was fixed before the runs only asked for "emerged"; "stays" was added after
                  the final runs showed that at some rates the loss rises again. Both are reported.
  reported rate   the selected rate, unless one of its five report runs does not stay; then the
                  next lower rate that was run on the report seeds. All means, ratios and fits use
                  the five report seeds (0-4) at the reported rate. The selection seeds (100-102)
                  are never used for a reported number.
  errors          standard error of the mean over the five seeds; intervals of the exponents are
                  95% percentile bootstrap intervals (seeds resampled inside every task size).
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

THR = 0.1
PL = "plateau_steps@0.1"
DS = [16, 32, 64, 128]
TS = [32, 64, 128, 256]
SELECT_GRID = {"adamw": "v2_select_adam", "adamw_split": "v2_select_split", "muon": "v2_select_muon"}
REPORT_GRIDS = ["v2_final", "v2_final_extra"]
NAME = {"adamw": "Adam", "adamw_split": "Adam, two rates", "muon": "Muon"}
COLOR = {"adamw": "#1c5cab", "muon": "#d95926"}
MARKER = {"adamw": "o", "muon": "s"}
GROUPS = ["qk", "vo", "mlp", "other"]
ARMS = ["adam", "qk", "vo", "mlp", "qk+vo", "qk+mlp", "vo+mlp", "all"]
ARM_LABEL = {"adam": "none (Adam on everything)", "qk": "query/key", "vo": "value/output", "mlp": "MLP",
             "qk+vo": "query/key + value/output", "qk+mlp": "query/key + MLP",
             "vo+mlp": "value/output + MLP", "all": "all hidden matrices"}
INK, MUTED, GRIDC = "#111111", "#555555", "#dddddd"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ----------------------------------------------------------------------------- data
def load_runs(root):
    """One row per second-round run. Adds, from metrics.csv, the largest and the last validation
    loss after the plateau ended."""
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "v2_*", "*", "summary.json"))):
        with open(path) as f:
            s = json.load(f)
        s["grid"] = path.split(os.sep)[-3]
        s["run_dir"] = os.path.dirname(path)
        m = pd.read_csv(os.path.join(s["run_dir"], "metrics.csv"), usecols=["step", "eval_loss_ID"])
        pl = float(s[PL])
        if math.isfinite(pl):
            after = m[m.step >= pl]
            s["max_after"], s["last_loss"] = float(after.eval_loss_ID.max()), float(after.eval_loss_ID.iloc[-1])
        else:
            s["max_after"], s["last_loss"] = float("nan"), float(m.eval_loss_ID.iloc[-1])
        rows.append(s)
    if not rows:
        raise SystemExit(f"no second-round runs (v2_*) found under {root}")
    df = pd.DataFrame(rows).rename(columns={"dimension": "d", "sequence_length": "T"})
    df["pl"] = df[PL].astype(float)
    df["ok"] = np.isfinite(df["pl"])
    df["stays"] = df["ok"] & (df["max_after"] <= THR + 1e-9)
    return df


def sem(v):
    v = np.asarray(v, float)
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def rate_table(df, arm):
    """Selection runs: {(d, T): {lr: counts and mean plateau over the selection seeds}}."""
    sel = df[(df.grid == SELECT_GRID[arm]) & (df.opt == arm)]
    out = {}
    for (d, T), cell in sel.groupby(["d", "T"]):
        rows = {}
        for lr, x in cell.groupby("lr"):
            rows[float(lr)] = dict(n=len(x), n_ok=int(x.ok.sum()), n_stay=int(x.stays.sum()),
                                   mean=float(x.pl.mean()) if x.ok.all() else float("nan"),
                                   cap=int(x.max_iters.max()), other=float(x.adamw_lr.iloc[0]))
        out[(d, T)] = rows
    return out


def choose(rows, need):
    """Shortest mean plateau among the rates at which every selection seed emerged (need='n_ok',
    the rule fixed before the runs) or stays below the threshold (need='n_stay', the amended rule)."""
    n = max(r["n"] for r in rows.values())
    eligible = {lr: r["mean"] for lr, r in rows.items() if r["n"] == n and r[need] == n}
    return min(eligible, key=eligible.get) if eligible else None


def report_runs(df, arm):
    return df[df.grid.isin(REPORT_GRIDS) & (df.opt == arm) & (df.muon_groups == "all")]


def reported(df, arm):
    """{(d, T): dict(lr, runs, first, stable, also)} for Adam or Muon. 'runs' are the five report
    runs at the reported rate; 'also' lists the other rates run on the report seeds."""
    out = {}
    rep = report_runs(df, arm)
    for (d, T), rows in rate_table(df, arm).items():
        first, stable = choose(rows, "n_ok"), choose(rows, "n_stay")
        cell = rep[(rep.d == d) & (rep["T"] == T)]
        rate = stable
        while True:
            runs = cell[np.isclose(cell.lr, rate)]
            if len(runs) and bool(runs.stays.all()):
                break
            lower = [r for r in sorted(cell.lr.unique()) if r < rate * 0.999]
            if not lower:
                raise SystemExit(f"{arm} ({d}, {T}): no rate at which all report runs stay below the threshold")
            rate = lower[-1]
        assert len(runs) == 5 and sorted(runs.seed) == [0, 1, 2, 3, 4], (arm, d, T, len(runs))
        also = [(float(lr), x.sort_values("seed")) for lr, x in cell.groupby("lr") if not np.isclose(lr, rate)]
        out[(d, T)] = dict(lr=float(rate), runs=runs.sort_values("seed"), first=first, stable=stable, also=also)
    assert len(out) == 16, (arm, len(out))
    return out


def fit_power_law(keys, y):
    X = np.array([[1.0, math.log(d), math.log(T)] for d, T in keys])
    ly = np.log(y)
    coef, *_ = np.linalg.lstsq(X, ly, rcond=None)
    pred = X @ coef
    return coef, 1 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()


def fit_reported(rep, n_boot=5000, seed=0):
    """Least squares of log(mean plateau) on log d and log T over the 16 task sizes."""
    keys = sorted(rep)
    values = [rep[k]["runs"].pl.values for k in keys]
    coef, r2 = fit_power_law(keys, [v.mean() for v in values])
    rng = np.random.default_rng(seed)
    boots = np.array([fit_power_law(keys, [rng.choice(v, size=len(v), replace=True).mean() for v in values])[0]
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return dict(c=math.exp(coef[0]), a=coef[1], b=coef[2], a_ci=(lo[1], hi[1]), b_ci=(lo[2], hi[2]), r2=r2, n=len(keys))


def fmt_int(x):
    return f"{x:,.0f}".replace(",", "{,}")


def fmt_rate(lr):
    """3e-05 -> $3\\cdot10^{-5}$, 0.001 -> $10^{-3}$."""
    exp = math.floor(math.log10(lr) + 1e-9)
    mant = lr / 10 ** exp
    return f"$10^{{{exp}}}$" if abs(mant - 1) < 1e-6 else f"${mant:.0f}\\cdot10^{{{exp}}}$"


def pm(v):
    return f"{fmt_int(np.mean(v))} $\\pm$ {fmt_int(sem(v))}"


def write(out, name, lines):
    with open(os.path.join(out, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def plain_log_ticks(axis, subs=(1, 2, 5)):
    """Log axis with ticks at 1, 2 and 5 times every power of ten, written out as plain numbers."""
    axis.set_major_locator(LogLocator(base=10, subs=subs, numticks=20))
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axis.set_minor_formatter(NullFormatter())


# ----------------------------------------------------------------------------- figures
def fig_scaling(R, fits, out):
    """Plateau length against T, one panel per d. Log-log axes, because the plateau is expected to
    follow a power law, which is a straight line there. Error bars: s.e.m. over five seeds."""
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.75), sharey=True)
    for ax, d in zip(axes, DS):
        for arm in ("adamw", "muon"):
            means = [R[arm][(d, T)]["runs"].pl.mean() for T in TS]
            errs = [sem(R[arm][(d, T)]["runs"].pl.values) for T in TS]
            ax.errorbar(TS, means, yerr=errs, color=COLOR[arm], marker=MARKER[arm], ms=3, capsize=1.5,
                        elinewidth=0.7, lw=0, zorder=3)
            f = fits[arm]
            ts = np.array([TS[0] / 1.15, TS[-1] * 1.15])
            ax.plot(ts, f["c"] * d ** f["a"] * ts ** f["b"], color=COLOR[arm], lw=0.9, ls=(0, (4, 2)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(TS)
        ax.set_xticklabels([str(t) for t in TS])
        ax.minorticks_off()
        ax.set_title(f"$d={d}$")
        ax.set_xlabel("sequence length $T$")
    axes[0].set_ylabel("plateau length (steps)")
    handles = [plt.Line2D([], [], color=COLOR[a], marker=MARKER[a], ms=3.5, lw=0, label=NAME[a] + ", mean of 5 seeds")
               for a in ("adamw", "muon")]
    handles.append(plt.Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 2)), label="fitted power law"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
    save(fig, out, "v2_fig_scaling")


def fig_ratio(R, out):
    """Adam's plateau divided by Muon's. One hue, light to dark, on a log colour scale."""
    ratio = np.array([[R["adamw"][(d, T)]["runs"].pl.mean() / R["muon"][(d, T)]["runs"].pl.mean() for T in TS] for d in DS])
    cmap = LinearSegmentedColormap.from_list("blues", ["#eef4fb", "#8fb8e6", "#1c5cab", "#0d2f5c"])
    fig, ax = plt.subplots(figsize=(2.5, 1.9))
    im = ax.imshow(ratio, cmap=cmap, norm=LogNorm(vmin=1.0, vmax=12.0), aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{ratio[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if ratio[i, j] > 3.2 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(TS)
    ax.set_yticks(range(4))
    ax.set_yticklabels(DS)
    ax.set_xlabel("sequence length $T$")
    ax.set_ylabel("input dimension $d$")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)  # gap between the cells
    ax.tick_params(which="both", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[1, 2, 4, 8])
    cb.ax.set_yticklabels(["1", "2", "4", "8"])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    cb.set_label("plateau of Adam / plateau of Muon", fontsize=7)
    save(fig, out, "v2_fig_ratio")


def fig_curves(R, out, sizes=((16, 64), (64, 128), (128, 256))):
    """Validation loss (top) and attention of the most focused head on the relevant token (bottom)
    for all five report runs. Steps on a log axis, because Adam and Muon differ by up to a factor
    of ten; loss on a log axis, because it falls by orders of magnitude after the plateau."""
    fig, axes = plt.subplots(2, len(sizes), figsize=(5.5, 2.9), sharex="col", sharey="row")
    for col, (d, T) in enumerate(sizes):
        top, bottom = axes[0, col], axes[1, col]
        for arm in ("adamw", "muon"):
            for _, r in R[arm][(d, T)]["runs"].iterrows():
                m = pd.read_csv(os.path.join(r.run_dir, "metrics.csv"), usecols=["step", "eval_loss_ID", "attn_rel_max"])
                m = m[m.step > 0]
                top.plot(m.step, m.eval_loss_ID, color=COLOR[arm], lw=0.8, alpha=0.9)
                bottom.plot(m.step, m.attn_rel_max, color=COLOR[arm], lw=0.8, alpha=0.9)
        top.axhline(THR, color=MUTED, lw=0.6, ls=(0, (1, 2)))
        bottom.axhline(1 / T, color=MUTED, lw=0.6, ls=(0, (4, 2)))
        top.set_xscale("log")
        top.set_yscale("log")
        top.set_ylim(3e-4, 3)
        bottom.xaxis.set_minor_formatter(NullFormatter())
        bottom.set_ylim(-0.03, 1.03)
        top.set_title(f"$d={d}$, $T={T}$")
        bottom.set_xlabel("training step")
    axes[0, 0].set_ylabel("validation loss")
    axes[1, 0].set_ylabel("attention on\nrelevant token")
    # both labels sit on the left of the last column, where the runs are still on the plateau
    axes[0, -1].annotate("threshold 0.1", xy=(0, THR), xycoords=("axes fraction", "data"), xytext=(3, -7),
                         textcoords="offset points", ha="left", fontsize=6, color=MUTED)
    axes[1, -1].annotate("uniform attention, $1/T$", xy=(0, 1 / sizes[-1][1]), xycoords=("axes fraction", "data"),
                         xytext=(3, 5), textcoords="offset points", ha="left", fontsize=6, color=MUTED)
    handles = [plt.Line2D([], [], color=COLOR[a], lw=1.2, label=NAME[a] + " (5 seeds)") for a in ("adamw", "muon")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    save(fig, out, "v2_fig_curves")


def control_cells(df, grid="v2_controls_extra"):
    c = df[df.grid == grid].copy()
    c["arm"] = np.where(c.opt == "adamw", "adam", c.muon_groups)
    return c


def fig_controls(df, out):
    """Plateau length for Muon on every subset of the hidden matrices. Log axis: the arms differ by
    more than a factor of ten. Error bars: s.e.m. over five seeds (often smaller than the marker)."""
    c = control_cells(df)
    sizes = sorted({(int(d), int(T)) for d, T in zip(c.d, c["T"])})
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.5, 1.9), sharey=True)
    for ax, (d, T) in zip(axes, sizes):
        cell = c[(c.d == d) & (c["T"] == T)]
        adam = cell[cell.arm == "adam"].pl.mean()
        ax.axvline(adam, color=COLOR["adamw"], lw=0.9, ls=(0, (4, 2)))
        for i, arm in enumerate(ARMS):
            v = cell[cell.arm == arm].pl.values
            colour = COLOR["adamw"] if arm == "adam" else COLOR["muon"]
            ax.errorbar([v.mean()], [i], xerr=[sem(v)], color=colour, marker=MARKER["adamw" if arm == "adam" else "muon"],
                        ms=3.5, capsize=1.5, elinewidth=0.7, lw=0)
        muon_lr = cell[cell.opt == "muon"].lr.iloc[0]
        adam_lr = cell[cell.opt == "adamw"].lr.iloc[0]
        ax.set_xscale("log")
        plain_log_ticks(ax.xaxis)
        ax.set_title(f"$d={d}$, $T={T}$\nMuon at {fmt_rate(muon_lr)}, Adam at {fmt_rate(adam_lr)}")
        ax.set_xlabel("plateau length (steps)")
        ax.set_yticks(range(len(ARMS)))
        ax.set_yticklabels([ARM_LABEL[a] for a in ARMS])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel("Muon on")
    handles = [plt.Line2D([], [], color=COLOR["adamw"], lw=0.9, ls=(0, (4, 2)), label="Adam on everything"),
               plt.Line2D([], [], color=COLOR["muon"], marker="s", ms=3.5, lw=0, label="Muon on the subset, Adam on the rest")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.2))
    save(fig, out, "v2_fig_controls")


def highrate_cells(df):
    h = df[df.grid == "v2_highrate"].copy()
    h["coupled"] = np.isclose(h.adamw_lr, h.lr)
    return h


def fig_highrate(df, out):
    """Muon at (64, 128). The other parameters use Adam at Muon's rate (as in the first round) or
    at 3e-4. Small markers: single runs; lines: means of the rates at which all five runs emerged."""
    h = highrate_cells(df)
    fig, ax = plt.subplots(figsize=(2.9, 1.9))
    styles = {True: ("#8a8a8a", "D", "other parameters: Adam at Muon's rate"),
              False: (COLOR["muon"], "s", "other parameters: Adam at $3\\cdot10^{-4}$")}
    cap = int(h.max_iters.max())
    for coupled, (colour, marker, label) in styles.items():
        x = h[h.coupled == coupled]
        xs, ys = [], []
        for lr, g in x.groupby("lr"):
            ax.plot([lr] * int(g.ok.sum()), g[g.ok].pl, marker=marker, ms=2.2, lw=0, color=colour, alpha=0.55, mew=0)
            if g.ok.all():
                xs.append(lr), ys.append(g.pl.mean())
            else:  # runs that never left the plateau: open marker at the cap
                ax.plot([lr * (0.93 if coupled else 1.07)], [cap], marker=marker, ms=3.6, mfc="white", mec=colour, mew=0.9, lw=0, clip_on=False)
        ax.plot(xs, ys, color=colour, marker=marker, ms=3.6, lw=1.1, label=label)
    ax.axhline(cap, color=MUTED, lw=0.6, ls=(0, (1, 2)))
    ax.annotate("cap; open marker: no run emerged", xy=(0, cap), xycoords=("axes fraction", "data"), xytext=(2, -7),
                textcoords="offset points", fontsize=6, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    rates = sorted(h.lr.unique())
    ax.set_xticks(rates)
    ax.set_xticklabels([fmt_rate(lr) for lr in rates])
    ax.xaxis.set_minor_formatter(NullFormatter())
    plain_log_ticks(ax.yaxis)
    ax.set_xlabel("learning rate of Muon")
    ax.set_ylabel("plateau length (steps)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=1)
    save(fig, out, "v2_fig_highrate")


def fig_batch(df, out):
    """Plateau length against batch size at a size on the power law and at one with long plateaus
    in the first round. Small markers: single runs; lines: means of three seeds."""
    b = df[df.grid == "v2_batch"]
    sizes = sorted({(int(d), int(T)) for d, T in zip(b.d, b["T"])})
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.4, 1.8), sharey=True)
    for ax, (d, T) in zip(axes, sizes):
        for arm in ("adamw", "muon"):
            x = b[(b.d == d) & (b["T"] == T) & (b.opt == arm)]
            bs = sorted(x.batch_size.unique())
            ax.plot(x.batch_size, x.pl, marker=MARKER[arm], ms=2.2, lw=0, color=COLOR[arm], alpha=0.55, mew=0)
            ax.plot(bs, [x[x.batch_size == k].pl.mean() for k in bs], color=COLOR[arm], marker=MARKER[arm], ms=3.6, lw=1.1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([str(k) for k in bs])
        ax.minorticks_off()
        ax.set_title(f"$d={d}$, $T={T}$")
        ax.set_xlabel("batch size")
    axes[0].set_ylabel("plateau length (steps)")
    handles = [plt.Line2D([], [], color=COLOR["adamw"], marker="o", ms=3.5, label="Adam, $3\\cdot10^{-4}$"),
               plt.Line2D([], [], color=COLOR["muon"], marker="s", ms=3.5, label="Muon, $10^{-3}$ (Adam $3\\cdot10^{-4}$ on the rest)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, out, "v2_fig_batch")


# ----------------------------------------------------------------------------- tables
def tab_main(R, out):
    """Dagger: the reported rate is not the one selected by the rule fixed before the runs.
    Double dagger: the other parameters of the Muon runs use Adam at the rate first selected for
    Adam (1e-3), which is not the rate reported for Adam at that size."""
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Adam} & \multicolumn{2}{c}{Muon} & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"$(d, T)$ & rate & plateau (steps) & rate & plateau (steps) & Adam / Muon \\", r"\midrule"]
    for d in DS:
        for T in TS:
            a, m = R["adamw"][(d, T)], R["muon"][(d, T)]
            dagger = lambda x: "\\dagger" if x["lr"] != x["first"] else ""
            other = "" if np.isclose(m["runs"].adamw_lr.iloc[0], a["lr"]) else "\\ddagger"
            note = lambda marks: f"\\rlap{{$^{{{marks}}}$}}" if marks else ""  # does not shift the column
            ratio = a["runs"].pl.mean() / m["runs"].pl.mean()
            lines.append(f"$({d}, {T})$ & {fmt_rate(a['lr'])}{note(dagger(a))} & {pm(a['runs'].pl.values)} & "
                         f"{fmt_rate(m['lr'])}{note(dagger(m) + other)} & {pm(m['runs'].pl.values)} & {ratio:.1f} \\\\")
        if d != DS[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_main.tex", lines)


def tab_fits(fits, out):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Optimizer & $c$ & exponent of $d$ & exponent of $T$ & $R^2$ & sizes \\", r"\midrule"]
    for arm in ("adamw", "muon"):
        f = fits[arm]
        lines.append(f"{NAME[arm]} & {f['c']:.3f} & {f['a']:.2f} [{f['a_ci'][0]:.2f}, {f['a_ci'][1]:.2f}] & "
                     f"{f['b']:.2f} [{f['b_ci'][0]:.2f}, {f['b_ci'][1]:.2f}] & {f['r2']:.3f} & {f['n']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_fits.tex", lines)


def tab_also_run(R, out):
    """Settings that were run on the report seeds but are not the reported ones."""
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Optimizer & $(d, T)$ & rate & emerged & stay below 0.1 & plateau of emerged runs \\", r"\midrule"]
    for arm in ("adamw", "muon"):
        for key in sorted(R[arm]):
            for lr, x in R[arm][key]["also"]:
                ok = x[x.ok]
                mean = fmt_int(ok.pl.mean()) if len(ok) else "--"
                lines.append(f"{NAME[arm]} & $({key[0]}, {key[1]})$ & {fmt_rate(lr)} & {int(x.ok.sum())}/{len(x)} & "
                             f"{int(x.stays.sum())}/{len(x)} & {mean} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_also_run.tex", lines)


def cell_text(r):
    if r["n_stay"] == r["n"]:
        return fmt_int(r["mean"])
    if r["n_ok"] == r["n"]:
        return f"{fmt_int(r['mean'])}$^{{{r['n_stay']}}}$"  # all emerged, only n_stay stay below the threshold
    return f"{r['n_ok']}/{r['n']}"


def tab_selection(df, R, out):
    """Selection runs: mean plateau of the three selection seeds per learning rate."""
    for arm, short in (("adamw", "adam"), ("adamw_split", "split"), ("muon", "muon")):
        tables = rate_table(df, arm)
        rates = sorted({lr for rows in tables.values() for lr in rows})
        lines = [r"\begin{tabular}{l" + ("r" if arm == "adamw" else "rr") + "r" * len(rates) + "}", r"\toprule",
                 "$(d, T)$ & cap" + ("" if arm == "adamw" else " & other") + " & " + " & ".join(fmt_rate(r) for r in rates) + r" \\",
                 r"\midrule"]
        for d in DS:
            for T in TS:
                rows = tables[(d, T)]
                stable = choose(rows, "n_stay")
                cells = []
                for r in rates:
                    if r not in rows:
                        cells.append("")
                        continue
                    txt = cell_text(rows[r])
                    cells.append(f"\\textbf{{{txt}}}" if r == stable else txt)
                any_row = next(iter(rows.values()))
                other = "" if arm == "adamw" else f" & {fmt_rate(any_row['other'])}"
                lines.append(f"$({d}, {T})$ & {fmt_int(max(r['cap'] for r in rows.values()))}{other} & " + " & ".join(cells) + r" \\")
            if d != DS[-1]:
                lines.append(r"\addlinespace")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(out, f"v2_tab_select_{short}.tex", lines)


def two_rate_rows(df, R):
    """Adam with two rates: selected rate of the hidden matrices (rule fixed before the runs) and
    its five report runs, next to plain Adam at the rate that sets the other parameters."""
    tables = rate_table(df, "adamw_split")
    fin = df[(df.grid == "v2_final_split")]
    rows = []
    for d in DS:
        for T in TS:
            first = choose(tables[(d, T)], "n_ok")
            x = fin[(fin.d == d) & (fin["T"] == T)].sort_values("seed")
            assert len(x) == 5 and np.isclose(x.lr.iloc[0], first), (d, T)
            other = float(x.adamw_lr.iloc[0])
            adam = report_runs(df, "adamw")
            adam = adam[(adam.d == d) & (adam["T"] == T) & np.isclose(adam.lr, other)].sort_values("seed")
            rows.append(dict(d=d, T=T, hidden=float(first), other=other, runs=x, adam=adam, same=bool(np.isclose(first, other))))
    return rows


def tab_two_rate(df, R, out):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Adam, one rate} & \multicolumn{3}{c}{Adam, two rates} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
             r"$(d, T)$ & rate & plateau & hidden matrices & other & plateau \\", r"\midrule"]
    for r in two_rate_rows(df, R):
        if r["same"]:
            continue

        def cell(x):
            return pm(x.pl.values) if x.stays.all() else f"{int(x.stays.sum())}/5 stay"

        lines.append(f"$({r['d']}, {r['T']})$ & {fmt_rate(r['other'])} & {cell(r['adam'])} & {fmt_rate(r['hidden'])} & "
                     f"{fmt_rate(r['other'])} & {cell(r['runs'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_two_rate.tex", lines)


def tab_controls(df, out):
    c = control_cells(df)
    sizes = sorted({(int(d), int(T)) for d, T in zip(c.d, c["T"])})
    lines = [r"\begin{tabular}{l" + "rr" * len(sizes) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$({d}, {T})$}}" for d, T in sizes) + r" \\",
             "Muon on & " + " & ".join("plateau (steps) & vs. Adam" for _ in sizes) + r" \\", r"\midrule"]
    for arm in ARMS:
        cells = []
        for d, T in sizes:
            cell = c[(c.d == d) & (c["T"] == T)]
            v = cell[cell.arm == arm]
            assert len(v) == 5 and v.stays.all(), (arm, d, T)
            adam = cell[cell.arm == "adam"].pl.mean()
            cells.append(f"{pm(v.pl.values)} & {v.pl.mean() / adam:.2f}")
        lines.append(f"{ARM_LABEL[arm]} & " + " & ".join(cells) + r" \\")
        if arm == "adam":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_controls.tex", lines)


def tab_controls_first(df, out):
    """The first run of the control, at rates at which not every arm finishes."""
    c = control_cells(df, "v2_controls")
    sizes = sorted({(int(d), int(T)) for d, T in zip(c.d, c["T"])})
    lines = [r"\begin{tabular}{l" + "rrr" * len(sizes) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$({d}, {T})$}}" for d, T in sizes) + r" \\",
             "Muon on & " + " & ".join("emerged & stay & plateau" for _ in sizes) + r" \\", r"\midrule"]
    for arm in ARMS:
        cells = []
        for d, T in sizes:
            v = c[(c.d == d) & (c["T"] == T) & (c.arm == arm)]
            ok = v[v.ok]
            cells.append(f"{int(v.ok.sum())}/5 & {int(v.stays.sum())}/5 & {fmt_int(ok.pl.mean()) if len(ok) else '--'}")
        lines.append(f"{ARM_LABEL[arm]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_controls_first.tex", lines)


def plateau_noise(run):
    """Median, over the measurements on the plateau (validation loss above 0.4), of the gradient
    signal and noise of the hidden matrices (summed over qk, vo, mlp)."""
    m = pd.read_csv(os.path.join(run.run_dir, "metrics.csv"))
    end = run["plateau_steps@0.4"]
    m = m[m.gnoise_qk.notna() & (m.step > 0) & (m.step < (end if math.isfinite(end) else float("inf")))]
    if len(m) == 0:
        return float("nan"), 0
    signal = (m.gsignal_qk + m.gsignal_vo + m.gsignal_mlp).median()
    noise = (m.gnoise_qk + m.gnoise_vo + m.gnoise_mlp).median()
    return math.sqrt(max(signal, 0.0) / noise), len(m)


def batch_rows(df):
    b = df[df.grid == "v2_batch"]
    rows = []
    for (d, T, arm, batch), x in b.groupby(["d", "T", "opt", "batch_size"]):
        snr = [plateau_noise(r) for _, r in x.iterrows()]
        rows.append(dict(d=int(d), T=int(T), arm=arm, batch=int(batch), runs=x.sort_values("seed"),
                         snr=float(np.nanmean([s for s, _ in snr])), n_meas=int(np.mean([n for _, n in snr]))))
    return rows


def tab_batch(df, out):
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"$(d, T)$ & Optimizer & batch & plateau (steps) & sequences seen & signal / noise & measurements \\", r"\midrule"]
    last = None
    for r in batch_rows(df):
        if last is not None and (r["d"], r["T"]) != last:
            lines.append(r"\addlinespace")
        last = (r["d"], r["T"])
        v = r["runs"].pl.values
        assert r["runs"].stays.all()
        lines.append(f"$({r['d']}, {r['T']})$ & {NAME[r['arm']]} & {r['batch']} & {pm(v)} & "
                     f"{v.mean() * r['batch'] / 1e6:.2f}M & {r['snr']:.2f} & {r['n_meas']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_batch.tex", lines)


def movement(runs):
    g = lambda col: float(runs[col].mean())
    return dict(total=g("plateau_update_norm@0.1"), disp=g("plateau_displacement_total@0.1"),
                **{k: g(f"plateau_update_norm_{k}@0.1") for k in GROUPS},
                att_frac=float((runs["attention_steps@0.5"] / runs.pl).mean()),
                att_end=g("plateau_attention@0.1"), att_final=g("final_attention"),
                last=float(runs.last_loss.median()))


def tab_movement(R, out):
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Adam} & \multicolumn{4}{c}{Muon} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"$(d, T)$ & path & hidden & other & distance & path & hidden & other & distance \\", r"\midrule"]
    for d in DS:
        for T in TS:
            cells = []
            for arm in ("adamw", "muon"):
                runs = R[arm][(d, T)]["runs"]
                mv = movement(runs)
                hidden = float((runs["plateau_update_norm_qk@0.1"] + runs["plateau_update_norm_vo@0.1"] + runs["plateau_update_norm_mlp@0.1"]).mean())
                cells.append(f"{mv['total']:.0f} & {hidden:.0f} & {mv['other']:.0f} & {mv['disp']:.0f}")
            lines.append(f"$({d}, {T})$ & " + " & ".join(cells) + r" \\")
        if d != DS[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out, "v2_tab_movement.tex", lines)


# ----------------------------------------------------------------------------- numbers
def numbers(df, R, fits, out):
    buf = []
    log = buf.append
    log(f"second-round runs: {len(df)} in " + ", ".join(f"{g} ({n})" for g, n in sorted(df.grid.value_counts().items())))
    log("")
    log("SELECTION (three selection seeds; 'first' = all seeds emerged, 'stable' = all seeds stay below 0.1)")
    for arm in ("adamw", "adamw_split", "muon"):
        tables = rate_table(df, arm)
        first = {k: choose(v, "n_ok") for k, v in tables.items()}
        stable = {k: choose(v, "n_stay") for k, v in tables.items()}
        changed = {k: (first[k], stable[k]) for k in tables if first[k] != stable[k]}
        log(f"{NAME[arm]}: stable rule, rate -> sizes: " + "; ".join(
            f"{lr:g}: {[k for k in sorted(stable) if stable[k] == lr]}" for lr in sorted(set(stable.values()))))
        log(f"{NAME[arm]}: sizes where the two rules differ (first, stable): {changed}")
        n_runs = len(df[(df.grid == SELECT_GRID[arm])])
        log(f"{NAME[arm]}: {n_runs} selection runs; rates tried per size: min {min(len(v) for v in tables.values())}, max {max(len(v) for v in tables.values())}")
    log("")
    log("MAIN COMPARISON (five report seeds at the reported rate)")
    ratios = {}
    for key in sorted(R["adamw"]):
        a, m = R["adamw"][key], R["muon"][key]
        ratios[key] = a["runs"].pl.mean() / m["runs"].pl.mean()
        log(f"{key}: Adam lr {a['lr']:g} (first {a['first']:g}, stable {a['stable']:g}) {a['runs'].pl.mean():.0f} +- {sem(a['runs'].pl.values):.0f} | "
            f"Muon lr {m['lr']:g} (first {m['first']:g}, stable {m['stable']:g}), other {m['runs'].adamw_lr.iloc[0]:g}, "
            f"{m['runs'].pl.mean():.0f} +- {sem(m['runs'].pl.values):.0f} | ratio {ratios[key]:.2f}")
    r = np.array(list(ratios.values()))
    log(f"ratio Adam/Muon: min {r.min():.2f} at {min(ratios, key=ratios.get)}, max {r.max():.2f} at {max(ratios, key=ratios.get)}, median {np.median(r):.2f}; "
        f"Muon faster at {int((r > 1).sum())} of {len(r)} sizes")
    for lo, hi in ((0, 2), (2, 3), (3, 100)):
        log(f"  sizes with ratio in [{lo}, {hi}): {[k for k, v in sorted(ratios.items()) if lo <= v < hi]}")
    rel = [sem(R[arm][k]["runs"].pl.values) / R[arm][k]["runs"].pl.mean() for arm in ("adamw", "muon") for k in R[arm]]
    log(f"s.e.m. / mean over the 32 reported cells: median {np.median(rel):.3f}, max {np.max(rel):.3f}")
    for arm in ("adamw", "muon"):
        moved = {k: (v["stable"], v["lr"]) for k, v in sorted(R[arm].items()) if v["lr"] != v["stable"]}
        log(f"{NAME[arm]}: reported rate below the stably selected one (selected, reported): {moved}")
        for key in sorted(R[arm]):
            for lr, x in R[arm][key]["also"]:
                ok = x[x.ok]
                log(f"  also run: {NAME[arm]} {key} lr {lr:g}: emerged {int(x.ok.sum())}/5, stay {int(x.stays.sum())}/5, "
                    f"mean plateau of emerged {ok.pl.mean() if len(ok) else float('nan'):.0f}, largest last loss {x.last_loss.max():.3g}")
    mismatch = {k: (float(R["muon"][k]["runs"].adamw_lr.iloc[0]), R["adamw"][k]["lr"]) for k in sorted(R["muon"])
                if not np.isclose(R["muon"][k]["runs"].adamw_lr.iloc[0], R["adamw"][k]["lr"])}
    log(f"Muon runs whose other parameters are not at Adam's reported rate (rate used, Adam's reported rate): {mismatch}")
    log("")
    log("FITS plateau = c * d^a * T^b over the 16 sizes (rate chosen per size)")
    for arm in ("adamw", "muon"):
        f = fits[arm]
        log(f"{NAME[arm]}: c = {f['c']:.4f}, a = {f['a']:.2f} [{f['a_ci'][0]:.2f}, {f['a_ci'][1]:.2f}], "
            f"b = {f['b']:.2f} [{f['b_ci'][0]:.2f}, {f['b_ci'][1]:.2f}], R2 = {f['r2']:.3f}")
    log("")
    log("MOVEMENT AND ATTENTION at the end of the plateau (means over five seeds)")
    for arm in ("adamw", "muon"):
        for key in sorted(R[arm]):
            mv = movement(R[arm][key]["runs"])
            log(f"{NAME[arm]} {key}: path {mv['total']:.1f} (qk {mv['qk']:.1f}, vo {mv['vo']:.1f}, mlp {mv['mlp']:.1f}, other {mv['other']:.1f}), "
                f"distance {mv['disp']:.1f}; attention reaches 0.5 at {mv['att_frac']:.2f} of the plateau, is {mv['att_end']:.2f} when the loss "
                f"reaches 0.1 and {mv['att_final']:.2f} at the end of the run; median last loss {mv['last']:.2g}")
    path_ratio = {k: movement(R["adamw"][k]["runs"])["total"] / movement(R["muon"][k]["runs"])["total"] for k in sorted(R["adamw"])}
    log("path length Adam / Muon: " + ", ".join(f"{k}: {v:.2f}" for k, v in path_ratio.items()))
    log(f"  Muon's path is longer at {sum(v < 1 for v in path_ratio.values())} of 16 sizes")
    log("")
    log("ADAM WITH TWO RATES (rate of the hidden matrices selected by the rule fixed before the runs)")
    rows = two_rate_rows(df, R)
    log(f"selected hidden rate equals the rate of plain Adam at {sum(r['same'] for r in rows)} of 16 sizes")
    for r in rows:
        x, a = r["runs"], r["adam"]
        log(f"  ({r['d']}, {r['T']}): hidden {r['hidden']:g}, other {r['other']:g}: emerged {int(x.ok.sum())}/5, stay {int(x.stays.sum())}/5, "
            f"{x[x.ok].pl.mean():.0f} +- {sem(x[x.ok].pl.values):.0f} | plain Adam at {r['other']:g}: stay {int(a.stays.sum())}/5, "
            f"{a[a.ok].pl.mean():.0f} +- {sem(a[a.ok].pl.values):.0f}" + ("  (same setting)" if r["same"] else ""))
    log("")
    log("CONTROL: Muon on subsets of the hidden matrices (v2_controls_extra; five seeds, all stay)")
    c = control_cells(df)
    for (d, T), cell in c.groupby(["d", "T"]):
        adam = cell[cell.arm == "adam"].pl.mean()
        log(f"({d}, {T}): Muon lr {cell[cell.opt == 'muon'].lr.iloc[0]:g}, Adam lr {cell[cell.opt == 'adamw'].lr.iloc[0]:g}")
        for arm in ARMS:
            v = cell[cell.arm == arm]
            log(f"  {arm:7s} {v.pl.mean():7.0f} +- {sem(v.pl.values):4.0f}  x{v.pl.mean() / adam:.2f} of Adam  stay {int(v.stays.sum())}/5  "
                f"path {v['plateau_update_norm@0.1'].mean():.1f}")
        g = lambda arm: cell[cell.arm == arm].pl.mean()
        log(f"  adding query/key: vo -> qk+vo x{g('qk+vo') / g('vo'):.2f}; vo+mlp -> all x{g('all') / g('vo+mlp'):.2f}; "
            f"adam -> qk x{g('qk') / g('adam'):.2f}; mlp -> qk+mlp x{g('qk+mlp') / g('mlp'):.2f}")
    c1 = control_cells(df, "v2_controls")
    for (d, T), cell in c1.groupby(["d", "T"]):
        log(f"first control ({d}, {T}), Muon lr {cell[cell.opt == 'muon'].lr.iloc[0]:g}, Adam lr {cell[cell.opt == 'adamw'].lr.iloc[0]:g}: "
            + "; ".join(f"{arm} {int(cell[cell.arm == arm].ok.sum())}/5 emerged, {int(cell[cell.arm == arm].stays.sum())}/5 stay" for arm in ARMS))
    log("")
    log("HIGH RATES: Muon at (64, 128), five seeds")
    h = highrate_cells(df)
    for (lr, coupled), x in h.groupby(["lr", "coupled"]):
        ok = x[x.ok]
        log(f"  Muon lr {lr:g}, other parameters at {'the same rate' if coupled else '3e-4'}: emerged {int(x.ok.sum())}/5, stay {int(x.stays.sum())}/5, "
            f"{ok.pl.mean() if len(ok) else float('nan'):.0f} +- {sem(ok.pl.values) if len(ok) > 1 else float('nan'):.0f}")
    log("")
    log("BATCH SIZE: Adam 3e-4; Muon 1e-3 with Adam 3e-4 on the other parameters; three seeds")
    for r in batch_rows(df):
        v = r["runs"].pl.values
        log(f"  ({r['d']}, {r['T']}) {NAME[r['arm']]} batch {r['batch']}: {v.mean():.0f} +- {sem(v):.0f}, runs {np.round(v).astype(int).tolist()}, "
            f"signal/noise on the plateau {r['snr']:.2f} from {r['n_meas']} measurements per run")
    write(out, "v2_numbers.txt", buf)


def main(results="results", out="report_assets"):
    os.makedirs(out, exist_ok=True)
    df = load_runs(results)
    R = {arm: reported(df, arm) for arm in ("adamw", "muon")}
    fits = {arm: fit_reported(R[arm]) for arm in ("adamw", "muon")}
    numbers(df, R, fits, out)
    tab_main(R, out)
    tab_fits(fits, out)
    tab_also_run(R, out)
    tab_selection(df, R, out)
    tab_two_rate(df, R, out)
    tab_controls(df, out)
    tab_controls_first(df, out)
    tab_batch(df, out)
    tab_movement(R, out)
    fig_scaling(R, fits, out)
    fig_ratio(R, out)
    fig_curves(R, out)
    fig_controls(df, out)
    fig_highrate(df, out)
    fig_batch(df, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report_assets")
    args = ap.parse_args()
    main(args.results, args.out)
