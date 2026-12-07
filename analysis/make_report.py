"""Regenerates every figure and table of the report from the saved runs.

    python analysis/make_report.py --results results --out report_assets

`results/` must contain the run folders lr_sweep/, main_grid/, main_tuned/ and controls_tuned/
(each run = one sub-folder with summary.json and metrics.csv, as written by sl_lr_learning.py).
This file makes the figures and tables of the first round of experiments. If the folders of the
second round (v2_*) are there as well, it then calls analysis/report_v2.py, which writes
v2_fig_*.pdf, v2_tab_*.tex and v2_numbers.txt (see the docstring of that file).

Outputs of the first round (in --out):
    fig_curves.pdf      validation loss against training step, Adam vs Muon, three task sizes
    fig_scaling.pdf     plateau length against T for every d, all four optimizer settings
    fig_ratio.pdf       plateau(Adam) / plateau(Muon): steps, update norm, best-of-two learning rates
    fig_lr_sweep.pdf    plateau length against learning rate
    fig_trainval.pdf    training and validation loss for one run per optimizer (appendix)
    tab_*.tex           LaTeX tables that main.tex \\input's
    numbers.txt         every number quoted in the text

Conventions: plateau length = first step at which the validation loss is <= 0.1 (linear
interpolation between evaluations, which happen every 50 steps). A run that has not reached 0.1
after 50,000 steps is "censored". A cell (d, T) is "complete" if all its seeds reached 0.1; means,
ratios and fits use complete cells only, and censored cells are shown separately.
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

CAP = 50000
THR = "0.1"
DS = [16, 32, 64, 128]
TS = [32, 64, 128, 256]

# (key, grid folder, optimizer, learning rate, label, colour, line style, marker)
SERIES = [
    ("A1", "main_grid", "adamw", 1e-4, r"Adam, $\eta=10^{-4}$ (as in Zucchet et al.)", "#86b6ef", (0, (4, 2)), "o"),
    ("A3", "main_tuned", "adamw", 3e-4, r"Adam, $\eta=3\cdot10^{-4}$", "#1c5cab", "-", "o"),
    ("M1", "main_tuned", "muon", 1e-3, r"Muon, $\eta=10^{-3}$", "#d95926", "-", "s"),
    ("M3", "main_grid", "muon", 3e-3, r"Muon, $\eta=3\cdot10^{-3}$", "#f0a37f", (0, (4, 2)), "s"),
]
STY = {k: dict(grid=g, opt=o, lr=lr, label=lab, color=c, ls=ls, marker=m) for k, g, o, lr, lab, c, ls, m in SERIES}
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
    rows = []
    for path in glob.glob(os.path.join(root, "*", "*", "summary.json")):
        if path.split(os.sep)[-3].startswith("v2_"):  # second round: analysis/report_v2.py
            continue
        with open(path) as f:
            s = json.load(f)
        s["grid"] = path.split(os.sep)[-3]
        s["run_dir"] = os.path.dirname(path)
        rows.append(s)
    if not rows:
        raise SystemExit(f"no runs found under {root}")
    df = pd.DataFrame(rows).rename(columns={"dimension": "d", "sequence_length": "T"})
    df["pl"] = df[f"plateau_steps@{THR}"]
    df["un"] = df[f"plateau_update_norm@{THR}"]
    df["ok"] = np.isfinite(df["pl"])
    return df


def series(df, key):
    s = STY[key]
    return df[(df.grid == s["grid"]) & (df.opt == s["opt"]) & np.isclose(df.lr, s["lr"]) & (df.muon_groups == "all")]


def cells(sub, col="pl"):
    """One row per (d, T): mean and s.e.m. over seeds if every seed emerged, else censored."""
    out = []
    for (d, T), g in sub.groupby(["d", "T"]):
        v = g[col].values
        n, n_ok = len(v), int(np.isfinite(g["pl"]).sum())
        complete = n_ok == n
        mean = float(np.mean(v)) if complete else np.nan
        sem = float(np.std(v, ddof=1) / math.sqrt(n)) if complete and n > 1 else np.nan
        out.append(dict(d=d, T=T, n=n, n_ok=n_ok, complete=complete, mean=mean, sem=sem, values=np.sort(v)))
    return pd.DataFrame(out).set_index(["d", "T"]).sort_index()


def fit_power_law(d, T, y):
    X = np.column_stack([np.ones(len(d)), np.log(d), np.log(T)])
    ly = np.log(y)
    coef, *_ = np.linalg.lstsq(X, ly, rcond=None)
    pred = X @ coef
    r2 = 1 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
    return coef, r2


def fit_series(sub, col="pl", n_boot=5000, seed=0):
    """Least squares of log(mean plateau) on log d and log T over complete cells.
    95% interval: seeds are resampled with replacement inside every cell (percentile bootstrap)."""
    c = cells(sub, col)
    c = c[c.complete]
    d = np.array([i[0] for i in c.index], float)
    T = np.array([i[1] for i in c.index], float)
    coef, r2 = fit_power_law(d, T, c["mean"].values)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        y = np.array([rng.choice(v, size=len(v), replace=True).mean() for v in c["values"]])
        boots.append(fit_power_law(d, T, y)[0])
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return dict(c=math.exp(coef[0]), a=coef[1], b=coef[2], a_ci=(lo[1], hi[1]), b_ci=(lo[2], hi[2]), r2=r2,
                n_cells=len(c), cells=list(c.index))


def fmt_int(x):
    return f"{x:,.0f}".replace(",", "{,}")


# ----------------------------------------------------------------------------- figures
def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def line_handles(keys):
    return [plt.Line2D([], [], color=STY[k]["color"], ls=STY[k]["ls"], marker=STY[k]["marker"], ms=3.5,
                       label=STY[k]["label"]) for k in keys]


def fig_curves(df, out, cells_to_show=((16, 64), (64, 128), (128, 128))):
    fig, axes = plt.subplots(1, len(cells_to_show), figsize=(5.5, 1.6), sharey=True)
    for ax, (d, T) in zip(axes, cells_to_show):
        for key in ("A3", "M1"):
            sub = series(df, key)
            for _, r in sub[(sub.d == d) & (sub["T"] == T)].iterrows():
                m = pd.read_csv(os.path.join(r.run_dir, "metrics.csv"))
                ax.plot(m["step"], m["eval_loss_ID"], color=STY[key]["color"], ls=STY[key]["ls"], lw=1.0, alpha=0.9)
        ax.axhline(float(THR), color=MUTED, lw=0.6, ls=(0, (1, 2)))
        ax.set_yscale("log")
        ax.set_ylim(5e-4, 3)
        ax.set_title(f"$d={d}$, $T={T}$")
        ax.set_xlabel("training step")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 3))
        ax.xaxis.get_offset_text().set_fontsize(6)
    axes[0].set_ylabel("validation loss")
    axes[0].annotate("threshold 0.1", xy=(1, float(THR)), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                     textcoords="offset points", ha="right", fontsize=6, color=MUTED)
    fig.legend(handles=line_handles(["A3", "M1"]), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    save(fig, out, "fig_curves")


def fig_trainval(df, out, d=64, T=128, seed=0):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    for ax, key in zip(axes, ("A3", "M1")):
        sub = series(df, key)
        r = sub[(sub.d == d) & (sub["T"] == T) & (sub.seed == seed)].iloc[0]
        m = pd.read_csv(os.path.join(r.run_dir, "metrics.csv"))
        ax.plot(m["step"], m["eval_loss_ID"], color=STY[key]["color"], lw=1.8)
        ax.plot(m["step"], m["train_loss"], color="#222222", lw=0.5, alpha=0.85)
        ax.axhline(float(THR), color=MUTED, lw=0.6, ls=(0, (1, 2)))
        ax.set_yscale("log")
        ax.set_title(STY[key]["label"] + f", $d={d}$, $T={T}$, seed {seed}")
        ax.set_xlabel("training step")
    axes[0].set_ylabel("loss")
    h = [plt.Line2D([], [], color=MUTED, lw=1.8, label="validation loss (2048 held-out sequences; coloured line)"),
         plt.Line2D([], [], color="#222222", lw=0.5, label="training loss (current batch of 32)")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, out, "fig_trainval")


def fig_scaling(df, out):
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.7), sharey=True)
    for ax, d in zip(axes, DS):
        for key in ("A1", "A3", "M1", "M3"):
            c = cells(series(df, key))
            sty = STY[key]
            xs, ys, es = [], [], []
            for T in TS:
                row = c.loc[(d, T)]
                if row.complete:
                    xs.append(T), ys.append(row["mean"]), es.append(row["sem"])
                else:  # censored: open marker at the cap, shifted sideways so that several stay visible
                    shift = {"A1": 0.84, "A3": 0.94, "M1": 1.06, "M3": 1.19}[key]
                    ax.plot([T * shift], [CAP], marker=sty["marker"], ms=3.6, mfc="white", mec=sty["color"], mew=0.9,
                            ls="none", zorder=3, clip_on=False)
            ax.errorbar(xs, ys, yerr=es, color=sty["color"], ls=sty["ls"], marker=sty["marker"], ms=3, capsize=1.5,
                        elinewidth=0.7, lw=1.0)
        ax.axhline(CAP, color=MUTED, lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(TS, [str(t) for t in TS])
        ax.minorticks_off()
        ax.set_title(f"$d={d}$")
        ax.set_xlabel("sequence length $T$")
    axes[0].set_ylabel("plateau length (steps)")
    axes[0].annotate("50k cap", xy=(0, CAP), xycoords=("axes fraction", "data"), xytext=(2, -7),
                     textcoords="offset points", fontsize=6, color=MUTED)
    fig.legend(handles=line_handles(["A1", "A3", "M1", "M3"]), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.14),
               columnspacing=1.0, handlelength=2.0, fontsize=6.5)
    save(fig, out, "fig_scaling")


def ratio_table(df, col):
    a, m = cells(series(df, "A3"), col), cells(series(df, "M1"), col)
    R = pd.DataFrame(index=DS, columns=TS, dtype=float)
    note = pd.DataFrame("", index=DS, columns=TS)
    for d in DS:
        for T in TS:
            ra, rm = a.loc[(d, T)], m.loc[(d, T)]
            if ra.complete and rm.complete:
                R.loc[d, T] = ra["mean"] / rm["mean"]
            else:
                note.loc[d, T] = f"A {ra.n_ok}/{ra.n}\nM {rm.n_ok}/{rm.n}"  # seeds that reached 0.1
    return R, note


def best_of_two(df):
    """Per optimizer and cell: the learning rate with the shortest mean plateau among complete cells."""
    res = {}
    for name, keys in (("adam", ("A1", "A3")), ("muon", ("M1", "M3"))):
        cs = {k: cells(series(df, k)) for k in keys}
        for d in DS:
            for T in TS:
                cand = [(cs[k].loc[(d, T)]["mean"], k) for k in keys if cs[k].loc[(d, T)].complete]
                res[(name, d, T)] = min(cand) if cand else (np.nan, None)
    R = pd.DataFrame(index=DS, columns=TS, dtype=float)
    note = pd.DataFrame("", index=DS, columns=TS)
    for d in DS:
        for T in TS:
            (ya, ka), (ym, km) = res[("adam", d, T)], res[("muon", d, T)]
            if ka and km:
                R.loc[d, T] = ya / ym
            else:
                note.loc[d, T] = "\n".join(n for n, k in (("no\nAdam", ka), ("no\nMuon", km)) if not k)
    return R, note, res


def fig_ratio(df, out):
    panels = [("(a) steps", *ratio_table(df, "pl")), ("(b) update norm", *ratio_table(df, "un"))]
    Rb, nb, _ = best_of_two(df)
    panels.append(("(c) best of two rates", Rb, nb))
    lim = 3.5
    cmap = LinearSegmentedColormap.from_list("adam_muon", ["#1c5cab", "#f2f1ee", "#d95926"])
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.6), sharey=True)
    for ax, (title, R, note) in zip(axes, panels):
        im = ax.imshow(R.values[::-1].astype(float), cmap=cmap, norm=LogNorm(vmin=1 / lim, vmax=lim), aspect="auto")
        ax.set_xticks(range(4), TS)
        ax.set_yticks(range(4), DS[::-1])
        ax.grid(False)
        ax.set_title(title)
        ax.set_xlabel("sequence length $T$")
        for i, d in enumerate(DS[::-1]):
            for j, T in enumerate(TS):
                v = R.loc[d, T]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=INK)
                else:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="white", ec=GRIDC, hatch="////", lw=0))
                    ax.text(j, i, note.loc[d, T], ha="center", va="center", fontsize=5.5, color=INK,
                            bbox=dict(fc="white", ec="none", pad=0.6))
    axes[0].set_ylabel("input dimension $d$")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.015, ticks=[1 / 3, 1 / 2, 1, 2, 3])
    cb.ax.set_yticklabels(["1/3", "1/2", "1", "2", "3"])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    cb.set_label("Adam / Muon", fontsize=7)
    save(fig, out, "fig_ratio")


def fig_lr_sweep(df, out):
    sw = df[df.grid == "lr_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    for ax, (d, T) in zip(axes, [(32, 64), (64, 128)]):
        for opt, key in (("adamw", "A3"), ("muon", "M1")):
            sty = STY[key]
            s = sw[(sw.opt == opt) & (sw.d == d) & (sw["T"] == T)]
            lrs, means = [], []
            for lr, g in s.groupby("lr"):
                ok = g[g.ok]
                ax.plot([lr] * len(ok), ok.pl, marker=sty["marker"], ms=2.8, ls="none", color=sty["color"], alpha=0.55)
                bad = g[~g.ok]
                ax.plot([lr] * len(bad), [CAP] * len(bad), marker="x", ms=5, mew=1.2, ls="none", color=sty["color"],
                        clip_on=False, zorder=3)
                if len(bad) == 0:
                    lrs.append(lr), means.append(ok.pl.mean())
            ax.plot(lrs, means, color=sty["color"], ls=sty["ls"], lw=1.1)
        ax.axhline(CAP, color=MUTED, lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"$d={d}$, $T={T}$")
        ax.set_xlabel(r"learning rate $\eta$")
    axes[0].set_ylabel("plateau length (steps)")
    h = [plt.Line2D([], [], color=STY["A3"]["color"], marker="o", ms=3.5, label="Adam"),
         plt.Line2D([], [], color=STY["M1"]["color"], marker="s", ms=3.5, label="Muon"),
         plt.Line2D([], [], color=MUTED, marker="x", ms=5, ls="none", label="seed did not reach 0.1 in 50k steps")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    save(fig, out, "fig_lr_sweep")


# ----------------------------------------------------------------------------- tables
def cell_str(row):
    if row.complete:
        return f"{fmt_int(row['mean'])} $\\pm$ {fmt_int(row['sem'])}"
    return f"$>$50k ({row.n_ok}/{row.n})"


def tab_cells(df, out):
    lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "Optimizer, $\\eta$ & $d$ & $T=32$ & $T=64$ & $T=128$ & $T=256$ \\\\", "\\midrule"]
    names = {"A1": "Adam, $10^{-4}$", "A3": "Adam, $3\\cdot10^{-4}$", "M1": "Muon, $10^{-3}$", "M3": "Muon, $3\\cdot10^{-3}$"}
    for k in ("A1", "A3", "M1", "M3"):
        c = cells(series(df, k))
        for i, d in enumerate(DS):
            lines.append(" & ".join([names[k] if i == 0 else "", str(d)] + [cell_str(c.loc[(d, T)]) for T in TS]) + " \\\\")
        lines.append("\\midrule" if k != "M3" else "\\bottomrule")
    lines.append("\\end{tabular}")
    open(os.path.join(out, "tab_cells.tex"), "w").write("\n".join(lines) + "\n")


def tab_fits(df, out, log):
    names = {"A1": "Adam, $\\eta=10^{-4}$", "A3": "Adam, $\\eta=3\\cdot10^{-4}$", "M1": "Muon, $\\eta=10^{-3}$",
             "M3": "Muon, $\\eta=3\\cdot10^{-3}$"}
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Setting & cells & $c$ & $a$ (95\\% CI) & $b$ (95\\% CI) & $R^2$ \\\\", "\\midrule",
             "Zucchet et al.~\\cite{zucchet2025sparse}, Adam $10^{-4}$ & -- & 0.76 & 1.29 & 0.80 & 0.995 \\\\", "\\midrule"]
    for k in ("A1", "A3", "M1", "M3"):
        f = fit_series(series(df, k))
        log(f"fit {k}: c={f['c']:.3g} a={f['a']:.3f} [{f['a_ci'][0]:.3f},{f['a_ci'][1]:.3f}] b={f['b']:.3f} "
            f"[{f['b_ci'][0]:.3f},{f['b_ci'][1]:.3f}] R2={f['r2']:.4f} cells={f['n_cells']}")
        cstr = f"{f['c']:.2f}" if f["c"] >= 0.1 else f"{f['c']:.3f}"
        lines.append(f"{names[k]} & {f['n_cells']}/16 & {cstr} & {f['a']:.2f} [{f['a_ci'][0]:.2f}, {f['a_ci'][1]:.2f}] & "
                     f"{f['b']:.2f} [{f['b_ci'][0]:.2f}, {f['b_ci'][1]:.2f}] & {f['r2']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tab_fits.tex"), "w").write("\n".join(lines) + "\n")


def tab_sweep(df, out):
    sw = df[df.grid == "lr_sweep"]
    lines = ["\\begin{tabular}{llrr}", "\\toprule", "Optimizer & $\\eta$ & $(d,T)=(32,64)$ & $(d,T)=(64,128)$ \\\\", "\\midrule"]
    for opt, name in (("adamw", "Adam"), ("muon", "Muon")):
        for i, lr in enumerate(sorted(sw[sw.opt == opt].lr.unique())):
            mant, expo = f"{lr:.0e}".split("e")
            row = [name if i == 0 else "", (f"${mant}\\cdot" if mant != "1" else "$") + f"10^{{{int(expo)}}}$"]
            for d, T in ((32, 64), (64, 128)):
                g = sw[(sw.opt == opt) & np.isclose(sw.lr, lr) & (sw.d == d) & (sw["T"] == T)]
                row.append(fmt_int(g.pl.mean()) if g.ok.all() else f"$>$50k ({int(g.ok.sum())}/{len(g)})")
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\midrule" if opt == "adamw" else "\\bottomrule")
    lines.append("\\end{tabular}")
    open(os.path.join(out, "tab_sweep.tex"), "w").write("\n".join(lines) + "\n")


def tab_controls(df, out, log):
    ct = df[df.grid == "controls_tuned"]
    a3 = series(df, "A3")
    rows = [("Adam on all weights ($\\eta=3\\cdot10^{-4}$)", a3)]
    for g, name in (("attention", "Muon on attention matrices only"), ("mlp", "Muon on MLP matrices only"),
                    ("all", "Muon on attention and MLP matrices")):
        rows.append((name, ct[ct.muon_groups == g]))
    lines = ["\\begin{tabular}{lrr}", "\\toprule", "Configuration & steps & update norm \\\\", "\\midrule"]
    for name, sub in rows:
        s = sub[(sub.d == 64) & (sub["T"] == 128)]
        sem = lambda v: v.std(ddof=1) / math.sqrt(len(v))
        lines.append(f"{name} & {fmt_int(s.pl.mean())} $\\pm$ {fmt_int(sem(s.pl))} & {s.un.mean():.0f} $\\pm$ {sem(s.un):.0f} \\\\")
        log(f"controls (64,128) {name}: steps {s.pl.mean():.1f} sem {sem(s.pl):.1f}; un {s.un.mean():.1f} sem {sem(s.un):.1f}; n={len(s)}")
        big = sub[(sub.d == 128) & (sub["T"] == 256)]
        log(f"   (128,256): emerged {int(big.ok.sum())}/{len(big)}")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tab_controls.tex"), "w").write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- numbers quoted in the text
def numbers(df, out):
    buf = []
    log = lambda s: (buf.append(s), print(s))
    log(f"runs: {df.groupby('grid').size().to_dict()}, total {len(df)}")
    log(f"GPU-hours (sum of run wall-clock time): {df.elapsed_sec.sum() / 3600:.1f}")
    for k in ("A1", "A3", "M1", "M3"):
        s = series(df, k)
        c = cells(s)
        log(f"{k}: runs {len(s)}, censored runs {int((~s.ok).sum())}, complete cells {int(c.complete.sum())}/16, "
            f"incomplete cells {[(d, T, int(r.n_ok)) for (d, T), r in c[~c.complete].iterrows()]}")
    for col, name in (("pl", "steps"), ("un", "update norm")):
        R, _ = ratio_table(df, col)
        log(f"ratio Adam3e-4 / Muon1e-3 in {name}:\n{R.round(2).to_string()}")
        v = R.values.astype(float)
        log(f"   cells compared {int(np.isfinite(v).sum())}, Muon faster in {int((v > 1).sum())}, range {np.nanmin(v):.2f}-{np.nanmax(v):.2f}")
    Rb, nb, res = best_of_two(df)
    v = Rb.values.astype(float)
    log(f"best-of-two ratio:\n{Rb.round(2).to_string()}\n   compared {int(np.isfinite(v).sum())}, Muon faster in {int((v > 1).sum())}")
    log("best-of-two choices: " + str({f"{n},{d},{T}": k for (n, d, T), (y, k) in res.items()}))
    # reproduction: our Adam 1e-4 against the law of Zucchet et al.
    c = cells(series(df, "A1"))
    c = c[c.complete]
    pred = np.array([0.76 * d ** 1.29 * T ** 0.80 for d, T in c.index])
    rel = c["mean"].values / pred
    log(f"A1 measured / law of Zucchet: min {rel.min():.2f} max {rel.max():.2f} median {np.median(rel):.2f}; "
        f"law at (128,256) = {0.76 * 128 ** 1.29 * 256 ** 0.80:.0f}")
    for k in ("A1", "A3", "M1", "M3"):
        s = series(df, k)
        c = cells(s)
        f = fit_series(s, n_boot=10)
        for (d, T), r in c[~c.complete].iterrows():
            law = f["c"] * d ** f["a"] * T ** f["b"]
            vals = s[(s.d == d) & (s["T"] == T)].sort_values("seed")
            log(f"{k} incomplete cell ({d},{T}): per-seed plateau {[round(v) if np.isfinite(v) else '>50k' for v in vals.pl]}, "
                f"step at loss 0.4: {[round(v) if np.isfinite(v) else '>50k' for v in vals['plateau_steps@0.4']]}, own power law predicts {law:.0f}")
    # jumps between neighbouring cells (factor when T doubles)
    for k in ("A1", "A3", "M1", "M3"):
        c = cells(series(df, k))
        jumps = [(d, T, round(c.loc[(d, 2 * T)]["mean"] / c.loc[(d, T)]["mean"], 1)) for d in DS for T in TS[:-1]
                 if c.loc[(d, T)].complete and c.loc[(d, 2 * T)].complete]
        log(f"{k}: factor when T doubles (d, T, factor): {jumps}")
    # initial condition is shared between optimizers for a given seed and cell
    a, m = series(df, "A3"), series(df, "M1")
    same = 0
    for _, r in a.iterrows():
        q = m[(m.d == r.d) & (m["T"] == r["T"]) & (m.seed == r.seed)].iloc[0]
        la = pd.read_csv(os.path.join(r.run_dir, "metrics.csv")).iloc[0]
        lm = pd.read_csv(os.path.join(q.run_dir, "metrics.csv")).iloc[0]
        same += int(abs(la.eval_loss_ID - lm.eval_loss_ID) < 1e-9 and abs(la.train_loss - lm.train_loss) < 1e-9)
    log(f"pairs (Adam, Muon) with identical step-0 validation and training loss: {same}/{len(a)}")
    a1, a3 = cells(series(df, "A1")), cells(series(df, "A3"))
    q = [a1.loc[i]["mean"] / a3.loc[i]["mean"] for i in a3[a3.complete].index if a1.loc[i].complete]
    log(f"plateau(Adam 1e-4) / plateau(Adam 3e-4) over cells complete for both: min {min(q):.2f} max {max(q):.2f}")
    # local exponents in the region where both tuned settings are complete and well below the cap
    for k in ("A3", "M1"):
        c = cells(series(df, k))
        b = [math.log(c.loc[(d, 256)]["mean"] / c.loc[(d, 32)]["mean"]) / math.log(8) for d in (16, 32)]
        a = [math.log(c.loc[(128, T)]["mean"] / c.loc[(16, T)]["mean"]) / math.log(8) for T in (32, 64)]
        log(f"{k}: slope in T at d=16,32: {np.round(b, 2)}; slope in d at T=32,64: {np.round(a, 2)}")
    # loss reached at the end of each emerged run (training stops at twice the emergence step)
    for k in ("A1", "A3", "M1", "M3"):
        s = series(df, k)
        s = s[s.ok]
        log(f"{k}: median final validation loss by d: " + str({d: float(f'{g.final_eval_loss_ID.median():.2g}') for d, g in s.groupby('d')}))
    # largest loss spikes on the plateau (instability check)
    for k in ("A1", "A3", "M1", "M3"):
        s = series(df, k)
        log(f"{k}: runs flagged with a loss jump (>20% + 0.05 between evaluations): {int(s.exploded.sum())}/{len(s)}")
    rel = []
    for k in ("A1", "A3", "M1", "M3"):
        c = cells(series(df, k))
        c = c[c.complete]
        rel += list(c["sem"] / c["mean"])
    log(f"s.e.m. / mean over complete cells: median {np.median(rel):.3f}, max {np.max(rel):.3f}")
    t = df[df.grid == "timing"] if "timing" in set(df.grid) else None
    if t is not None and len(t):
        log("timing runs (alone on one GPU), s/step: " + str({r.opt: round(r.elapsed_sec / r.final_step, 4) for _, r in t.iterrows()}))
    log(f"parameters: {sorted(df.n_params.unique())}")
    tab_fits(df, out, log)
    tab_controls(df, out, log)
    open(os.path.join(out, "numbers.txt"), "w").write("\n".join(buf) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report_assets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = load_runs(args.results)
    numbers(df, args.out)
    tab_cells(df, args.out)
    tab_sweep(df, args.out)
    fig_curves(df, args.out)
    fig_trainval(df, args.out)
    fig_scaling(df, args.out)
    fig_ratio(df, args.out)
    fig_lr_sweep(df, args.out)
    if os.path.isdir(os.path.join(args.results, "v2_final")):
        import report_v2  # same folder as this file

        report_v2.main(args.results, args.out)
    else:
        print(f"no second-round runs ({args.results}/v2_final) found: skipped the second-round figures and tables")


if __name__ == "__main__":
    main()
