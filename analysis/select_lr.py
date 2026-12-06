#!/usr/bin/env python3
"""Choose one learning rate per task size (d, T) from the selection runs of the second round.

Usage:
    python analysis/select_lr.py out/v2_select_adam --opt adamw
    python analysis/select_lr.py out/v2_select_muon --opt muon
    python analysis/select_lr.py out/v2_select_split --opt adamw_split

The rule, fixed before the runs:
  1. A rate is eligible at a size if all its selection seeds reached loss 0.1 within the cap.
  2. Among the eligible rates, take the one with the shortest mean plateau.
  3. If no rate is eligible, take the rate with the most seeds that reached the threshold
     (ties: the shorter mean over those seeds) and mark the size "incomplete".
  4. If the chosen rate is the lowest or the highest rate tried at that size, mark it
     "edge-low" or "edge-high": the best rate may lie outside the range.
     `python scripts/make_grids_v2.py select --opt <opt> --extend` then writes a grid with the
     next rate for those sizes.

The result is stored in grids/v2_selected.json under the optimizer's name, together with the
plateau of every seed, so the choice can be checked later. The selection seeds are not used
for any reported result.
"""
import argparse
import glob
import json
import math
import os
import sys

THRESHOLD_KEY = "plateau_steps@0.1"


def load(root, opt):
    runs = {}
    for path in glob.glob(os.path.join(root, "*", "summary.json")):
        with open(path) as f:
            s = json.load(f)
        if s["opt"] != opt or str(s.get("muon_groups", "all")) != "all":
            continue
        cell = (int(s["dimension"]), int(s["sequence_length"]))
        runs.setdefault(cell, {}).setdefault(float(s["lr"]), []).append(
            {"seed": int(s["seed"]), "plateau": float(s[THRESHOLD_KEY]), "cap": int(s["max_iters"]),
             "adamw_lr": float(s.get("adamw_lr", s["lr"]))}
        )
    if not runs:
        sys.exit(f"no {opt} runs with summary.json under {root}")
    return runs


def choose(by_rate):
    """Apply the rule to one task size. by_rate: {lr: [run, ...]}. Returns (lr, status, table)."""
    n_seeds = max(len(v) for v in by_rate.values())
    table = {}
    for lr, runs in sorted(by_rate.items()):
        plateaus = [r["plateau"] for r in sorted(runs, key=lambda r: r["seed"])]
        finite = [p for p in plateaus if math.isfinite(p)]
        table[lr] = {
            "plateaus": plateaus,
            "emerged": len(finite),
            "seeds": len(plateaus),
            "mean_emerged": sum(finite) / len(finite) if finite else math.inf,
            "eligible": len(plateaus) == n_seeds and len(finite) == n_seeds,
        }
    eligible = [lr for lr, t in table.items() if t["eligible"]]
    if eligible:
        best = min(eligible, key=lambda lr: table[lr]["mean_emerged"])
        rates = sorted(table)
        status = "ok"
        if len(rates) > 1 and best == rates[0]:
            status = "edge-low"
        elif len(rates) > 1 and best == rates[-1]:
            status = "edge-high"
    else:
        best = min(table, key=lambda lr: (-table[lr]["emerged"], table[lr]["mean_emerged"]))
        status = "incomplete"
    return best, status, table, n_seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder with the selection runs, e.g. out/v2_select_adam")
    ap.add_argument("--opt", required=True, choices=["adamw", "muon", "adamw_split"])
    ap.add_argument("--out", default="grids/v2_selected.json")
    args = ap.parse_args()

    runs = load(args.root, args.opt)
    selected = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            selected = json.load(f)
    result = {}
    print(f"\n{args.opt}: mean plateau in steps per learning rate. '*' marks the selected rate, "
          f"'k/n' means only k of n seeds reached the threshold within the cap.\n")
    all_rates = sorted({lr for by_rate in runs.values() for lr in by_rate})
    print(f"{'(d, T)':>11} {'cap':>7} " + " ".join(f"{lr:>10g}" for lr in all_rates) + "   selected  status")
    for cell in sorted(runs):
        best, status, table, n_seeds = choose(runs[cell])
        cap = max(r["cap"] for rs in runs[cell].values() for r in rs)
        cells_txt = []
        for lr in all_rates:
            if lr not in table:
                cells_txt.append(f"{'':>10}")
                continue
            t = table[lr]
            txt = f"{t['mean_emerged']:.0f}" if t["eligible"] else f"{t['emerged']}/{t['seeds']}"
            if t["seeds"] < n_seeds:
                txt += "!"  # runs missing for this rate (failed or not finished)
            cells_txt.append(f"{txt + ('*' if lr == best else ''):>10}")
        print(f"{str(cell):>11} {cap:>7} " + " ".join(cells_txt) + f"   {best:<8g}  {status}")
        adamw_lrs = sorted({r["adamw_lr"] for rs in runs[cell].values() for r in rs})
        result[f"{cell[0]},{cell[1]}"] = {
            "lr": best,
            "status": status,
            "mean_plateau": table[best]["mean_emerged"],
            "cap": cap,
            "rates": {f"{lr:g}": t["plateaus"] for lr, t in table.items()},
        }
        if args.opt != "adamw":
            result[f"{cell[0]},{cell[1]}"]["adamw_lr"] = adamw_lrs[0] if len(adamw_lrs) == 1 else adamw_lrs
    selected[args.opt] = result
    with open(args.out, "w") as f:
        json.dump(selected, f, indent=1)
    counts = {}
    for r in result.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\n{len(result)} sizes: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + f". Written to {args.out}.")
    if any(s.startswith("edge") for s in counts):
        print(f"Some rates lie on the edge of the range: python scripts/make_grids_v2.py select --opt {args.opt} --extend")
    if "incomplete" in counts:
        print("At 'incomplete' sizes no rate got all seeds through within the cap. The final runs still use the "
              "listed rate with the full cap; report those sizes as not finished if they stay that way.")


if __name__ == "__main__":
    main()
