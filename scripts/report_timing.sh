#!/usr/bin/env bash
# Prints seconds per step for the timing runs (grids/timing.yaml) and projects the cost of the
# whole plan at a given price per GPU-hour.   Usage: bash scripts/report_timing.sh [usd_per_hour]
PRICE=${1:-0.20}
python3 - "$PRICE" <<'EOF'
import glob, json, sys
price = float(sys.argv[1])
rows = []
for p in glob.glob("out/timing/*/summary.json"):
    s = json.load(open(p))
    rows.append((s["opt"], s["elapsed_sec"] / max(1, s["final_step"])))
if not rows:
    sys.exit("no timing runs found under out/timing/ (run grids/timing.yaml first)")
for opt, sps in sorted(rows):
    print(f"{opt:8s} {sps:.4f} s/step at d=128, T=256  ->  50k steps = {sps*50000/3600:.2f} h")
sps = max(s for _, s in rows)
# Rough plan: 40 sweep runs (avg 15k steps), 96 grid runs (avg 20k steps), 12 controls (avg 25k steps)
steps = 40 * 15000 + 96 * 20000 + 12 * 25000
hours = steps * sps / 3600
print(f"\nWorst-case optimizer, whole plan: {steps/1e6:.1f}M steps = {hours:.0f} GPU-hours "
      f"= {hours*1.5:.0f} with 50% margin = {hours*1.5*price:.0f} USD at {price} USD/h")
print("(assumes every step costs as much as the hardest setting; smaller d, T are faster)")
EOF
