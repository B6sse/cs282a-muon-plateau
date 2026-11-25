# Saved runs

One folder per experiment, one sub-folder per run (`summary.json`, `metrics.csv`, `config.yaml`).

| Folder | Runs | What |
|---|---|---|
| `lr_sweep` | 40 | E1: 5 learning rates per optimizer at (d, T) = (32, 64) and (64, 128), 2 seeds |
| `main_grid` | 96 | E2, first run: Adam 1e-4 (setting of Zucchet et al.) and Muon 3e-3 (untuned), 16 cells, 3 seeds |
| `main_tuned` | 96 | E2, tuned rates: Adam 3e-4 and Muon 1e-3, 16 cells, 3 seeds |
| `controls_tuned` | 18 | E3 (ii): Muon 1e-3 on attention only / MLP only / both, Adam 3e-4 on the rest |
| `controls` | 12 | first run of E3 (ii) at 3e-3; discarded, see the report's appendix |
| `timing` | 2 | 1000-step timing runs |

Regenerate every figure and table of the report:

    python analysis/make_report.py --results results --out report_assets
