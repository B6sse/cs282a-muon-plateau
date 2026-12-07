# Saved runs

One folder per experiment, one sub-folder per run (`summary.json`, `metrics.csv`, `config.yaml`).

Second round (rate chosen per task size; 1,039 runs). Selection seeds are 100-102, report seeds 0-4.

| Folder | Runs | What |
|---|---|---|
| `v2_select_adam` | 183 | learning-rate selection for Adam: 3 seeds per rate and task size |
| `v2_select_muon` | 201 | the same for Muon (other parameters: Adam at the rate selected for Adam) |
| `v2_select_split` | 144 | the same for Adam with two learning rates |
| `v2_final` | 160 | Adam and Muon at the rates first selected, 16 sizes, 5 seeds |
| `v2_final_extra` | 35 | next lower rate where a rate in `v2_final` did not hold: Muon 1e-2 at (16, 32), (16, 64), (16, 128), (32, 32), (32, 64); Adam 3e-4 at (64, 128), (128, 64) |
| `v2_final_split` | 80 | Adam with two learning rates at its selected rates, 16 sizes, 5 seeds |
| `v2_controls_extra` | 80 | Muon on every subset of query/key, value/output and MLP matrices at (32, 64) and (64, 128), 5 seeds |
| `v2_controls` | 80 | first run of that control, at rates at which not every arm finishes |
| `v2_batch` | 36 | batch size 32 / 128 / 512 at (64, 64) and (128, 128), 3 seeds |
| `v2_highrate` | 40 | Muon at 1e-3 to 3e-2 at (64, 128), other parameters at Muon's rate or at 3e-4, 5 seeds |
| `run_logs` | | console output of the three launches (`run_v2.log`, `run_split.log`, `run_extra.log`) |

The time estimates printed at the top of each stage in the logs assume another machine and do
not apply; the elapsed times in the logs are measured.

First round (one rate per optimizer; 264 runs):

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
