"""Checks the rule that picks one learning rate per task size (analysis/select_lr.py).

Run:  python -m pytest tests/test_select_lr.py -v
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))

from select_lr import choose  # noqa: E402


def runs(*plateaus):
    return [{"seed": i, "plateau": p, "cap": 10000, "adamw_lr": 1e-3} for i, p in enumerate(plateaus)]


def test_shortest_mean_among_rates_where_all_seeds_finished():
    lr, status, table, _ = choose({1e-4: runs(900, 1000, 1100), 3e-4: runs(400, 500, 600), 1e-3: runs(300, 310, math.inf)})
    assert lr == 3e-4 and status == "ok"       # 1e-3 is faster on two seeds but one never finished
    assert not table[1e-3]["eligible"]


def test_best_rate_on_the_edge_is_flagged():
    assert choose({1e-4: runs(900, 950), 3e-4: runs(500, 520), 1e-3: runs(200, 210)})[:2] == (1e-3, "edge-high")
    assert choose({1e-4: runs(200, 210), 3e-4: runs(500, 520), 1e-3: runs(900, 950)})[:2] == (1e-4, "edge-low")


def test_no_rate_finished_on_all_seeds():
    lr, status, _, _ = choose({1e-4: runs(math.inf, math.inf), 3e-4: runs(800, math.inf), 1e-3: runs(math.inf, math.inf)})
    assert lr == 3e-4 and status == "incomplete"


def test_rate_with_missing_runs_is_not_eligible():
    lr, status, table, _ = choose({3e-4: runs(500, 520, 540), 1e-3: runs(100, 110)})
    assert lr == 3e-4 and not table[1e-3]["eligible"]
