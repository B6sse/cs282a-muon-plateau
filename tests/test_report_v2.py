"""Checks the parts of analysis/report_v2.py that decide which numbers are reported.

Run:  python -m pytest tests/test_report_v2.py -v
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))

from report_v2 import choose, fit_power_law, fmt_rate  # noqa: E402


def row(n_ok, n_stay, mean, n=3):
    """One learning rate at one task size: n selection seeds, n_ok emerged, n_stay stay below 0.1."""
    return dict(n=n, n_ok=n_ok, n_stay=n_stay, mean=mean)


ROWS = {
    1e-3: row(3, 3, 500.0),
    1e-2: row(3, 3, 200.0),
    3e-2: row(3, 1, 150.0),          # fastest, but the loss rises again in two seeds
    1e-1: row(1, 0, float("nan")),   # two seeds never leave the plateau
}


def test_first_rule_takes_the_fastest_rate_at_which_all_seeds_emerged():
    assert choose(ROWS, "n_ok") == 3e-2


def test_stable_rule_skips_rates_at_which_the_loss_rises_again():
    assert choose(ROWS, "n_stay") == 1e-2


def test_no_rate_is_chosen_if_none_qualifies():
    assert choose({1e-3: row(2, 2, float("nan"))}, "n_ok") is None


def test_rate_with_missing_runs_is_not_eligible():
    rows = {1e-3: row(3, 3, 500.0), 1e-2: row(2, 2, 100.0, n=2)}
    assert choose(rows, "n_stay") == 1e-3


def test_fit_recovers_an_exact_power_law():
    keys = [(d, T) for d in (16, 32, 64, 128) for T in (32, 64, 128, 256)]
    coef, r2 = fit_power_law(keys, [0.5 * d ** 1.3 * T ** 0.8 for d, T in keys])
    assert abs(math.exp(coef[0]) - 0.5) < 1e-9
    assert abs(coef[1] - 1.3) < 1e-9
    assert abs(coef[2] - 0.8) < 1e-9
    assert r2 > 1 - 1e-12


def test_rate_format():
    assert fmt_rate(1e-3) == "$10^{-3}$"
    assert fmt_rate(3e-5) == "$3\\cdot10^{-5}$"
    assert fmt_rate(0.03) == "$3\\cdot10^{-2}$"
