"""Local logging: one metrics.csv per run plus a summary.json at the end.

Weights & Biases stays optional (run.wandb_writer=true); the analysis scripts read
only these files, so nobody needs a W&B account to run or analyze experiments.
"""
import csv
import json
import math
import os
import time


class MetricsLogger:
    def __init__(self, out_dir):
        self.path = os.path.join(out_dir, "metrics.csv")
        self.summary_path = os.path.join(out_dir, "summary.json")
        self.start = time.time()
        self._file = open(self.path, "a", newline="")
        self._writer = None
        self._fields = None

    def log(self, row):
        row = dict(row)
        row.setdefault("elapsed_sec", round(time.time() - self.start, 2))
        if self._writer is None:
            self._fields = list(row.keys())
            self._writer = csv.DictWriter(self._file, fieldnames=self._fields)
            if self._file.tell() == 0:
                self._writer.writeheader()
        self._writer.writerow({k: row.get(k, "") for k in self._fields})
        self._file.flush()

    def write_summary(self, summary):
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=float)

    def close(self):
        self._file.close()


def plateau_length(steps, losses, threshold):
    """First step at which the loss falls below `threshold`, linearly interpolated
    between evaluations (the rule used by Zucchet et al.). Returns inf if never."""
    for i in range(1, len(losses)):
        prev, cur = losses[i - 1], losses[i]
        if cur <= threshold < prev:
            frac = (prev - threshold) / (prev - cur)
            return steps[i - 1] + frac * (steps[i] - steps[i - 1])
        if cur <= threshold:
            return float(steps[i])
    if losses and losses[0] <= threshold:
        return float(steps[0])
    return math.inf
