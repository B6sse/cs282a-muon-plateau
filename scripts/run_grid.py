#!/usr/bin/env python3
"""Run a grid of training jobs across one or more GPUs, without Weights & Biases.

Usage:
    python scripts/run_grid.py grids/lr_sweep.yaml --gpus 0,1 --per-gpu 2
    python scripts/run_grid.py grids/main_grid.yaml --dry-run      # just print the commands
    python scripts/run_grid.py grids/main_grid.yaml --gpus cpu     # CPU (Mac / laptop)

Grid file format (YAML):
    name: lr_sweep                  # results go to out/<name>/<hash>/, logs to out/<name>/logs/
    program: sl_lr_learning.py
    fixed:                          # Hydra overrides applied to every job
      dataset.dimension: 32
    grids:                          # list of sub-grids; each is a dict of lists (cartesian product)
      - training.opt: [adamw]
        training.lr: [3e-5, 1e-4]
      - training.opt: [muon]
        training.lr: [1e-3, 3e-3]

Finished jobs are recorded in out/<name>/done.txt and skipped on re-run, so you can
restart after an interruption. Each job's stdout/stderr goes to its own log file.
"""
import argparse
import hashlib
import itertools
import os
import subprocess
import sys
import threading
import time
from queue import Queue

import yaml


def expand(grid_file):
    with open(grid_file) as f:
        spec = yaml.safe_load(f)
    name = spec["name"]
    program = spec.get("program", "sl_lr_learning.py")
    fixed = spec.get("fixed", {}) or {}
    jobs = []
    for sub in spec.get("grids", [{}]):
        keys = list(sub.keys())
        for values in itertools.product(*[sub[k] for k in keys]):
            overrides = dict(fixed)
            overrides.update(dict(zip(keys, values)))
            overrides["run.exp_name"] = name
            overrides["run.start_from_scratch"] = "true"
            jobs.append(overrides)
    return name, program, jobs


def job_key(overrides):
    items = sorted((k, str(v)) for k, v in overrides.items())
    return hashlib.md5(repr(items).encode()).hexdigest()[:12]


def to_args(overrides):
    # YAML null must reach Hydra as "null" (Python would print it as "None")
    return [f"{k}={'null' if v is None else v}" for k, v in overrides.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids, or 'cpu'")
    ap.add_argument("--per-gpu", type=int, default=1, help="concurrent jobs per GPU")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    name, program, jobs = expand(args.grid)
    out_root = os.path.join("out", name)
    log_dir = os.path.join(out_root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    done_file = os.path.join(out_root, "done.txt")
    done = set()
    if os.path.exists(done_file):
        done = set(l.strip() for l in open(done_file) if l.strip())

    todo = [(job_key(j), j) for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs in grid, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if args.dry_run:
        for k, j in todo:
            print(k, "python", program, " ".join(to_args(j)))
        return

    gpus = [g.strip() for g in args.gpus.split(",")]
    slots = [(g, i) for g in gpus for i in range(args.per_gpu)]
    q = Queue()
    for item in todo:
        q.put(item)
    lock = threading.Lock()
    t0 = time.time()
    finished = [0]
    failed = [0]

    def worker(gpu):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu == "cpu" else gpu
        env["TQDM_DISABLE"] = "1"
        env["HYDRA_FULL_ERROR"] = "1"
        while True:
            try:
                key, job = q.get_nowait()
            except Exception:
                return
            cmd = [sys.executable, program] + to_args(job)
            log_path = os.path.join(log_dir, f"{key}.log")
            with open(log_path, "w") as log:
                log.write(" ".join(cmd) + "\n\n")
                log.flush()
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            with lock:
                finished[0] += 1
                status = "ok" if rc == 0 else f"FAILED rc={rc}"
                print(f"[{finished[0]}/{len(todo)}] {status} gpu={gpu} {key} "
                      f"({(time.time() - t0) / 60:.1f} min elapsed) -> {log_path}", flush=True)
                if rc == 0:
                    with open(done_file, "a") as f:
                        f.write(key + "\n")
                else:
                    failed[0] += 1
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g, _ in slots]
    for t in threads:
        t.start()
        time.sleep(2)  # stagger start-up
    for t in threads:
        t.join()
    print(f"All done in {(time.time() - t0) / 60:.1f} min. Results in {out_root}/")
    if failed[0]:
        # non-zero exit so that scripts/run_v2.sh stops instead of selecting rates from partial data
        sys.exit(f"{failed[0]} job(s) failed; see the logs above. Re-running the same command retries only those.")


if __name__ == "__main__":
    main()
