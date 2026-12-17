"""Run the baseline methods on a data set, one process per method.

Every method needs a different set of packages, so the scheduler starts one
process per method with the interpreter of that method's environment. A method
that exceeds the time limit is recorded as unfinished instead of being killed
silently, which is the same convention used for the CauScale runs.

Usage:
    python run_baselines.py --data data/ecoli70 --timeout 3600
    python run_baselines.py --data data/ecoli70 --methods lges,sdcd --timeout 900
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

from baselines.runners import ENVIRONMENTS


DEFAULT_METHODS = ["lges", "losam", "sdcd", "dicola", "hybrid"]
WORKER = os.path.join(ROOT, "baselines", "worker.py")


def graph_path(out_json: str) -> str:
    """Path of the estimated graph that belongs to a result file."""
    return os.path.splitext(out_json)[0] + "_graph.npy"


def is_reusable(path: str) -> bool:
    """Tell whether a stored result can be reused as it is.

    A result is only reusable when the estimated graph is on disk as well,
    because the probability section needs that graph with a common CPD fitter.
    A method that never finished has no graph and stays reusable, since there
    is nothing to recompute. A run that failed is not reusable, because a
    crash is a defect rather than a result.
    """
    record = read_json(path)
    if not record:
        return False
    if record.get("status") == "unfinished":
        return True
    if record.get("status") in ("failed", "error"):
        return False
    return os.path.exists(graph_path(path))


def read_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_one(method: str, data_dir: str, out_dir: str, timeout: int,
            force: bool = False, seed: int = 0) -> dict:
    """Run a single method in its own environment and return the record.

    The seed goes into the file name, so the repetitions of one method sit side
    by side and the summary can pick them up. A result that is already on disk
    is reused, so an interrupted batch can be continued. Set force to
    recompute it. A result whose estimated graph is missing is recomputed even
    without force, because the probability section needs that graph.
    """
    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if seed == 0 else f"_seed{seed}"
    out_json = os.path.join(out_dir, f"{method}{suffix}.json")
    if not force and os.path.exists(out_json) and is_reusable(out_json):
        record = read_json(out_json)
        print(f"[{method}] seed={seed} 已有结果，跳过（{record.get('runtime', 0):.1f}s，"
              f"f1={record.get('f1')}）", flush=True)
        return record
    if not force and os.path.exists(out_json):
        print(f"[{method}] seed={seed} 旧结果缺估计图，需要重跑", flush=True)

    python = ENVIRONMENTS[method]
    cmd = [python, WORKER, data_dir, method, out_json, str(seed)]
    print(f"[{method}] seed={seed} start", flush=True)
    start = time.time()
    stdout_tmp = out_json + ".stdout.tmp"
    stderr_tmp = out_json + ".stderr.tmp"
    try:
        # Redirect to files instead of pipes and kill the full process tree on
        # timeout so multi-process baselines (e.g. LoSAM multiprocessing/joblib)
        # cannot hold pipes open and deadlock past the timeout on Windows.
        with open(stdout_tmp, "w", encoding="utf-8", errors="replace") as f_out, \
             open(stderr_tmp, "w", encoding="utf-8", errors="replace") as f_err:
            proc = subprocess.Popen(cmd, stdout=f_out, stderr=f_err)
            try:
                proc.wait(timeout=timeout)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                else:
                    proc.kill()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise
        elapsed = time.time() - start
        if returncode != 0:
            # A worker that dies leaves the old result file in place, which
            # would look like a finished run. Remove it so that the next
            # attempt does not skip the method.
            if os.path.exists(out_json):
                os.remove(out_json)
            err_text = ""
            if os.path.exists(stderr_tmp):
                with open(stderr_tmp, encoding="utf-8", errors="replace") as f_err:
                    err_text = f_err.read()
            record = {"method": method, "seed": seed, "status": "failed",
                      "runtime": elapsed, "error": err_text[-800:]}
        else:
            record = json.load(open(out_json, encoding="utf-8"))
            record["status"] = "ok"
            print(f"[{method}] seed={seed} done in {record['runtime']:.1f}s "
                  f"f1={record.get('f1')}", flush=True)
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        record = {"method": method, "seed": seed, "status": "unfinished",
                  "runtime": elapsed, "timeout_sec": timeout}
        print(f"[{method}] seed={seed} unfinished after {elapsed:.0f}s", flush=True)
    except Exception as exc:  # pragma: no cover - defensive
        record = {"method": method, "seed": seed, "status": "error",
                  "runtime": time.time() - start,
                  "error": f"{type(exc).__name__}: {exc}"}
        print(f"[{method}] seed={seed} error: {exc}", flush=True)
    finally:
        for tmp_path in (stdout_tmp, stderr_tmp):
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="data set directory")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--timeout", type=int, default=3600,
                        help="time limit per method in seconds")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--force", action="store_true",
                        help="recompute the methods whose result is already on disk")
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data)
    if not os.path.isdir(data_dir):
        raise SystemExit(f"data directory not found: {data_dir}")

    name = os.path.basename(data_dir)
    out_dir = args.out or os.path.join(ROOT, "results", "baselines", name)
    os.makedirs(out_dir, exist_ok=True)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    records = []
    for method in methods:
        records.append(run_one(method, data_dir, out_dir, args.timeout, args.force))

    print()
    print("=" * 66)
    print(f"{'method':<12}{'status':<12}{'runtime(s)':>12}{'SHD':>10}{'F1':>9}")
    for r in records:
        print(f"{r['method']:<12}{r['status']:<12}{r.get('runtime', 0):>12.1f}"
              f"{r.get('shd', float('nan')):>10.0f}{r.get('f1', float('nan')):>9.4f}")

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\nresults written to {out_dir}")


if __name__ == "__main__":
    main()
