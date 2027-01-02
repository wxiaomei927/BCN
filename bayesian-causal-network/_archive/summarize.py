"""Summarise the baseline and BCN results into the tables of the experiment section.

The layout follows the reference paper: the comparison table has one row per
method and one column group per data set, the cells carry the mean and the
standard deviation over the repetitions, and a method that did not finish is
reported as such instead of being left blank.

Usage:
    python summarize.py --data ecoli70 light_tunnel causcale_nl_1 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import statistics as st
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
RESULTS = os.path.join(ROOT, "results")

METHOD_ORDER = ["lges", "causcale", "sdcd", "dicola", "hybrid"]
METHOD_NAMES = {
    "lges": "LGES",
    "causcale": "CauScale",
    "sdcd": "SDCD",
    "dicola": "DiCoLa",
    "hybrid": "Hybrid TD",
    "bcn": "BCN",
}
METRICS = [("f1", "F1"), ("prec", "Prec"), ("rec", "Rec"),
           ("shd_skel", "SHD-skel"), ("shd", "SHD"), ("dir_err", "DirErr"),
           ("runtime", "Time(s)")]

# The three error kinds the loss analysis of Eq.14 is assigned to. They are
# only available for runs made after the breakdown was added, so they are
# shown on request rather than by default.
BREAKDOWN = [("missing", "Miss"), ("extra", "Extra"), ("reversed", "Rev")]


def read_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect(data: str, all_runs: bool = False) -> Dict[str, List[dict]]:
    """Gather the result of every method for one data set.

    Every method is run with several seeds, and the files of one method sit
    side by side in the result directory: sdcd.json for the first seed and
    sdcd_seed1.json, sdcd_seed2.json and so on for the others. All of them
    are collected, so that the caller can average over the seeds.
    """
    out: Dict[str, List[dict]] = {}

    base_dir = os.path.join(RESULTS, "baselines", data)
    files = []
    if os.path.isdir(base_dir):
        if all_runs:
            for root, _, names in os.walk(base_dir):
                for name in names:
                    if name.endswith(".json") and name != "summary.json":
                        files.append(os.path.join(root, name))
        else:
            for name in sorted(os.listdir(base_dir)):
                if name.endswith(".json") and name != "summary.json":
                    files.append(os.path.join(base_dir, name))

    for path in sorted(files):
        rec = read_json(path)
        if rec and rec.get("method"):
            out.setdefault(rec["method"], []).append(rec)

    bcn_dir = os.path.join(RESULTS, "bcn", data)
    bcn = []
    if os.path.isdir(bcn_dir):
        for name in sorted(os.listdir(bcn_dir)):
            if not name.startswith("seed") or not name.endswith(".json"):
                continue
            rec = read_json(os.path.join(bcn_dir, name))
            if rec:
                rec.setdefault("method", "bcn")
                bcn.append(rec)
    if bcn:
        out["bcn"] = bcn

    return out


def cell(records: List[dict], metric: str) -> str:
    """Format one cell as mean and standard deviation, or the failure note."""
    if not records or records[0].get("status") == "unfinished":
        return "未完成"
    values = [r.get(metric) for r in records if r.get(metric) is not None]
    if not values:
        return "—"
    if len(values) == 1:
        value = values[0]
        return f"{value:.4f}".rstrip("0").rstrip(".") if isinstance(value, float) \
            else str(value)
    mean = st.mean(values)
    sd = st.stdev(values)
    if metric == "runtime":
        return f"{mean:.1f}±{sd:.1f}"
    return f"{mean:.4f}±{sd:.4f}"


def print_table(data: str, collected: Dict[str, List[dict]],
                breakdown: bool = False) -> None:
    methods = [m for m in METHOD_ORDER if m in collected]
    if "bcn" in collected:
        methods.append("bcn")
    if not methods:
        print(f"\n{data}: 没有结果")
        return

    metrics = list(METRICS) + (list(BREAKDOWN) if breakdown else [])
    header = f"{'方法':<12}"
    for _, label in metrics:
        header += f"{label:>14}"
    print(f"\n=== {data} ===")
    print(header)
    for method in methods:
        line = f"{METHOD_NAMES.get(method, method):<12}"
        for metric, _ in metrics:
            line += f"{cell(collected[method], metric):>14}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="*", default=None)
    parser.add_argument("--breakdown", action="store_true",
                        help="also show the missing, extra and reversed edge counts")
    parser.add_argument("--all-runs", action="store_true",
                        help="include the repetition folders instead of one run per method")
    args = parser.parse_args()

    base = os.path.join(RESULTS, "baselines")
    names = args.data
    if not names:
        names = sorted(os.listdir(base)) if os.path.isdir(base) else []

    for data in names:
        collected = collect(data, args.all_runs)
        print_table(data, collected, args.breakdown)


if __name__ == "__main__":
    main()
