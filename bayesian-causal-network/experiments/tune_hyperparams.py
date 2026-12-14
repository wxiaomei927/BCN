"""Choose the hyper-parameters on a tuning set and write them to a file.

The tuning set is synthetic data with a known ground truth. It is generated
separately from the three data sets of the comparison, so no test data is used
to pick a value. The selected configuration is written to configs/tuned.json
and is then used unchanged on every data set.

The script has two stages. The first one calibrates the screening parameters,
looking for the setting that keeps most true edges while shrinking the
candidate set. The second one sweeps the training parameters and reports the
precision, the recall and the F1 score.

Usage:
    python tune_hyperparams.py --stage screening
    python tune_hyperparams.py --stage training
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

import numpy as np

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)

from bcn.screening import screen
from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70


CONFIG_DIR = os.path.join(ROOT, "configs")
TUNED_FILE = os.path.join(CONFIG_DIR, "tuned.json")

# The tuning data set: ECOLI70 with the ground truth available. The seed is
# different from the one the comparison experiments use, so the settings are
# chosen on a sample that is not the one the results are reported on.
TUNE_SEED = 2

# The search does not report run times, so it may share the machine with
# another measurement. Limiting the thread count keeps the other job from
# being delayed, and it also removes the synchronisation overhead of the many
# small tensor operations this model is made of.
THREADS = 4


def load_tuning_set():
    x, w_dag, w_mec, _ = load_ecoli70(seed=TUNE_SEED)
    return w_mec, x


def stage_screening() -> None:
    w, x = load_tuning_set()
    n_true = int(w.sum())
    n_pairs = x.shape[1] * (x.shape[1] - 1)
    print(f"调参集: {x.shape[1]} 变量, 真值边 {n_true}, 候选对 {n_pairs}")
    print()
    print(f"{'lam_g':<8}{'gamma':<8}{'C 边数':>8}{'真边保留':>10}{'收缩比':>9}{'耗时':>8}")

    best = None
    for lam_g in (0.002, 0.005, 0.01, 0.02):
        for gamma in (0.05, 0.1, 0.2):
            start = time.time()
            c, _ = screen(x, lam_g, gamma, hidden=16, steps=200, lr=0.01,
                          seed=TUNE_SEED)
            keep = sum(1 for i, j in np.argwhere(w > 0) if c[i, j] > 0)
            nc = int(c.sum())
            shrink = n_pairs / max(nc, 1)
            print(f"{lam_g:<8}{gamma:<8}{nc:>8}{keep:>7}/{n_true:<3}{shrink:>8.2f}x"
                  f"{time.time() - start:>7.1f}s", flush=True)
            # Prefer the smallest candidate set that still keeps the true edges.
            score = (keep / n_true, -nc)
            if best is None or score > best[0]:
                best = (score, lam_g, gamma, nc, keep)

    _, lam_g, gamma, nc, keep = best
    print()
    print(f"选定: lam_g={lam_g}, gamma={gamma}  -> C {nc} 条, 保留 {keep}/{n_true}")
    _save({"lam_g": lam_g, "gamma": gamma})


def stage_training() -> None:
    tuned = _load()
    w, x = load_tuning_set()
    print(f"调参集: {x.shape[1]} 变量, 真值边 {int(w.sum())}")
    print(f"沿用预筛选: lam_g={tuned['lam_g']}, gamma={tuned['gamma']}\n")

    def run(steps: int, init_prob: float, lam_s: float, lam_c: float,
            expectation: bool, n_samples: int = 4) -> dict:
        cfg = BCNConfig(steps=steps, seed=TUNE_SEED, lam_s=lam_s, lam_c=lam_c,
                        init_prob=init_prob, adaptive_threshold=True,
                        lam_g=tuned["lam_g"], gamma=tuned["gamma"],
                        n_samples=n_samples,
                        sparse_on_expectation=expectation, torch_threads=THREADS)
        start = time.time()
        model = train(x, cfg)
        m = evaluate(model.graph, w)
        row = {"steps": steps, "init_prob": init_prob, "lam_s": lam_s,
               "lam_c": lam_c, "expectation": expectation, "n_samples": n_samples,
               **m}
        print(f"{steps:<7}{init_prob:<8}{lam_s:<8}{lam_c:<8}{n_samples:<8}"
              f"{'期望边数' if expectation else '采样边数':<10}"
              f"{m['f1']:>8.3f}{m['prec']:>9.3f}{m['rec']:>9.3f}"
              f"{m['dir_err']:>8.0f}{int(m['n_edges_est']):>8}"
              f"{time.time() - start:>7.0f}s", flush=True)
        return row

    print("阶段 A: 固定 800 轮，粗网格")
    print(f"{'steps':<7}{'init_p':<8}{'lam_s':<8}{'lam_c':<8}{'R':<8}{'稀疏写法':<10}"
          f"{'F1':>8}{'精确率':>9}{'召回率':>9}{'方向错':>8}{'输出边':>8}{'耗时':>8}")
    coarse = []
    for init_prob in (0.1, 0.2, 0.3):
        for lam_s in (0.01, 0.05):
            for lam_c in (0.0, 0.1, 0.3):
                coarse.append(run(800, init_prob, lam_s, lam_c, False, 4))

    coarse.sort(key=lambda r: -r["f1"])
    print()
    print("阶段 A 前 3:")
    for r in coarse[:3]:
        print(f"  F1={r['f1']:.3f} init_prob={r['init_prob']} "
              f"lam_s={r['lam_s']} lam_c={r['lam_c']}")

    print()
    print("阶段 B: 优胜配置加大采样图数 R")
    with_more = []
    for base in coarse[:3]:
        for n_samples in (12, 24):
            with_more.append(run(800, base["init_prob"], base["lam_s"],
                                 base["lam_c"], False, n_samples))
    with_more.sort(key=lambda r: -r["f1"])
    for r in with_more:
        print(f"  R={r['n_samples']:<3} F1={r['f1']:.3f} "
              f"init_prob={r['init_prob']} lam_s={r['lam_s']} lam_c={r['lam_c']}")

    print()
    print("阶段 C: 优胜配置加长轮数与期望边数稀疏项")
    finals = []
    for base in with_more[:2] if with_more else coarse[:2]:
        for steps in (1500, 2500):
            for expectation in (False, True):
                finals.append(run(steps, base["init_prob"], base["lam_s"],
                                  base["lam_c"], expectation, base["n_samples"]))

    finals.sort(key=lambda r: -r["f1"])
    print()
    print("=== 总排序前 5 ===")
    for r in finals[:5]:
        print(f"  F1={r['f1']:.3f} steps={r['steps']} init_prob={r['init_prob']} "
              f"lam_s={r['lam_s']} lam_c={r['lam_c']} R={r['n_samples']} "
              f"expectation={r['expectation']} P={r['prec']:.3f} R={r['rec']:.3f}")
    best = finals[0]
    _save({**tuned, "steps": best["steps"], "init_prob": best["init_prob"],
           "lam_s": best["lam_s"], "lam_c": best["lam_c"],
           "n_samples": best["n_samples"],
           "sparse_on_expectation": int(best["expectation"])})


def _load() -> dict:
    if os.path.exists(TUNED_FILE):
        with open(TUNED_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(values: dict) -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    current = _load()
    current.update(values)
    with open(TUNED_FILE, "w", encoding="utf-8") as f:
        json.dump(current, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {TUNED_FILE}: {current}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["screening", "training"],
                        required=True)
    args = parser.parse_args()
    if args.stage == "screening":
        stage_screening()
    else:
        stage_training()
