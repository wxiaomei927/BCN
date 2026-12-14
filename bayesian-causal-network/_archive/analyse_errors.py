"""Analyse where the true edges are lost on a trained BCN model.

The script reads the archive written by train_save.py, so the training cost is
paid only once and the analysis can be repeated with different questions.

Usage:
    python analyse_errors.py [archive.npz]
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bcn.train import extract_graph
from bcn.structure import order_positions
from datasets import evaluate

DEFAULT_ARCHIVE = r"C:\Users\plum0\AppData\Local\Temp\ecoli_trained.npz"


def load_archive(path: str):
    data = np.load(path, allow_pickle=True)
    return (data["rho"], data["beta"], [tuple(e) for e in data["edges"]],
            data["c_mask"], data["graph"], data["w_dag"], data["w_mec"])


def positions(rho: np.ndarray) -> np.ndarray:
    """Position of every node in the topological order given by rho."""
    order = np.lexsort((np.arange(len(rho)), -rho))
    pos = np.empty(len(rho), dtype=int)
    pos[order] = np.arange(len(rho))
    return pos


def classify(rho, beta, edges, c_mask, w_dag) -> dict:
    """Assign every true edge to the stage where it is lost."""
    p = 1.0 / (1.0 + np.exp(-beta))
    pos = positions(rho)
    lookup = {e: k for k, e in enumerate(edges)}

    counts = {"not_in_c": 0, "reversed": 0, "low_probability": 0, "kept": 0}
    low = []
    for i, j in np.argwhere(w_dag > 0):
        k_fwd = lookup.get((int(i), int(j)))
        k_bwd = lookup.get((int(j), int(i)))
        if k_fwd is None and k_bwd is None:
            counts["not_in_c"] += 1
            continue
        allowed = (int(i), int(j)) if pos[i] < pos[j] else (int(j), int(i))
        k_allowed = lookup.get(allowed)
        if k_allowed is None:
            counts["not_in_c"] += 1
            continue
        best = max(p[k_fwd] if k_fwd is not None else 0.0,
                   p[k_bwd] if k_bwd is not None else 0.0)
        if best < 0.05:
            counts["low_probability"] += 1
            low.append(best)
            continue
        if k_allowed == k_fwd:
            counts["kept"] += 1
        else:
            counts["reversed"] += 1
    return counts, np.array(low) if low else np.array([])


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ARCHIVE
    rho, beta, edges, c_mask, graph, w_dag, w_mec = load_archive(path)

    counts, low = classify(rho, beta, edges, c_mask, w_dag)
    total = int(w_dag.sum())
    print(f"真值边 {total}, 候选集 C {int(c_mask.sum())} 条")
    print()
    print("真边去向：")
    for key, label in (("kept", "正确输出"),
                        ("reversed", "方向判错"),
                        ("low_probability", "概率不足"),
                        ("not_in_c", "不在候选集")):
        print(f"  {label:<12} {counts[key]:>3}")
    if low.size:
        print(f"  概率不足那批：中位 {np.median(low):.4f}，最高 {low.max():.4f}")
    print()

    print("阈值扫描（不重新训练）：")
    for kappa in (0.02, 0.05, 0.1, 0.2, 0.5):
        g = extract_graph(torch.as_tensor(rho), torch.as_tensor(beta), c_mask,
                          edges, kappa, 0, False)
        r = evaluate(g, w_mec)
        print(f"  kappa={kappa:<5} F1={r['f1']:.3f} P={r['prec']:.3f} "
              f"R={r['rec']:.3f} 边={int(r['n_edges_est'])}")
    g = extract_graph(torch.as_tensor(rho), torch.as_tensor(beta), c_mask,
                      edges, 0.5, 0, True)
    r = evaluate(g, w_mec)
    print(f"  自适应     F1={r['f1']:.3f} P={r['prec']:.3f} "
          f"R={r['rec']:.3f} 边={int(r['n_edges_est'])}")

    p = 1.0 / (1.0 + np.exp(-beta))
    lookup = {e: k for k, e in enumerate(edges)}
    true_p, false_p = [], []
    for k, (i, j) in enumerate(edges):
        if w_dag[i, j] > 0:
            true_p.append(p[k])
        else:
            false_p.append(p[k])
    true_p = np.array(true_p)
    false_p = np.array(false_p)
    print()
    print(f"边概率分布：真边中位 {np.median(true_p):.4f}，"
          f"假边中位 {np.median(false_p):.4f}，"
          f"真边 >0.5 的有 {int((true_p > 0.5).sum())}/{len(true_p)}，"
          f"假边 >0.5 的有 {int((false_p > 0.5).sum())}/{len(false_p)}")
    print(f"rho：标准差 {rho.std():.4f}，范围 [{rho.min():.2f}, {rho.max():.2f}]")


if __name__ == "__main__":
    main()
