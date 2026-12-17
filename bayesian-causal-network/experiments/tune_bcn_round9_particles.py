"""Round 9 BCN tuning on independent tuning set (ECOLI70 seed=2):
Multi-Particle Variational Posterior (M=3) to eliminate ordering local minima.

Trains 6 independent BCN particles (steps=500, warmup=100) on ECOLI70 seed=2
using a shared consensus screening mask (or per-particle mask) and evaluates:
  - M=1 single particle baseline (mean +/- std over 6 particles)
  - Rule A: M=3 Posterior BMA Consensus (z-scored avg rho, avg edge prob p,
            Eq.20 extraction + Stage-3 Vuong pruning + acyclic orientation)
  - Rule B: M=3 Unsupervised Eq.(14) OOF-Score Selection (best-of-3 MAP)
  - Rule C: M=3 Hybrid (min unsupervised Eq.14 OOF score among {Consensus, p1, p2, p3})

Evaluated across both strictly disjoint triples {(0,1,2), (3,4,5)} and all
C(6,3)=20 triples to measure true mean and seed-to-seed variance reduction.
"""

from __future__ import annotations

import itertools
import json
import os
import statistics as st
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
from bcn.pruning import (
    _cv_node_oof_eval,
    _make_folds,
    _unbiased_hsic_1d_vec,
    cv_backward_prune,
    eq14_acyclic_orient,
)
from bcn.screening import _fit_one_target, allowed_edges
from bcn.train import BCNConfig, extract_graph, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown

DATA_SEED = 2
N_POOL = 6
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round9_particles.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def raw_screen_norms(x: np.ndarray, lam_g: float, hidden: int, steps: int,
                     lr: float, seed: int, fc2_l2: float,
                     cosine_lr: bool, use_skip: bool) -> np.ndarray:
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64)
    d = x_t.shape[1]
    raw = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        norms, _ = _fit_one_target(
            x_t, j, lam_g, hidden, steps, lr, seed,
            fc2_l2=fc2_l2, cosine_lr=cosine_lr, use_skip=use_skip,
        )
        keep = [i for i in range(d) if i != j]
        for pos, i in enumerate(keep):
            raw[i, j] = norms[pos]
    return raw


def mask_from_norms(raw: np.ndarray, gamma: float) -> np.ndarray:
    s = (raw > gamma).astype(np.float64)
    c = np.maximum(s, s.T)
    np.fill_diagonal(c, 0.0)
    return c


def eq14_oof_graph_score(
    x: np.ndarray,
    graph: np.ndarray,
    lam_s: float,
    lam_c: float,
    hsic_ref: float,
    folds,
    cache: dict,
    hsic_idx: np.ndarray,
    seed: int = 0,
) -> float:
    """Unsupervised Eq.(14) out-of-fold objective on a candidate DAG G."""
    x_t = torch.as_tensor(x, dtype=torch.float64)
    d = graph.shape[0]
    total = 0.0
    for j in range(d):
        pa = tuple(sorted(int(i) for i in np.nonzero(graph[:, j] > 0)[0]))
        key = (j, pa)
        if key not in cache:
            cache[key] = _cv_node_oof_eval(
                x_t, j, list(pa), folds,
                hidden=16, n_components=3, steps=120, use_gmm=True, seed=seed,
            )
        ll, res = cache[key]
        total += float(-ll.mean()) + lam_s * len(pa)
        if lam_c > 0.0 and pa:
            h_val = _unbiased_hsic_1d_vec(res[hsic_idx], x[np.ix_(hsic_idx, list(pa))])
            total += (lam_c / max(hsic_ref, 1e-12)) * h_val
    return float(total)


def stage3_refine(x: np.ndarray, g0: np.ndarray, lam_c: float, hsic_ref: float,
                  tstat: float, orient: bool, seed: int, cache: dict) -> np.ndarray:
    gp = cv_backward_prune(
        x, g0, k_folds=5, threshold=tstat, use_gmm=True,
        hidden=16, n_components=3, steps=120, seed=seed, cache=cache,
    )
    if orient:
        gp = eq14_acyclic_orient(
            x, gp, lam_c=lam_c, hsic_ref=hsic_ref,
            k_folds=5, use_gmm=True, hidden=16, n_components=3,
            steps=120, margin=0.005, seed=seed, cache=cache,
        )
        gp = cv_backward_prune(
            x, gp, k_folds=5, threshold=tstat, use_gmm=True,
            hidden=16, n_components=3, steps=120, seed=seed, cache=cache,
        )
    return gp


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=DATA_SEED)
    n, d = x.shape
    n_true = int(w_dag.sum())
    print(f"Round 9 multi-particle test: ECOLI70 data_seed={DATA_SEED}, pool={N_POOL}, "
          f"X={x.shape}, true_edges={n_true}", flush=True)

    # Step 1: Fit per-particle screening norms (so we can build consensus C for any triple)
    print("\n=== Step 1: Screening norms for 6 particles ===", flush=True)
    raw_norms = []
    for p_id in range(N_POOL):
        t0 = time.time()
        rn = raw_screen_norms(
            x, lam_g=0.015, hidden=32, steps=300, lr=0.01,
            seed=p_id, fc2_l2=0.05, cosine_lr=True, use_skip=True,
        )
        cm = mask_from_norms(rn, gamma=0.06)
        kept = sum(1 for i, j in np.argwhere(w_dag > 0) if cm[i, j] > 0)
        raw_norms.append(rn)
        print(f"  particle {p_id}: C={int(cm.sum()):3d}, keep={kept}/{n_true} ({100*kept/n_true:.1f}%), {time.time()-t0:.1f}s", flush=True)

    # Check consensus screening on disjoint triples (0,1,2) and (3,4,5)
    for tri in [(0, 1, 2), (3, 4, 5)]:
        avg_rn = sum(raw_norms[i] for i in tri) / 3.0
        cm = mask_from_norms(avg_rn, gamma=0.06)
        kept = sum(1 for i, j in np.argwhere(w_dag > 0) if cm[i, j] > 0)
        print(f"  consensus {tri}: C={int(cm.sum()):3d}, keep={kept}/{n_true} ({100*kept/n_true:.1f}%)", flush=True)

    # Use shared consensus mask over each disjoint triple (and also record per-particle models)
    # To evaluate all C(6,3)=20 triples cleanly on a common edge list, we train each particle
    # on its own single-seed mask and aggregate in dense (d, d) probability space!
    print("\n=== Step 2: Train 6 independent particles (steps=500, warmup=100) ===", flush=True)
    base_kw = dict(
        lam_g=0.015, gamma=0.06, screen_fc2_l2=0.05, screen_steps=300,
        screen_proximal=False, screen_cosine_lr=True, screen_skip=True,
        screen_hidden=32,
        hidden=32, use_skip=True,
        steps=500, warmup_steps=100, n_samples=8, batch_size=256,
        init_prob=0.5, lam_s=0.02, lam_c=0.05, hsic_ref=0.01,
        lr_cpd=0.01, lr_struct=0.05, order_loss="dense", order_loss_weight=2.0,
        node_level_rloo=True, local_order_rloo=True, symmetric_beta=False,
        per_node_hsic_bw=True, unbiased_hsic=True,
        cosine_lr=False, cpd_cosine_only=False, cpd_weight_decay=0.0,
        cpd_group_l1=0.015, cpd_fc2_l2=0.05, beta_clamp=0.0,
        pl_tau_end=0.20, pl_tau_delay=0.0, active_order_thr=0.0,
        adaptive_threshold=False, kappa=0.25, forward_only_threshold=True,
        sparse_on_expectation=False,
        calib_prune_tstat=0.0, calib_orient=False,
    )

    folds = _make_folds(n, k_folds=5, seed=0)
    hsic_idx = np.arange(n) if n <= 512 else np.random.default_rng(1337).choice(n, size=512, replace=False)
    shared_cache: dict = {}

    particles = []
    for p_id in range(N_POOL):
        cm = mask_from_norms(raw_norms[p_id], gamma=0.06)
        kw = dict(base_kw, seed=p_id)
        cfg = BCNConfig(**kw)
        t0 = time.time()
        model = train(x, cfg, c_mask=cm)
        dt = time.time() - t0

        # Dense (d, d) edge probability matrix and z-scored rho
        p_mat = np.zeros((d, d), dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(model.beta, -40.0, 40.0)))
        for idx_e, (u, v) in enumerate(model.edges):
            p_mat[u, v] = probs[idx_e]
        rho_z = (model.rho - model.rho.mean()) / (model.rho.std() + 1e-8)

        # Stage-3 refined graph for this single particle
        g_ref = stage3_refine(x, model.graph, lam_c=0.05, hsic_ref=0.01,
                              tstat=2.5, orient=True, seed=0, cache=shared_cache)
        sc = eq14_oof_graph_score(x, g_ref, lam_s=0.02, lam_c=0.05, hsic_ref=0.01,
                                  folds=folds, cache=shared_cache, hsic_idx=hsic_idx, seed=0)
        m_raw = eval_full(model.graph, w_mec)
        m_ref = eval_full(g_ref, w_mec)
        particles.append({
            "id": p_id, "rho_z": rho_z, "p_mat": p_mat, "c_mask": cm,
            "g_ref": g_ref, "oof_score": sc, "m_raw": m_raw, "m_ref": m_ref,
            "train_sec": round(dt, 2),
        })
        print(
            f"  p={p_id} RAW F1={m_raw['f1']:.4f} | REF F1={m_ref['f1']:.4f} "
            f"P={m_ref['prec']:.4f} R={m_ref['rec']:.4f} SHD={m_ref['shd']:2.0f}"
            f"(m={m_ref['missing']:2d} e={m_ref['extra']:2d} r={m_ref['reversed']:2d}) "
            f"eq14_oof={sc:.4f} ({dt:.1f}s)",
            flush=True,
        )

    # Check correlation between unsupervised eq14_oof score and true F1
    scs = [p["oof_score"] for p in particles]
    f1s_single = [p["m_ref"]["f1"] for p in particles]
    shds_single = [p["m_ref"]["shd"] for p in particles]
    corr = float(np.corrcoef(scs, f1s_single)[0, 1])
    print(f"\nM=1 Single-particle (6 runs): F1={st.mean(f1s_single):.4f}+/-{st.stdev(f1s_single):.4f}, "
          f"SHD={st.mean(shds_single):.2f}+/-{st.stdev(shds_single):.2f}, "
          f"corr(eq14_oof, F1)={corr:+.3f}", flush=True)

    # Step 3: Evaluate M=3 ensembles across all C(6,3)=20 triples (and highlight disjoint pair)
    print("\n=== Step 3: M=3 Multi-Particle Ensemble Evaluation (all 20 triples) ===", flush=True)
    rule_results = {
        "A_cons_k025_or1": [],
        "A_cons_k035_or1": [],
        "A_cons_k050_or1": [],
        "A_cons_maj_or1":  [],  # average of already-refined graphs' probabilities + consensus rho
        "B_best_eq14":     [],
        "C_hybrid_eq14":   [],
    }

    for tri in itertools.combinations(range(N_POOL), 3):
        rho_bar = sum(particles[i]["rho_z"] for i in tri) / 3.0
        p_bar = sum(particles[i]["p_mat"] for i in tri) / 3.0
        avg_rn = sum(raw_norms[i] for i in tri) / 3.0
        c_cons = mask_from_norms(avg_rn, gamma=0.06)

        # Build consensus ordering mask M(pi_bar)
        order = np.lexsort((np.arange(d), -rho_bar))
        pos = np.empty(d, dtype=np.int64)
        pos[order] = np.arange(d)
        m_dir = (pos[:, None] < pos[None, :]).astype(np.float64)

        # Rule A variants: extract from posterior-averaged (rho_bar, p_bar)
        g_cons_best_for_hybrid = None
        for tag, k_thr in [("A_cons_k025_or1", 0.25), ("A_cons_k035_or1", 0.35), ("A_cons_k050_or1", 0.50)]:
            g0 = (c_cons > 0) & (p_bar > k_thr) & (m_dir > 0)
            g_ref = stage3_refine(x, g0.astype(np.float64), lam_c=0.05, hsic_ref=0.01,
                                  tstat=2.5, orient=True, seed=0, cache=shared_cache)
            sc = eq14_oof_graph_score(x, g_ref, lam_s=0.02, lam_c=0.05, hsic_ref=0.01,
                                      folds=folds, cache=shared_cache, hsic_idx=hsic_idx, seed=0)
            m = eval_full(g_ref, w_mec)
            m["oof_score"] = round(sc, 4)
            m["triple"] = list(tri)
            rule_results[tag].append(m)
            if tag == "A_cons_k035_or1":
                g_cons_best_for_hybrid = (sc, m)

        # Rule A_maj: edge present in >=1 refined particle oriented by consensus rho_bar, then pruned
        g_union = ((sum((particles[i]["g_ref"] + particles[i]["g_ref"].T) for i in tri) >= 1.0)
                   & (m_dir > 0)).astype(np.float64)
        g_maj = stage3_refine(x, g_union, lam_c=0.05, hsic_ref=0.01,
                              tstat=2.5, orient=True, seed=0, cache=shared_cache)
        sc_maj = eq14_oof_graph_score(x, g_maj, lam_s=0.02, lam_c=0.05, hsic_ref=0.01,
                                      folds=folds, cache=shared_cache, hsic_idx=hsic_idx, seed=0)
        m_maj = eval_full(g_maj, w_mec)
        m_maj["oof_score"] = round(sc_maj, 4)
        m_maj["triple"] = list(tri)
        rule_results["A_cons_maj_or1"].append(m_maj)

        # Rule B: lowest unsupervised eq14_oof among the 3 particles
        best_p = min((particles[i] for i in tri), key=lambda p: p["oof_score"])
        mb = dict(best_p["m_ref"])
        mb["oof_score"] = round(best_p["oof_score"], 4)
        mb["triple"] = list(tri)
        rule_results["B_best_eq14"].append(mb)

        # Rule C: lowest unsupervised eq14_oof among {3 particles, A_cons_k035, A_cons_maj}
        cands = [
            (best_p["oof_score"], dict(best_p["m_ref"])),
            g_cons_best_for_hybrid,
            (sc_maj, dict(m_maj)),
        ]
        sc_c, mc = min(cands, key=lambda pair: pair[0])
        mc = dict(mc)
        mc["oof_score"] = round(sc_c, 4)
        mc["triple"] = list(tri)
        rule_results["C_hybrid_eq14"].append(mc)

    summary = {}
    for name, recs in rule_results.items():
        f1s = [r["f1"] for r in recs]
        shds = [r["shd"] for r in recs]
        ps = [r["prec"] for r in recs]
        rs = [r["rec"] for r in recs]
        revs = [r["reversed"] for r in recs]
        disj = [r for r in recs if r["triple"] in ([0, 1, 2], [3, 4, 5])]
        summary[name] = {
            "f1_mean": round(st.mean(f1s), 4),
            "f1_std": round(st.stdev(f1s), 4),
            "f1_min": round(min(f1s), 4),
            "f1_max": round(max(f1s), 4),
            "shd_mean": round(st.mean(shds), 2),
            "prec_mean": round(st.mean(ps), 4),
            "rec_mean": round(st.mean(rs), 4),
            "rev_mean": round(st.mean(revs), 2),
            "disjoint_f1s": [r["f1"] for r in disj],
        }
        print(
            f"  {name:<18} F1={summary[name]['f1_mean']:.4f}+/-{summary[name]['f1_std']:.4f} "
            f"[{summary[name]['f1_min']:.4f}..{summary[name]['f1_max']:.4f}] "
            f"P={summary[name]['prec_mean']:.4f} R={summary[name]['rec_mean']:.4f} "
            f"SHD={summary[name]['shd_mean']:5.2f} rev={summary[name]['rev_mean']:4.2f} "
            f"disjoint={summary[name]['disjoint_f1s']}",
            flush=True,
        )

    out = {
        "data_seed": DATA_SEED,
        "single_particles": [
            {k: v for k, v in p.items() if k not in ("rho_z", "p_mat", "c_mask", "g_ref")}
            for p in particles
        ],
        "single_summary": {
            "f1_mean": round(st.mean(f1s_single), 4),
            "f1_std": round(st.stdev(f1s_single), 4),
            "shd_mean": round(st.mean(shds_single), 2),
            "corr_oof_f1": round(corr, 4),
        },
        "ensemble_summary": summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
