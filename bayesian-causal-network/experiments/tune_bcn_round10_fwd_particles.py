"""Round 10 BCN tuning on independent tuning set (ECOLI70 seed=2):
Multi-Start Eq.(14) OOF Selection (M=3, steps=600) + Stage-3 Forward-Backward
Vuong Refinement (recovering collinear parents dropped in Group Lasso screening).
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
    cv_backward_prune,
    cv_forward_recover,
    eq14_acyclic_orient,
    eq14_oof_graph_score,
)
from bcn.screening import screen
from bcn.train import BCNConfig, train
from datasets import evaluate
from datasets.ecoli70 import load_ecoli70
from utils.metrics import error_breakdown

DATA_SEED = 2
N_POOL = 6
OUT_DIR = os.path.join(ROOT, "results", "tuning")
OUT_JSON = os.path.join(OUT_DIR, "ecoli70_seed2_round10_fwd_particles.json")


def eval_full(graph: np.ndarray, truth: np.ndarray) -> dict:
    m = evaluate(graph, truth)
    b = error_breakdown(graph, truth)
    return {**m, **b}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    x, w_dag, w_mec, _ = load_ecoli70(seed=DATA_SEED)
    n_true = int(w_dag.sum())
    print(f"Round 10 (steps=600, M=3 Eq.14 MAP + Stage-3 Forward-Backward): "
          f"ECOLI70 data_seed={DATA_SEED}, pool={N_POOL}, true={n_true}", flush=True)

    base_kw = dict(
        lam_g=0.015, gamma=0.06, screen_fc2_l2=0.05, screen_steps=300,
        screen_proximal=False, screen_cosine_lr=True, screen_skip=True,
        screen_hidden=32,
        hidden=32, use_skip=True,
        steps=600, warmup_steps=120, n_samples=8, batch_size=256,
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

    # Variants of Stage-3 refinement to test on every particle (sharing CV cache)
    variants = [
        ("S3_base_noFwd",      None,   0.0),
        ("S3_cand_t3.0",       "cand", 3.0),
        ("S3_cand_t3.5",       "cand", 3.5),
        ("S3_all_t3.0",        "all",  3.0),
        ("S3_all_t3.5",        "all",  3.5),
        ("S3_all_t4.0",        "all",  4.0),
        ("S3_all_t4.5",        "all",  4.5),
    ]

    shared_cache: dict = {}
    pool_records = {name: [] for name, _, _ in variants}

    for p_id in range(N_POOL):
        t0 = time.time()
        c_mask, _ = screen(
            x, lam_g=0.015, gamma=0.06, hidden=32, steps=300, lr=0.01,
            seed=p_id, fc2_l2=0.05, cosine_lr=True, use_skip=True,
        )
        kept = sum(1 for i, j in np.argwhere(w_dag > 0) if c_mask[i, j] > 0)
        cfg = BCNConfig(**dict(base_kw, seed=p_id))
        model = train(x, cfg, c_mask=c_mask)
        dt_tr = time.time() - t0
        m_raw = eval_full(model.graph, w_mec)
        print(
            f"\n[Particle {p_id}] C={int(c_mask.sum()):3d}({kept}/70) RAW F1={m_raw['f1']:.4f} "
            f"SHD={m_raw['shd']:2.0f}(m={m_raw['missing']:2d} e={m_raw['extra']:2d} r={m_raw['reversed']:2d}) ({dt_tr:.1f}s)",
            flush=True,
        )

        # Common backward prune + acyclic orient baseline
        g_bo = cv_backward_prune(
            x, model.graph, k_folds=5, threshold=2.5, use_gmm=True,
            hidden=16, n_components=3, steps=120, seed=0, cache=shared_cache,
        )
        g_bo = eq14_acyclic_orient(
            x, g_bo, lam_c=0.05, hsic_ref=0.01, k_folds=5, use_gmm=True,
            hidden=16, n_components=3, steps=120, margin=0.005, seed=0, cache=shared_cache,
        )
        g_bo = cv_backward_prune(
            x, g_bo, k_folds=5, threshold=2.5, use_gmm=True,
            hidden=16, n_components=3, steps=120, seed=0, cache=shared_cache,
        )

        for vname, scope, t_add in variants:
            tp0 = time.time()
            if scope is None:
                gv = g_bo
            else:
                cm_arg = c_mask if scope == "cand" else None
                gf = cv_forward_recover(
                    x, g_bo, rho=model.rho, c_mask=cm_arg, k_folds=5,
                    threshold=t_add, top_k_pred=5, max_add_per_node=2,
                    use_gmm=True, hidden=16, n_components=3, steps=120,
                    seed=0, cache=shared_cache,
                )
                gf = cv_backward_prune(
                    x, gf, k_folds=5, threshold=2.5, use_gmm=True,
                    hidden=16, n_components=3, steps=120, seed=0, cache=shared_cache,
                )
                gf = eq14_acyclic_orient(
                    x, gf, lam_c=0.05, hsic_ref=0.01, k_folds=5, use_gmm=True,
                    hidden=16, n_components=3, steps=120, margin=0.005, seed=0, cache=shared_cache,
                )
                gv = cv_backward_prune(
                    x, gf, k_folds=5, threshold=2.5, use_gmm=True,
                    hidden=16, n_components=3, steps=120, seed=0, cache=shared_cache,
                )
            sc = eq14_oof_graph_score(
                x, gv, lam_s=0.02, lam_c=0.05, hsic_ref=0.01, k_folds=5,
                use_gmm=True, hidden=16, n_components=3, steps=120, seed=0,
                cache=shared_cache,
            )
            mv = eval_full(gv, w_mec)
            mv["oof_score"] = round(sc, 4)
            mv["s3_sec"] = round(time.time() - tp0, 2)
            mv["particle"] = p_id
            pool_records[vname].append(mv)
            print(
                f"  {vname:<16} F1={mv['f1']:.4f} P={mv['prec']:.4f} R={mv['rec']:.4f} "
                f"SHD={mv['shd']:2.0f}(m={mv['missing']:2d} e={mv['extra']:2d} r={mv['reversed']:2d}) "
                f"oof={sc:.4f} ({mv['s3_sec']:.1f}s)",
                flush=True,
            )

    print("\n================ ROUND 10 SUMMARY (M=1 vs M=3 Best-Eq14 across 20 triples) ================", flush=True)
    summary = {}
    for vname, _, _ in variants:
        recs = pool_records[vname]
        f1_1 = [r["f1"] for r in recs]
        shd_1 = [r["shd"] for r in recs]
        oof_1 = [r["oof_score"] for r in recs]
        corr = float(np.corrcoef(oof_1, f1_1)[0, 1])

        tri_recs = []
        disj_f1s = []
        for tri in itertools.combinations(range(N_POOL), 3):
            pick = min((recs[i] for i in tri), key=lambda r: r["oof_score"])
            tri_recs.append(pick)
            if tri in ((0, 1, 2), (3, 4, 5)):
                disj_f1s.append(pick["f1"])

        f1_3 = [r["f1"] for r in tri_recs]
        shd_3 = [r["shd"] for r in tri_recs]
        p_3 = [r["prec"] for r in tri_recs]
        r_3 = [r["rec"] for r in tri_recs]
        rev_3 = [r["reversed"] for r in tri_recs]
        summary[vname] = {
            "m1_f1_mean": round(st.mean(f1_1), 4),
            "m1_f1_std": round(st.stdev(f1_1), 4),
            "m1_shd_mean": round(st.mean(shd_1), 2),
            "corr_oof_f1": round(corr, 4),
            "m3_f1_mean": round(st.mean(f1_3), 4),
            "m3_f1_std": round(st.stdev(f1_3), 4),
            "m3_f1_min": round(min(f1_3), 4),
            "m3_f1_max": round(max(f1_3), 4),
            "m3_prec_mean": round(st.mean(p_3), 4),
            "m3_rec_mean": round(st.mean(r_3), 4),
            "m3_shd_mean": round(st.mean(shd_3), 2),
            "m3_rev_mean": round(st.mean(rev_3), 2),
            "disjoint_m3_f1s": disj_f1s,
        }
        s = summary[vname]
        print(
            f"  {vname:<16} | M=1: F1={s['m1_f1_mean']:.4f}+/-{s['m1_f1_std']:.4f} SHD={s['m1_shd_mean']:5.2f} "
            f"| M=3: F1={s['m3_f1_mean']:.4f}+/-{s['m3_f1_std']:.4f} [{s['m3_f1_min']:.4f}..{s['m3_f1_max']:.4f}] "
            f"P={s['m3_prec_mean']:.4f} R={s['m3_rec_mean']:.4f} SHD={s['m3_shd_mean']:5.2f} rev={s['m3_rev_mean']:4.2f} "
            f"corr={s['corr_oof_f1']:+.3f} disj={s['disjoint_m3_f1s']}",
            flush=True,
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"data_seed": DATA_SEED, "summary": summary, "pool": pool_records},
                  f, ensure_ascii=False, indent=2)
    print(f"\nWrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
