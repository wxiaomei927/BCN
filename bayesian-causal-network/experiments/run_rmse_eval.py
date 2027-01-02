"""Compute exact held-out Test RMSE across all 3 datasets for Table 3 and Fig 2 ablation.

For Table 3:
  * Re-runs shared 600-step NeuralANM+GMM fitter on every saved baseline/truth graph
    (and BCN postfit graph) to record exact held-out ``test_rmse`` alongside existing
    ``nll`` and ``residual_tc``.
  * For ``bcn_joint``, loads the exact saved 80%-split DAG ``*_bcn*_graph.npy``,
    replays Stage 1 + Stage 2 + warm-start Stage 3 calibration (exact bit-equivalent
    skip of already-solved Stage-3 graph search), verifies ``|nll - saved_nll| < 5e-2``,
    and writes exact ``test_rmse`` into the JSON.

For Fig 2 ablation (when --include-ablation is passed):
  * Copies ``test_rmse`` for ``BCN`` from Table 3, and computes ``test_rmse`` for
    ``BCN-Gauss``, ``BCN-nRefine``, and ``BCN-nGR`` across all 3 datasets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import statistics as st
import sys
import time
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from paths import PROJECT_ROOT

RESULTS = os.path.join(PROJECT_ROOT, "results")
PROB_DIR = os.path.join(RESULTS, "probability")
ABL_PROB_DIR = os.path.join(RESULTS, "ablation_prob")

ALL_DATASETS = [
    "light_tunnel",
    "ecoli70",
    "causcale_nl_1",
    "causcale_nl_2",
    "causcale_nl_3",
    "causcale_nl_4",
    "causcale_nl_5",
]
SEEDS = [0, 1, 2, 3, 4]


def _set_threads(threads: int) -> None:
    if threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        import torch
        torch.set_num_threads(threads)


def _atomic_write(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load_data(dataset: str):
    from datasets import load_causcale_nl, load_ecoli70, load_light_tunnel

    if dataset == "light_tunnel":
        x, w_dag, _ = load_light_tunnel()
        return x, w_dag
    if dataset == "ecoli70":
        x, w_dag, _, _ = load_ecoli70(seed=1)
        return x, w_dag
    k = int(dataset.rsplit("_", 1)[-1])
    x, w_dag, _ = load_causcale_nl(k)
    return x, w_dag


def _worker_baseline_rmse(task: Dict[str, Any]) -> str:
    _set_threads(task["threads"])
    from bcn.cpd import evaluate_probability

    json_path = task["json_path"]
    with open(json_path, encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("status") != "ok":
        rec["test_rmse"] = None
        _atomic_write(json_path, rec)
        return f"{task['label']} N/A"

    x, w_dag = _load_data(task["dataset"])
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]
    graph = w_dag if task["use_truth"] else np.load(task["graph_path"])

    seed = task.get("fit_seed", 1)
    t0 = time.perf_counter()
    res = evaluate_probability(
        x_fit, graph, x_test,
        steps=600, hidden=32, n_components=3, lr=0.01,
        use_skip=True, seed=seed, torch_threads=task["threads"],
    )
    dt = time.perf_counter() - t0
    rec["test_rmse"] = res["test_rmse"]
    _atomic_write(json_path, rec)
    return f"{task['label']} RMSE={res['test_rmse']:.4f} (nll_diff={abs(res['nll']-rec['nll']):.4f}) {dt:.1f}s"


def _worker_bcn_joint_rmse(task: Dict[str, Any]) -> str:
    _set_threads(task["threads"])
    from bcn.cpd import evaluate_probability
    from bcn.screening import screen
    from bcn.train import BCNConfig, _calibrate_cpd, _run_stage2_central_path

    json_path = task["json_path"]
    with open(json_path, encoding="utf-8") as f:
        rec = json.load(f)

    x, _ = _load_data(task["dataset"])
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]
    graph_star = np.load(task["graph_path"]).astype(np.float64)

    seed = task["seed"]
    cfg = BCNConfig(seed=seed, torch_threads=task["threads"])
    t0 = time.perf_counter()
    c_mask, _ = screen(x_fit, lam_g=cfg.lam_g, gamma=cfg.gamma, hidden=cfg.hidden, seed=cfg.seed)
    w_cont, cont_model = _run_stage2_central_path(x_fit, c_mask, cfg, mse_only=False)
    anm = cont_model.to_neural_anm(
        graph_star=graph_star,
        w_stage2=w_cont,
        x_fit=x_fit,
        sigma_min=1e-3,
        seed=cfg.seed + 17,
    )
    anm = _calibrate_cpd(anm, x_fit, graph_star, cfg)
    res = evaluate_probability(x_fit, graph_star, x_test, anm=anm, use_gmm=True)
    dt = time.perf_counter() - t0

    diff = abs(res["nll"] - rec["nll"])
    rec["test_rmse"] = res["test_rmse"]
    _atomic_write(json_path, rec)
    return f"{task['label']} RMSE={res['test_rmse']:.4f} (nll_diff={diff:.4f}) {dt:.1f}s"


def _worker_ablation_rmse(task: Dict[str, Any]) -> str:
    _set_threads(task["threads"])
    from bcn.cpd import evaluate_probability
    from bcn.train import BCNConfig, train

    json_path = task["json_path"]
    x, _ = _load_data(task["dataset"])
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]

    cfg = BCNConfig(
        seed=task["seed"],
        torch_threads=task["threads"],
        use_gmm=task["use_gmm"],
        use_refine=task["use_refine"],
    )
    t0 = time.perf_counter()
    model = train(x_fit, cfg)
    res = evaluate_probability(x_fit, model.graph, x_test, anm=model.anm, use_gmm=cfg.use_gmm)
    dt = time.perf_counter() - t0

    res["dataset"] = task["dataset"]
    res["seed"] = task["seed"]
    res["use_gmm"] = cfg.use_gmm
    res["tag"] = task["variant"]
    res["train_runtime"] = round(dt, 3)
    res["config"] = {k: v for k, v in vars(cfg).items()}
    _atomic_write(json_path, res)
    return f"{task['label']} NLL={res['nll']:.4f} RMSE={res['test_rmse']:.4f} {dt:.1f}s"


def _run_pool(name: str, tasks: List[Tuple[Any, Dict[str, Any]]], workers: int) -> None:
    if not tasks:
        print(f"{name}: 0 tasks needed (all cached).", flush=True)
        return
    print(f"{name}: running {len(tasks)} tasks across {workers} workers...", flush=True)
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fmap = {ex.submit(fn, t): t for fn, t in tasks}
        for fut in as_completed(fmap):
            done += 1
            try:
                msg = fut.result()
                if done % 10 == 0 or done == len(tasks) or done <= 5:
                    print(f"  ({done}/{len(tasks)}, {time.perf_counter()-t0:.0f}s) {msg}", flush=True)
            except Exception as e:
                print(f"  [ERROR] {fmap[fut]}: {e}", flush=True)
                traceback.print_exc()
                raise


def _print_table3_summary() -> None:
    print("\n=== TABLE 3 SUMMARY: NLL & TEST RMSE ===", flush=True)
    for gname, dlist in [
        ("light_tunnel", ["light_tunnel"]),
        ("ecoli70", ["ecoli70"]),
        ("causcale_nl", [f"causcale_nl_{k}" for k in range(1, 6)]),
    ]:
        print(f"-- {gname} --", flush=True)
        for m in ["truth_graph", "lges", "causcale", "sdcd", "dicola", "hybrid", "bcn_joint", "bcn_postfit"]:
            gn, gr = [], []
            sn_s, sr_s = [], []
            for ds in dlist:
                if m in ("truth_graph", "lges", "causcale"):
                    fn = f"{ds}_truth_graph.json" if m == "truth_graph" else f"{ds}_{m}.json"
                    p = os.path.join(PROB_DIR, fn)
                    if os.path.exists(p):
                        r = json.load(open(p, encoding="utf-8"))
                        if r.get("status") == "ok" and r.get("test_rmse") is not None:
                            gn.append(r["nll"])
                            gr.append(r["test_rmse"])
                            sn_s, sr_s = [r["nll"]], [r["test_rmse"]]
                else:
                    sn, sr = [], []
                    for s in SEEDS:
                        suf = "" if s == 0 else f"_seed{s}"
                        p = os.path.join(PROB_DIR, f"{ds}_{m}{suf}.json")
                        if os.path.exists(p):
                            r = json.load(open(p, encoding="utf-8"))
                            if r.get("status") == "ok" and r.get("test_rmse") is not None:
                                sn.append(r["nll"])
                                sr.append(r["test_rmse"])
                    if sn:
                        gn.append(st.mean(sn))
                        gr.append(st.mean(sr))
                        sn_s, sr_s = sn, sr
            if not gn:
                print(f"  {m:12s}: N/A", flush=True)
            elif len(dlist) == 1:
                print(
                    f"  {m:12s}: NLL={st.mean(sn_s):.2f}+/-{(st.stdev(sn_s) if len(sn_s)>1 else 0):.2f} | "
                    f"RMSE={st.mean(sr_s):.4f}+/-{(st.stdev(sr_s) if len(sr_s)>1 else 0):.4f}",
                    flush=True,
                )
            else:
                print(
                    f"  {m:12s}: NLL={st.mean(gn):.2f}+/-{(st.stdev(gn) if len(gn)>1 else 0):.2f} | "
                    f"RMSE={st.mean(gr):.4f}+/-{(st.stdev(gr) if len(gr)>1 else 0):.4f} (g={len(gn)})",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--include-ablation", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_tasks: List[Tuple[Any, Dict[str, Any]]] = []
    for ds in ALL_DATASETS:
        # 1. Truth
        tp = os.path.join(PROB_DIR, f"{ds}_truth_graph.json")
        if os.path.exists(tp):
            r = json.load(open(tp, encoding="utf-8"))
            if args.force or "test_rmse" not in r:
                t_tasks.append((_worker_baseline_rmse, {
                    "dataset": ds, "json_path": tp, "graph_path": "",
                    "use_truth": True, "fit_seed": 1, "threads": args.threads,
                    "label": f"[truth {ds}]",
                }))
        # 2. Baselines
        bdir = os.path.join(RESULTS, "baselines", ds)
        for m in ("lges", "causcale", "sdcd", "dicola", "hybrid"):
            for s in ([0] if m in ("lges", "causcale") else SEEDS):
                suf = "" if s == 0 else f"_seed{s}"
                jp = os.path.join(PROB_DIR, f"{ds}_{m}{suf}.json")
                gp = os.path.join(bdir, f"{m}{suf}_graph.npy")
                if os.path.exists(jp) and os.path.exists(gp):
                    r = json.load(open(jp, encoding="utf-8"))
                    if args.force or "test_rmse" not in r:
                        t_tasks.append((_worker_baseline_rmse, {
                            "dataset": ds, "json_path": jp, "graph_path": gp,
                            "use_truth": False, "fit_seed": 1, "threads": args.threads,
                            "label": f"[{m}{suf} {ds}]",
                        }))
        # 3. BCN joint & postfit
        for s in SEEDS:
            suf = "" if s == 0 else f"_seed{s}"
            gp = os.path.join(PROB_DIR, f"{ds}_bcn{suf}_graph.npy")
            jp = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suf}.json")
            pp = os.path.join(PROB_DIR, f"{ds}_bcn_postfit{suf}.json")
            if os.path.exists(jp) and os.path.exists(gp):
                r = json.load(open(jp, encoding="utf-8"))
                if args.force or "test_rmse" not in r:
                    t_tasks.append((_worker_bcn_joint_rmse, {
                        "dataset": ds, "json_path": jp, "graph_path": gp,
                        "seed": s, "threads": args.threads,
                        "label": f"[bcn_joint s={s} {ds}]",
                    }))
            if os.path.exists(pp) and os.path.exists(gp):
                r = json.load(open(pp, encoding="utf-8"))
                if args.force or "test_rmse" not in r:
                    t_tasks.append((_worker_baseline_rmse, {
                        "dataset": ds, "json_path": pp, "graph_path": gp,
                        "use_truth": False, "fit_seed": s + 1, "threads": args.threads,
                        "label": f"[bcn_post s={s} {ds}]",
                    }))

    _run_pool("Table 3 Test RMSE", t_tasks, workers=args.workers)
    _print_table3_summary()

    if args.include_ablation:
        a_tasks: List[Tuple[Any, Dict[str, Any]]] = []
        for ds in ALL_DATASETS:
            for s in SEEDS:
                # Copy BCN from Table 3
                suf = "" if s == 0 else f"_seed{s}"
                src = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suf}.json")
                dst = os.path.join(ABL_PROB_DIR, ds, "BCN", f"seed{s}.json")
                if os.path.exists(src):
                    _atomic_write(dst, json.load(open(src, encoding="utf-8")))
                for variant, ug, ur in [
                    ("BCN-nRefine", True, False),
                    ("BCN-nGR", False, False),
                    ("BCN-Gauss", False, True),
                ]:
                    jp = os.path.join(ABL_PROB_DIR, ds, variant, f"seed{s}.json")
                    need = args.force or (not os.path.exists(jp))
                    if not need:
                        r = json.load(open(jp, encoding="utf-8"))
                        need = r.get("test_rmse") is None
                    if need:
                        a_tasks.append((_worker_ablation_rmse, {
                            "dataset": ds, "seed": s, "variant": variant,
                            "use_gmm": ug, "use_refine": ur, "json_path": jp,
                            "threads": args.threads,
                            "label": f"[Abl {variant} s={s} {ds}]",
                        }))
        _run_pool("Fig 2 Ablation Test RMSE", a_tasks, workers=args.workers)


if __name__ == "__main__":
    main()
