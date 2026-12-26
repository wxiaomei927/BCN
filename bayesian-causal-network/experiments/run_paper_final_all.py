"""Unified, fully resumable runner for ALL final experiments required by 图.docx.

Phases (executed in order, every task skipped if valid JSON already exists):
  Phase 1 (STRICT SERIAL, torch_threads=0):
      Missing 4-group ablation structure runs + exact serial runtimes for Fig 2 & Fig 5:
        - Variants: BCN, BCN-Gauss (w/o GMM), BCN-nRefine (w/o Refine), BCN-nGR (w/o GR)
        - Datasets: light_tunnel, ecoli70, causcale_nl_1..5 (5 seeds each)
  Phase 2 (PARALLEL, workers=6, torch_threads=2):
      2A: Table 3 probability gap on causcale_nl_1..5
          (truth_graph, sdcd, hybrid, dicola, bcn_joint, bcn_postfit; 5 seeds each)
      2B: Fig 2 ablation 80/20 probability (NLL & RTC) across all 3 datasets x 4 variants
          (BCN reused directly from Table 3 results/probability/*_bcn_joint*.json)
  Phase 3 (PARALLEL, workers=6, torch_threads=2):
      Fig 3 structure sensitivity (F1, SHD, prec, rec, errors) across ALL 6 core
      hyperparameters x ALL 3 datasets (5 seeds; CauScale-NL 5 graphs x 5 seeds).
      Default points reuse Table 2 results/bcn/; t_prune=0 reuses BCN-nRefine.
  Phase 4 (PARALLEL, workers=6, torch_threads=2):
      Fig 3 parameter sensitivity (80/20 held-out NLL & RTC) across ALL 6 core
      hyperparameters x ALL 3 datasets (5 seeds; CauScale-NL 5 graphs x 5 seeds).
      Default points reuse Table 3 results/probability/; t_prune=0 reuses BCN-nRefine.

Usage:
    python experiments/run_paper_final_all.py [--workers 6] [--threads 2] [--phases 1,2,3,4]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import datetime as dt
import json
import os
import shutil
import statistics as st
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from paths import PROJECT_ROOT

RESULTS = os.path.join(PROJECT_ROOT, "results")
PROB_DIR = os.path.join(RESULTS, "probability")
ABL_DIR = os.path.join(RESULTS, "ablation")
ABL_PROB_DIR = os.path.join(RESULTS, "ablation_prob")
SENS_DIR = os.path.join(RESULTS, "sensitivity")
SENS_PROB_DIR = os.path.join(RESULTS, "sensitivity_prob")

ALL_DATASETS = [
    "light_tunnel",
    "ecoli70",
    "causcale_nl_1",
    "causcale_nl_2",
    "causcale_nl_3",
    "causcale_nl_4",
    "causcale_nl_5",
]
CAUSCALE_DATASETS = [f"causcale_nl_{k}" for k in range(1, 6)]
SEEDS = [0, 1, 2, 3, 4]

ABLATION_VARIANTS: Dict[str, Dict[str, Any]] = {
    "BCN": {},
    "BCN-Gauss": {"use_gmm": False},
    "BCN-nRefine": {"use_refine": False},
    "BCN-nGR": {"use_gmm": False, "use_refine": False},
}

SWEEPS: List[Tuple[str, List[Any]]] = [
    ("lam_g", [0.002, 0.005, 0.01, 0.03, 0.05]),
    ("gamma", [0.001, 0.003, 0.01, 0.03, 0.05]),
    ("n_components", [1, 2, 3, 4, 5]),
    ("lam_s", [0.0, 0.003, 0.01, 0.03, 0.05]),
    ("lam_c", [0.0, 0.02, 0.05, 0.10, 0.20]),
    ("t_prune", [0.0, 1.5, 2.0, 2.5, 3.0]),
]

ABL_CSV_FIELDS = [
    "variant", "dataset", "seed", "status", "shd", "shd_skel", "dir_err",
    "prec", "rec", "f1", "missing", "extra", "reversed", "n_edges_est",
    "n_edges_true", "runtime_sec",
]

TUNED_FILE = os.path.join(PROJECT_ROOT, "configs", "tuned.json")


def _ts() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _valid_json(path: str, required_keys: Tuple[str, ...]) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return False
        if data.get("status", "ok") not in ("ok", "not_applicable"):
            return False
        return all(k in data for k in required_keys)
    except Exception:
        return False


def _val_tag(val: Any) -> str:
    if isinstance(val, int):
        return str(val)
    return f"{float(val):g}"


def _load_tuned_defaults() -> Dict[str, Any]:
    if os.path.exists(TUNED_FILE):
        with open(TUNED_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _load_dataset_full(dataset: str):
    from datasets import load_causcale_nl, load_ecoli70, load_light_tunnel

    if dataset == "light_tunnel":
        x, w_dag, w_mec = load_light_tunnel()
        return x, w_dag, w_mec
    if dataset == "ecoli70":
        x, w_dag, w_mec, _ = load_ecoli70(seed=1)
        return x, w_dag, w_mec
    if dataset.startswith("causcale_nl_"):
        k = int(dataset.rsplit("_", 1)[-1])
        x, w_dag, w_mec = load_causcale_nl(k)
        return x, w_dag, w_mec
    raise ValueError(f"Unknown dataset: {dataset}")


def _make_cfg(seed: int, overrides: Dict[str, Any], torch_threads: int = 0):
    from bcn.train import BCNConfig

    defaults = _load_tuned_defaults()
    cfg = BCNConfig(seed=seed, torch_threads=torch_threads)
    merged = {**defaults, **overrides}
    for k, v in merged.items():
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown BCNConfig field: {k}")
        orig = getattr(cfg, k)
        if isinstance(orig, bool):
            setattr(cfg, k, bool(v))
        else:
            setattr(cfg, k, type(orig)(v))
    cfg.seed = seed
    cfg.torch_threads = torch_threads
    return cfg


def _set_worker_threads(threads: int) -> None:
    if threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        import torch
        torch.set_num_threads(threads)


# ---------------------------------------------------------------------------
# Top-level worker functions (Windows spawn-safe)
# ---------------------------------------------------------------------------

def _worker_struct(task: Dict[str, Any]) -> str:
    """Run one full-data BCN structure job and save metrics atomically."""
    _set_worker_threads(task["threads"])
    from bcn.train import train
    from datasets import evaluate
    from utils.metrics import error_breakdown

    dataset = task["dataset"]
    seed = task["seed"]
    out_path = task["out_path"]
    overrides = task["overrides"]

    x, _w_dag, w_mec = _load_dataset_full(dataset)
    cfg = _make_cfg(seed=seed, overrides=overrides, torch_threads=task["threads"])

    t0 = time.perf_counter()
    model = train(x, cfg)
    runtime = time.perf_counter() - t0

    m = evaluate(model.graph, w_mec)
    b = error_breakdown(model.graph, w_mec)
    rec = {
        "status": "ok",
        "dataset": dataset,
        "seed": seed,
        "runtime": round(runtime, 4),
        "n_edges_est": float(m["n_edges_est"]),
        "n_edges_true": float(m["n_edges_true"]),
        "shd": float(m["shd"]),
        "shd_skel": float(m["shd_skel"]),
        "dir_err": float(m["dir_err"]),
        "prec": float(m["prec"]),
        "rec": float(m["rec"]),
        "f1": float(m["f1"]),
        **{k: int(v) for k, v in b.items()},
        "stage_times": dict(model.stage_times),
        "config": {k: v for k, v in vars(cfg).items()},
    }
    if "tag" in task:
        rec["tag"] = task["tag"]
    _atomic_write_json(out_path, rec)
    return (
        f"{task.get('label', dataset)} seed={seed} "
        f"F1={rec['f1']:.4f} SHD={rec['shd']:.0f} "
        f"(m={rec['missing']} e={rec['extra']} r={rec['reversed']}) {runtime:.1f}s"
    )


def _worker_prob_baseline(task: Dict[str, Any]) -> str:
    """Fit shared Neural ANM + 3-GMM CPD on one saved graph (80/20 split)."""
    _set_worker_threads(task["threads"])
    from bcn.cpd import evaluate_probability

    dataset = task["dataset"]
    out_path = task["out_path"]
    graph_path = task["graph_path"]
    use_truth = task.get("use_truth", False)

    x, w_dag, _w_mec = _load_dataset_full(dataset)
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]

    graph = w_dag if use_truth else np.load(graph_path)
    t0 = time.perf_counter()
    res = evaluate_probability(
        x_fit, graph, x_test,
        steps=600, hidden=32, n_components=3, lr=0.01,
        use_skip=True, seed=1, torch_threads=task["threads"],
    )
    dt_sec = time.perf_counter() - t0
    res["graph"] = f"{dataset}_W_dag.npy" if use_truth else os.path.basename(graph_path)
    res["fit_runtime"] = round(dt_sec, 3)
    _atomic_write_json(out_path, res)
    nll_s = f"{res['nll']:.4f}" if res["nll"] is not None else "N/A"
    tc_s = f"{res['residual_tc']:.2f}" if res["residual_tc"] is not None else "N/A"
    return f"{task['label']} NLL={nll_s} RTC={tc_s} ({dt_sec:.1f}s)"


def _worker_prob_bcn_table3(task: Dict[str, Any]) -> str:
    """Train BCN on 80% split and evaluate both joint and postfit NLL/RTC."""
    _set_worker_threads(task["threads"])
    from bcn.cpd import evaluate_probability
    from bcn.train import train

    dataset = task["dataset"]
    seed = task["seed"]
    joint_path = task["joint_path"]
    post_path = task["post_path"]
    graph_path = task["graph_path"]

    x, _w_dag, _w_mec = _load_dataset_full(dataset)
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]

    cfg = _make_cfg(seed=seed, overrides={}, torch_threads=task["threads"])
    t0 = time.perf_counter()
    model = train(x_fit, cfg)
    train_sec = time.perf_counter() - t0
    graph = model.graph

    os.makedirs(os.path.dirname(os.path.abspath(graph_path)), exist_ok=True)
    np.save(graph_path, graph.astype(np.int8))

    joint = evaluate_probability(x_fit, graph, x_test, anm=model.anm, use_gmm=True)
    joint["seed"] = seed
    joint["graph"] = os.path.basename(graph_path)
    joint["train_runtime"] = round(train_sec, 3)
    _atomic_write_json(joint_path, joint)

    post = evaluate_probability(
        x_fit, graph, x_test,
        steps=600, hidden=32, n_components=3, lr=0.01,
        use_skip=True, seed=seed + 1, torch_threads=task["threads"],
    )
    post["seed"] = seed
    post["graph"] = os.path.basename(graph_path)
    _atomic_write_json(post_path, post)

    return (
        f"{dataset} BCN seed={seed} joint NLL={joint['nll']:.4f} RTC={joint['residual_tc']:.2f} | "
        f"post NLL={post['nll']:.4f} RTC={post['residual_tc']:.2f} ({train_sec:.1f}s)"
    )


def _worker_prob_bcn_variant(task: Dict[str, Any]) -> str:
    """Train one BCN ablation/sensitivity variant on 80% split and evaluate NLL/RTC."""
    _set_worker_threads(task["threads"])
    from bcn.cpd import evaluate_probability
    from bcn.train import train

    dataset = task["dataset"]
    seed = task["seed"]
    out_path = task["out_path"]
    overrides = task["overrides"]

    x, _w_dag, _w_mec = _load_dataset_full(dataset)
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]

    cfg = _make_cfg(seed=seed, overrides=overrides, torch_threads=task["threads"])
    t0 = time.perf_counter()
    model = train(x_fit, cfg)
    train_sec = time.perf_counter() - t0

    res = evaluate_probability(
        x_fit, model.graph, x_test, anm=model.anm, use_gmm=cfg.use_gmm
    )
    res["dataset"] = dataset
    res["seed"] = seed
    res["use_gmm"] = cfg.use_gmm
    res["train_runtime"] = round(train_sec, 3)
    res["config"] = {k: v for k, v in vars(cfg).items()}
    if "tag" in task:
        res["tag"] = task["tag"]
    _atomic_write_json(out_path, res)
    return (
        f"{task['label']} seed={seed} NLL={res['nll']:.4f} "
        f"RTC={res['residual_tc']:.2f} ({train_sec:.1f}s)"
    )


# ---------------------------------------------------------------------------
# Phase runners
# ---------------------------------------------------------------------------

def _write_ablation_summary_csv(dataset: str) -> None:
    rows = []
    for variant in ABLATION_VARIANTS:
        for seed in SEEDS:
            p = os.path.join(ABL_DIR, dataset, variant, f"seed{seed}.json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                res = json.load(f)
            row = {
                "variant": variant,
                "dataset": dataset,
                "seed": seed,
                "status": res.get("status", "ok"),
                "runtime_sec": round(float(res.get("runtime", 0.0)), 4),
            }
            for k in ("shd", "shd_skel", "dir_err", "prec", "rec", "f1",
                      "missing", "extra", "reversed", "n_edges_est", "n_edges_true"):
                row[k] = res.get(k, "")
            rows.append(row)
    csv_path = os.path.join(ABL_DIR, dataset, "summary.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ABL_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def run_phase1_serial_ablation() -> None:
    """Phase 1: STRICT SERIAL 4-group ablation structures + exact Fig 5 runtimes."""
    _log("=== PHASE 1: STRICT SERIAL 4-group ablation (Fig 2 structure + Fig 5 runtime) ===")
    todo: List[Dict[str, Any]] = []
    reused = 0

    # Order fast datasets first, then CauScale-NL (fast variants first)
    variant_order = ["BCN", "BCN-nRefine", "BCN-nGR", "BCN-Gauss"]
    for ds in ALL_DATASETS:
        for variant in variant_order:
            for seed in SEEDS:
                out_path = os.path.join(ABL_DIR, ds, variant, f"seed{seed}.json")
                if _valid_json(out_path, ("f1", "shd", "runtime")):
                    reused += 1
                    continue
                if variant == "BCN":
                    src = os.path.join(RESULTS, "bcn", ds, f"seed{seed}.json")
                    if _valid_json(src, ("f1", "shd", "runtime")):
                        os.makedirs(os.path.dirname(out_path), exist_ok=True)
                        with open(src, encoding="utf-8") as f:
                            rec = json.load(f)
                        rec["status"] = "ok"
                        _atomic_write_json(out_path, rec)
                        reused += 1
                        continue
                todo.append({
                    "dataset": ds,
                    "seed": seed,
                    "out_path": out_path,
                    "overrides": dict(ABLATION_VARIANTS[variant]),
                    "threads": 0,  # strict serial default threads, identical to Fig 4!
                    "label": f"[P1 {variant} {ds}]",
                    "tag": variant,
                })

    _log(f"Phase 1: {reused} cached/reused, {len(todo)} serial runs remaining.")
    t_start = time.perf_counter()
    for i, task in enumerate(todo, 1):
        msg = _worker_struct(task)
        elapsed = time.perf_counter() - t_start
        eta = (elapsed / i) * (len(todo) - i)
        _log(f"  ({i}/{len(todo)}, ETA {eta/60:.1f}m) {msg}")
        _write_ablation_summary_csv(task["dataset"])

    for ds in ALL_DATASETS:
        _write_ablation_summary_csv(ds)
    _log("=== PHASE 1 COMPLETE ===")


def _run_parallel_pool(
    phase_name: str,
    tasks: List[Tuple[Any, Dict[str, Any]]],
    workers: int,
) -> None:
    if not tasks:
        _log(f"{phase_name}: 0 tasks to run (all cached).")
        return
    _log(f"{phase_name}: launching {len(tasks)} tasks across {workers} workers...")
    t0 = time.perf_counter()
    done = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(fn, t): t for fn, t in tasks}
        for fut in as_completed(fut_map):
            task = fut_map[fut]
            done += 1
            try:
                msg = fut.result()
                elapsed = time.perf_counter() - t0
                eta = (elapsed / done) * (len(tasks) - done)
                _log(f"  ({done}/{len(tasks)}, ETA {eta/60:.1f}m) {msg}")
            except Exception as exc:
                failed += 1
                _log(f"  [ERROR] ({done}/{len(tasks)}) {task.get('label', task)}: {exc}")
                traceback.print_exc()
    if failed:
        raise RuntimeError(f"{phase_name} had {failed} failed tasks!")


def run_phase2_probability(workers: int, threads: int) -> None:
    """Phase 2: Table 3 CauScale-NL probability + Fig 2 ablation 80/20 probability."""
    _log("=== PHASE 2A: Table 3 CauScale-NL probability (baselines + truth + BCN) ===")
    tasks_2a: List[Tuple[Any, Dict[str, Any]]] = []
    reused_2a = 0

    for ds in CAUSCALE_DATASETS:
        # 1. Ground-truth DAG reference
        truth_out = os.path.join(PROB_DIR, f"{ds}_truth_graph.json")
        if _valid_json(truth_out, ("nll", "residual_tc")):
            reused_2a += 1
        else:
            tasks_2a.append((_worker_prob_baseline, {
                "dataset": ds,
                "graph_path": "",
                "use_truth": True,
                "out_path": truth_out,
                "threads": threads,
                "label": f"[P2A truth {ds}]",
            }))

        # 2. Baselines with saved graphs (sdcd, hybrid, dicola)
        base_dir = os.path.join(RESULTS, "baselines", ds)
        for method in ("sdcd", "hybrid", "dicola"):
            for seed in SEEDS:
                suffix = "" if seed == 0 else f"_seed{seed}"
                gpath = os.path.join(base_dir, f"{method}{suffix}_graph.npy")
                if not os.path.exists(gpath):
                    continue
                out_path = os.path.join(PROB_DIR, f"{ds}_{method}{suffix}.json")
                if _valid_json(out_path, ("nll", "residual_tc")):
                    reused_2a += 1
                else:
                    tasks_2a.append((_worker_prob_baseline, {
                        "dataset": ds,
                        "graph_path": gpath,
                        "use_truth": False,
                        "out_path": out_path,
                        "threads": threads,
                        "label": f"[P2A {method}{suffix} {ds}]",
                    }))

        # 3. BCN joint + postfit on 80/20 split
        for seed in SEEDS:
            suffix = "" if seed == 0 else f"_seed{seed}"
            joint_path = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suffix}.json")
            post_path = os.path.join(PROB_DIR, f"{ds}_bcn_postfit{suffix}.json")
            graph_path = os.path.join(PROB_DIR, f"{ds}_bcn{suffix}_graph.npy")
            if (
                _valid_json(joint_path, ("nll", "residual_tc"))
                and _valid_json(post_path, ("nll", "residual_tc"))
            ):
                reused_2a += 1
            else:
                tasks_2a.append((_worker_prob_bcn_table3, {
                    "dataset": ds,
                    "seed": seed,
                    "joint_path": joint_path,
                    "post_path": post_path,
                    "graph_path": graph_path,
                    "threads": threads,
                    "label": f"[P2A BCN {ds} seed={seed}]",
                }))

    _log(f"Phase 2A: {reused_2a} cached, {len(tasks_2a)} to run.")
    _run_parallel_pool("Phase 2A (Table 3 CauScale-NL prob)", tasks_2a, workers)

    _log("=== PHASE 2B: Fig 2 ablation 80/20 probability (all 3 datasets x 4 variants) ===")
    tasks_2b: List[Tuple[Any, Dict[str, Any]]] = []
    reused_2b = 0

    for ds in ALL_DATASETS:
        for variant in ("BCN", "BCN-Gauss", "BCN-nRefine", "BCN-nGR"):
            for seed in SEEDS:
                out_path = os.path.join(ABL_PROB_DIR, ds, variant, f"seed{seed}.json")
                if _valid_json(out_path, ("nll", "residual_tc")):
                    reused_2b += 1
                    continue
                if variant == "BCN":
                    suffix = "" if seed == 0 else f"_seed{seed}"
                    src = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suffix}.json")
                    if _valid_json(src, ("nll", "residual_tc")):
                        os.makedirs(os.path.dirname(out_path), exist_ok=True)
                        shutil.copy2(src, out_path)
                        reused_2b += 1
                        continue
                tasks_2b.append((_worker_prob_bcn_variant, {
                    "dataset": ds,
                    "seed": seed,
                    "out_path": out_path,
                    "overrides": dict(ABLATION_VARIANTS[variant]),
                    "threads": threads,
                    "label": f"[P2B {variant} {ds}]",
                    "tag": variant,
                }))

    _log(f"Phase 2B: {reused_2b} cached/reused, {len(tasks_2b)} to run.")
    _run_parallel_pool("Phase 2B (Fig 2 ablation prob)", tasks_2b, workers)
    _log("=== PHASE 2 COMPLETE ===")


def _sensitivity_overrides(param: str, val: Any) -> Dict[str, Any]:
    ov: Dict[str, Any] = {param: val}
    if param == "t_prune" and float(val) == 0.0:
        ov["use_refine"] = False
    if param == "lam_c" and float(val) == 0.0:
        ov["use_local_hsic"] = False
    return ov


def _write_sensitivity_summary(mode: str) -> None:
    """Aggregate per-run sensitivity JSONs into a clean summary JSON."""
    base_dir = SENS_DIR if mode == "structure" else SENS_PROB_DIR
    out_file = os.path.join(SENS_DIR, f"summary_{mode}.json")
    defaults = _load_tuned_defaults()
    summary: Dict[str, Any] = {"mode": mode, "datasets": {}}

    dataset_groups = [
        ("light_tunnel", ["light_tunnel"]),
        ("ecoli70", ["ecoli70"]),
        ("causcale_nl", CAUSCALE_DATASETS),
    ]

    for group_name, ds_list in dataset_groups:
        group_res: Dict[str, List[Dict[str, Any]]] = {}
        for param, values in SWEEPS:
            p_rows = []
            for val in values:
                vtag = _val_tag(val)
                per_graph_metrics = []
                for ds in ds_list:
                    seed_recs = []
                    for seed in SEEDS:
                        p = os.path.join(base_dir, ds, f"{param}_{vtag}", f"seed{seed}.json")
                        if os.path.exists(p):
                            with open(p, encoding="utf-8") as f:
                                seed_recs.append(json.load(f))
                    if seed_recs:
                        if mode == "structure":
                            per_graph_metrics.append({
                                "f1": st.mean(r["f1"] for r in seed_recs),
                                "shd": st.mean(r["shd"] for r in seed_recs),
                                "prec": st.mean(r["prec"] for r in seed_recs),
                                "rec": st.mean(r["rec"] for r in seed_recs),
                                "n_seeds": len(seed_recs),
                                "seed_f1s": [r["f1"] for r in seed_recs],
                                "seed_shds": [r["shd"] for r in seed_recs],
                            })
                        else:
                            per_graph_metrics.append({
                                "nll": st.mean(r["nll"] for r in seed_recs),
                                "rtc": st.mean(r["residual_tc"] for r in seed_recs),
                                "n_seeds": len(seed_recs),
                                "seed_nlls": [r["nll"] for r in seed_recs],
                                "seed_rtcs": [r["residual_tc"] for r in seed_recs],
                            })
                is_default = (
                    float(defaults.get(param, -999)) == float(val)
                    if param in defaults
                    else False
                )
                row: Dict[str, Any] = {
                    "value": val,
                    "is_default": is_default,
                    "n_graphs": len(per_graph_metrics),
                }
                if per_graph_metrics:
                    if len(ds_list) == 1:
                        g0 = per_graph_metrics[0]
                        if mode == "structure":
                            row["f1"] = round(g0["f1"], 4)
                            row["f1_std"] = round(st.stdev(g0["seed_f1s"]), 4) if len(g0["seed_f1s"]) > 1 else 0.0
                            row["shd"] = round(g0["shd"], 1)
                            row["shd_std"] = round(st.stdev(g0["seed_shds"]), 1) if len(g0["seed_shds"]) > 1 else 0.0
                        else:
                            row["nll"] = round(g0["nll"], 4)
                            row["nll_std"] = round(st.stdev(g0["seed_nlls"]), 4) if len(g0["seed_nlls"]) > 1 else 0.0
                            row["rtc"] = round(g0["rtc"], 2)
                            row["rtc_std"] = round(st.stdev(g0["seed_rtcs"]), 2) if len(g0["seed_rtcs"]) > 1 else 0.0
                    else:
                        if mode == "structure":
                            f1s = [g["f1"] for g in per_graph_metrics]
                            shds = [g["shd"] for g in per_graph_metrics]
                            row["f1"] = round(st.mean(f1s), 4)
                            row["f1_std"] = round(st.stdev(f1s), 4) if len(f1s) > 1 else 0.0
                            row["shd"] = round(st.mean(shds), 1)
                            row["shd_std"] = round(st.stdev(shds), 1) if len(shds) > 1 else 0.0
                        else:
                            nlls = [g["nll"] for g in per_graph_metrics]
                            rtcs = [g["rtc"] for g in per_graph_metrics]
                            row["nll"] = round(st.mean(nlls), 4)
                            row["nll_std"] = round(st.stdev(nlls), 4) if len(nlls) > 1 else 0.0
                            row["rtc"] = round(st.mean(rtcs), 2)
                            row["rtc_std"] = round(st.stdev(rtcs), 2) if len(rtcs) > 1 else 0.0
                p_rows.append(row)
            group_res[param] = p_rows
        summary["datasets"][group_name] = group_res
    _atomic_write_json(out_file, summary)
    _log(f"Updated {out_file}")


def run_phase3_sensitivity_structure(
    workers: int, threads: int, param_filter: Optional[set] = None
) -> None:
    """Phase 3: Fig 3 structure sensitivity across selected hyperparameters x ALL 3 datasets."""
    active_sweeps = [
        (p, vals) for p, vals in SWEEPS if param_filter is None or p in param_filter
    ]
    _log(f"=== PHASE 3: Fig 3 STRUCTURE sensitivity ({[p for p, _ in active_sweeps]}) ===")
    defaults = _load_tuned_defaults()

    # Run dataset by dataset (light_tunnel -> ecoli70 -> causcale_nl_1..5) so fast datasets finish early
    groups = [
        ("light_tunnel", ["light_tunnel"]),
        ("ecoli70", ["ecoli70"]),
        ("causcale_nl", CAUSCALE_DATASETS),
    ]
    for gname, ds_list in groups:
        tasks: List[Tuple[Any, Dict[str, Any]]] = []
        reused = 0
        for ds in ds_list:
            for param, values in active_sweeps:
                for val in values:
                    vtag = _val_tag(val)
                    is_default = float(defaults.get(param, -999)) == float(val)
                    is_norefine = (param == "t_prune" and float(val) == 0.0)
                    for seed in SEEDS:
                        out_path = os.path.join(SENS_DIR, ds, f"{param}_{vtag}", f"seed{seed}.json")
                        if _valid_json(out_path, ("f1", "shd")):
                            reused += 1
                            continue
                        if is_default:
                            src = os.path.join(RESULTS, "bcn", ds, f"seed{seed}.json")
                            if _valid_json(src, ("f1", "shd")):
                                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                                shutil.copy2(src, out_path)
                                reused += 1
                                continue
                        if is_norefine:
                            src = os.path.join(ABL_DIR, ds, "BCN-nRefine", f"seed{seed}.json")
                            if _valid_json(src, ("f1", "shd")):
                                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                                shutil.copy2(src, out_path)
                                reused += 1
                                continue
                        tasks.append((_worker_struct, {
                            "dataset": ds,
                            "seed": seed,
                            "out_path": out_path,
                            "overrides": _sensitivity_overrides(param, val),
                            "threads": threads,
                            "label": f"[P3 {ds} {param}={vtag}]",
                            "tag": f"{param}={vtag}",
                        }))
        _log(f"Phase 3 [{gname}]: {reused} cached/reused, {len(tasks)} to run.")
        _run_parallel_pool(f"Phase 3 [{gname}]", tasks, workers)
        _write_sensitivity_summary("structure")
    _log("=== PHASE 3 COMPLETE ===")


def run_phase4_sensitivity_prob(workers: int, threads: int) -> None:
    """Phase 4: Fig 3 parameter sensitivity (80/20 NLL & RTC) across ALL 6 hyperparams x 3 datasets."""
    _log("=== PHASE 4: Fig 3 ALL-6-hyperparameter PARAMETER sensitivity (3 datasets) ===")
    defaults = _load_tuned_defaults()

    groups = [
        ("light_tunnel", ["light_tunnel"]),
        ("ecoli70", ["ecoli70"]),
        ("causcale_nl", CAUSCALE_DATASETS),
    ]
    for gname, ds_list in groups:
        tasks: List[Tuple[Any, Dict[str, Any]]] = []
        reused = 0
        for ds in ds_list:
            for param, values in SWEEPS:
                for val in values:
                    vtag = _val_tag(val)
                    is_default = float(defaults.get(param, -999)) == float(val)
                    is_norefine = (param == "t_prune" and float(val) == 0.0)
                    for seed in SEEDS:
                        out_path = os.path.join(SENS_PROB_DIR, ds, f"{param}_{vtag}", f"seed{seed}.json")
                        if _valid_json(out_path, ("nll", "residual_tc")):
                            reused += 1
                            continue
                        if is_default:
                            suffix = "" if seed == 0 else f"_seed{seed}"
                            src = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suffix}.json")
                            if _valid_json(src, ("nll", "residual_tc")):
                                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                                shutil.copy2(src, out_path)
                                reused += 1
                                continue
                        if is_norefine:
                            src = os.path.join(ABL_PROB_DIR, ds, "BCN-nRefine", f"seed{seed}.json")
                            if _valid_json(src, ("nll", "residual_tc")):
                                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                                shutil.copy2(src, out_path)
                                reused += 1
                                continue
                        tasks.append((_worker_prob_bcn_variant, {
                            "dataset": ds,
                            "seed": seed,
                            "out_path": out_path,
                            "overrides": _sensitivity_overrides(param, val),
                            "threads": threads,
                            "label": f"[P4 {ds} {param}={vtag}]",
                            "tag": f"{param}={vtag}",
                        }))
        _log(f"Phase 4 [{gname}]: {reused} cached/reused, {len(tasks)} to run.")
        _run_parallel_pool(f"Phase 4 [{gname}]", tasks, workers)
        _write_sensitivity_summary("prob")
    _log("=== PHASE 4 COMPLETE ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6,
                        help="parallel worker processes for non-timing phases (2,3,4)")
    parser.add_argument("--threads", type=int, default=2,
                        help="PyTorch CPU threads per worker process in parallel phases")
    parser.add_argument("--phases", default="1,2,3,4",
                        help="comma-separated phases to execute (1,2,3,4)")
    parser.add_argument("--params", default="",
                        help="optional comma-separated hyperparameter subset for Phase 3 (default: all)")
    args = parser.parse_args()

    phases = {int(p.strip()) for p in args.phases.split(",") if p.strip()}
    param_filter = (
        {p.strip() for p in args.params.split(",") if p.strip()}
        if args.params.strip()
        else None
    )
    _log(f"Starting run_paper_final_all.py | phases={sorted(phases)} params={sorted(param_filter) if param_filter else 'all'} workers={args.workers} threads={args.threads}")

    t_all = time.perf_counter()
    if 1 in phases:
        run_phase1_serial_ablation()
    if 2 in phases:
        run_phase2_probability(workers=args.workers, threads=args.threads)
    if 3 in phases:
        run_phase3_sensitivity_structure(workers=args.workers, threads=args.threads, param_filter=param_filter)
    if 4 in phases:
        run_phase4_sensitivity_prob(workers=args.workers, threads=args.threads)

    _log(f"ALL REQUESTED PHASES FINISHED in {(time.perf_counter() - t_all)/3600:.2f} hours.")


if __name__ == "__main__":
    main()
