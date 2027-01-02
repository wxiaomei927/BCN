"""Full consistent refresh of all BCN experiments under Scheme B:
  - Stage 2 initial DAG extraction threshold w_thr = 0.05
  - Stage 3 skeleton-preserving topological block orientation refinement
  - Global methodology hyperparameters unchanged:
      lam_g=0.01, gamma=0.01, n_components=3, lam_s=0.01, lam_c=0.05, t_prune=2.0

Phases (fully resumable via scheme tag "B_wthr005_order"):
  1. Strictly serial CPU runs (torch_threads=0, identical to Fig 4 / Fig 5 timing):
     4 ablation variants (BCN-nGR, BCN-Gauss, BCN-nRefine, BCN) x 7 datasets x 5 seeds (140 runs).
     Populates results/ablation/, results/bcn/, and matching default/boundary points in
     results/sensitivity/ (gamma_0.01, n_components_3, t_prune_2, t_prune_0).
  2. Full-core parallel 80/20 held-out probability evaluation (workers=6, threads=4 -> 24 cores):
     4 ablation variants x 7 datasets x 5 seeds (140 runs).
     Populates results/ablation_prob/ and results/probability/{ds}_bcn_joint*.json.
     Immediately renders interim Fig 2, Fig 4, Fig 5, Fig 6 & Excel workbook upon completion.
  3. Full-core parallel hyperparameter sensitivity sweeps for Fig 3 (workers=10, threads=2 -> 20 cores):
     gamma in {0.001, 0.003, 0.03, 0.05}, n_components in {1, 2, 4, 5}, t_prune in {1.5, 2.5, 3.0}
     x 7 datasets x 5 seeds (385 runs).
  4. Final rendering of all paper figures (fig2, fig3, fig4, fig5, fig6) & Excel workbook,
     followed by a complete final summary table across all 3 datasets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import statistics as st
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from paths import PROJECT_ROOT

RESULTS = os.path.join(PROJECT_ROOT, "results")
BCN_DIR = os.path.join(RESULTS, "bcn")
ABL_DIR = os.path.join(RESULTS, "ablation")
ABL_PROB_DIR = os.path.join(RESULTS, "ablation_prob")
PROB_DIR = os.path.join(RESULTS, "probability")
SENS_DIR = os.path.join(RESULTS, "sensitivity")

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
TARGET_GAMMA = 0.01
TARGET_W_THR = 0.05
SCHEME_TAG = "B_wthr005_order"

ABLATION_SPECS = [
    ("BCN-nGR", False, False),
    ("BCN-Gauss", False, True),
    ("BCN-nRefine", True, False),
    ("BCN", True, True),
]


def _atomic_write(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _is_done_scheme_b(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        rec = json.load(open(path, encoding="utf-8"))
        cfg = rec.get("config", {})
        return (
            rec.get("status", "ok") == "ok"
            and rec.get("scheme") == SCHEME_TAG
            and abs(float(cfg.get("w_thr", -1.0)) - TARGET_W_THR) < 1e-9
        )
    except Exception:
        return False


def _load_dataset(ds: str) -> Tuple[np.ndarray, np.ndarray]:
    data_dir = os.path.join(PROJECT_ROOT, "data", ds)
    x = np.load(os.path.join(data_dir, "X.npy"))
    w_truth = np.load(os.path.join(data_dir, "W_truth.npy"))
    return x, w_truth


def _set_worker_threads(threads: int) -> None:
    if threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        import torch
        torch.set_num_threads(threads)


def _mirror_phase1_outputs(ds: str, v_name: str, s: int, rec: Dict[str, Any]) -> None:
    if v_name == "BCN":
        _atomic_write(os.path.join(BCN_DIR, ds, f"seed{s}.json"), rec)
        for pdir, tag in [
            ("gamma_0.01", "gamma=0.01"),
            ("n_components_3", "n_components=3"),
            ("t_prune_2", "t_prune=2"),
        ]:
            srec = dict(rec, tag=tag)
            _atomic_write(os.path.join(SENS_DIR, ds, pdir, f"seed{s}.json"), srec)
    elif v_name == "BCN-nRefine":
        srec = dict(rec, tag="t_prune=0")
        _atomic_write(os.path.join(SENS_DIR, ds, "t_prune_0", f"seed{s}.json"), srec)


def _run_phase1_serial(force: bool) -> None:
    from bcn.train import BCNConfig, train
    from utils.evaluate import shd_and_prf
    from utils.metrics import error_breakdown

    print("\n" + "=" * 78, flush=True)
    print(f"PHASE 1: Strictly Serial CPU Structure & Timing ({SCHEME_TAG}, 140 runs)", flush=True)
    print("=" * 78, flush=True)

    total = len(ALL_DATASETS) * len(ABLATION_SPECS) * len(SEEDS)
    idx = 0
    t_phase = time.perf_counter()

    for ds in ALL_DATASETS:
        x, w_truth = _load_dataset(ds)
        for v_name, use_gmm, use_refine in ABLATION_SPECS:
            for s in SEEDS:
                idx += 1
                abl_path = os.path.join(ABL_DIR, ds, v_name, f"seed{s}.json")
                if not force and _is_done_scheme_b(abl_path):
                    rec = json.load(open(abl_path, encoding="utf-8"))
                    _mirror_phase1_outputs(ds, v_name, s, rec)
                    if idx % 20 == 0 or idx == total:
                        print(f"  [P1 {idx:3d}/{total}] SKIP (cached {SCHEME_TAG}): {ds}/{v_name}/seed{s}", flush=True)
                    continue

                cfg = BCNConfig(
                    gamma=TARGET_GAMMA,
                    w_thr=TARGET_W_THR,
                    seed=s,
                    torch_threads=0,
                    use_gmm=use_gmm,
                    use_refine=use_refine,
                )
                t0 = time.perf_counter()
                model = train(x, cfg)
                dt = time.perf_counter() - t0

                m = shd_and_prf(model.graph, w_truth)
                m.update(error_breakdown(model.graph, w_truth))
                rec = {
                    "scheme": SCHEME_TAG,
                    "dataset": ds,
                    "seed": s,
                    "runtime": dt,
                    "n_edges_est": int(m["n_edges_est"]),
                    "n_edges_true": int(m["n_edges_true"]),
                    "shd": int(m["shd"]),
                    "shd_skel": int(m["shd_skel"]),
                    "dir_err": int(m["dir_err"]),
                    "prec": float(m["prec"]),
                    "rec": float(m["rec"]),
                    "f1": float(m["f1"]),
                    "missing": int(m["missing"]),
                    "extra": int(m["extra"]),
                    "reversed": int(m["reversed"]),
                    "lost_directed": int(m["lost_directed"]),
                    "stage_times": model.stage_times,
                    "config": {k: v for k, v in vars(cfg).items()},
                    "status": "ok",
                }
                _atomic_write(abl_path, rec)
                _mirror_phase1_outputs(ds, v_name, s, rec)

                elapsed_min = (time.perf_counter() - t_phase) / 60.0
                print(
                    f"  [P1 {idx:3d}/{total} | {elapsed_min:5.1f}m] {ds:14s} {v_name:11s} s={s}: "
                    f"F1={rec['f1']:.4f} SHD={rec['shd']:3d} rt={dt:6.1f}s",
                    flush=True,
                )


def _worker_phase2_prob(task: Dict[str, Any]) -> str:
    _set_worker_threads(task["threads"])
    from bcn.cpd import evaluate_probability
    from bcn.train import BCNConfig, train

    ds = task["dataset"]
    v_name = task["variant"]
    s = task["seed"]
    x, _ = _load_dataset(ds)
    split = int(0.8 * x.shape[0])
    xf, xt = x[:split], x[split:]

    cfg = BCNConfig(
        gamma=TARGET_GAMMA,
        w_thr=TARGET_W_THR,
        seed=s,
        torch_threads=task["threads"],
        use_gmm=task["use_gmm"],
        use_refine=task["use_refine"],
    )
    t0 = time.perf_counter()
    model = train(xf, cfg)
    res = evaluate_probability(xf, model.graph, xt, anm=model.anm, use_gmm=cfg.use_gmm)
    dt = time.perf_counter() - t0

    res["scheme"] = SCHEME_TAG
    res["dataset"] = ds
    res["seed"] = s
    res["use_gmm"] = cfg.use_gmm
    res["tag"] = v_name
    res["train_runtime"] = round(dt, 3)
    res["config"] = {k: v for k, v in vars(cfg).items()}

    out_path = os.path.join(ABL_PROB_DIR, ds, v_name, f"seed{s}.json")
    _atomic_write(out_path, res)

    if v_name == "BCN":
        suf = "" if s == 0 else f"_seed{s}"
        g_name = f"{ds}_bcn{suf}_graph.npy"
        g_path = os.path.join(PROB_DIR, g_name)
        os.makedirs(PROB_DIR, exist_ok=True)
        np.save(g_path, np.asarray(model.graph, dtype=np.int8))
        p_rec = dict(res)
        p_rec["graph"] = g_name
        _atomic_write(os.path.join(PROB_DIR, f"{ds}_bcn_joint{suf}.json"), p_rec)

    return f"{ds}/{v_name}/s={s}: NLL={res['nll']:.2f} RMSE={res['test_rmse']:.4f} ({dt:.1f}s)"


def _run_phase2_prob(workers: int, threads: int, force: bool) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"PHASE 2: Full-Core 80/20 Probability Eval ({SCHEME_TAG}, workers={workers}, threads={threads})", flush=True)
    print("=" * 78, flush=True)

    tasks: List[Dict[str, Any]] = []
    for ds in ALL_DATASETS:
        for v_name, use_gmm, use_refine in ABLATION_SPECS:
            for s in SEEDS:
                out_path = os.path.join(ABL_PROB_DIR, ds, v_name, f"seed{s}.json")
                if not force and _is_done_scheme_b(out_path):
                    if v_name == "BCN":
                        suf = "" if s == 0 else f"_seed{s}"
                        p_path = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suf}.json")
                        if not _is_done_scheme_b(p_path):
                            rec = json.load(open(out_path, encoding="utf-8"))
                            rec["graph"] = f"{ds}_bcn{suf}_graph.npy"
                            _atomic_write(p_path, rec)
                    continue
                tasks.append({
                    "dataset": ds, "variant": v_name, "seed": s,
                    "use_gmm": use_gmm, "use_refine": use_refine, "threads": threads,
                })

    print(f"  Phase 2 tasks to run: {len(tasks)}", flush=True)
    if not tasks:
        return
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fmap = {ex.submit(_worker_phase2_prob, t): t for t in tasks}
        for fut in as_completed(fmap):
            done += 1
            msg = fut.result()
            if done <= 6 or done % 10 == 0 or done == len(tasks):
                print(f"  [P2 {done:3d}/{len(tasks)} | {(time.perf_counter()-t0)/60:5.1f}m] {msg}", flush=True)


def _worker_phase3_sens(task: Dict[str, Any]) -> str:
    _set_worker_threads(task["threads"])
    from bcn.train import BCNConfig, train
    from utils.evaluate import shd_and_prf
    from utils.metrics import error_breakdown

    ds = task["dataset"]
    param = task["param"]
    val = task["value"]
    vtag = task["vtag"]
    s = task["seed"]
    x, w_truth = _load_dataset(ds)

    kwargs: Dict[str, Any] = {
        "gamma": TARGET_GAMMA,
        "w_thr": TARGET_W_THR,
        "seed": s,
        "torch_threads": task["threads"],
    }
    kwargs[param] = val
    cfg = BCNConfig(**kwargs)

    t0 = time.perf_counter()
    model = train(x, cfg)
    dt = time.perf_counter() - t0

    m = shd_and_prf(model.graph, w_truth)
    m.update(error_breakdown(model.graph, w_truth))
    rec = {
        "scheme": SCHEME_TAG,
        "status": "ok",
        "dataset": ds,
        "seed": s,
        "runtime": round(dt, 4),
        "n_edges_est": float(m["n_edges_est"]),
        "n_edges_true": float(m["n_edges_true"]),
        "shd": float(m["shd"]),
        "shd_skel": float(m["shd_skel"]),
        "dir_err": float(m["dir_err"]),
        "prec": float(m["prec"]),
        "rec": float(m["rec"]),
        "f1": float(m["f1"]),
        "missing": int(m["missing"]),
        "extra": int(m["extra"]),
        "reversed": int(m["reversed"]),
        "lost_directed": int(m["lost_directed"]),
        "stage_times": model.stage_times,
        "config": {k: v for k, v in vars(cfg).items()},
        "tag": f"{param}={vtag}",
    }
    out_path = os.path.join(SENS_DIR, ds, f"{param}_{vtag}", f"seed{s}.json")
    _atomic_write(out_path, rec)
    return f"{ds}/{param}_{vtag}/s={s}: F1={rec['f1']:.4f} SHD={rec['shd']:.0f} ({dt:.1f}s)"


def _run_phase3_sens(workers: int, threads: int, force: bool) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"PHASE 3: Full-Core Sensitivity Sweeps (gamma, K, t_prune; workers={workers}, threads={threads})", flush=True)
    print("=" * 78, flush=True)

    sweep_specs: List[Tuple[str, Any, str]] = [
        ("gamma", 0.001, "0.001"),
        ("gamma", 0.003, "0.003"),
        ("gamma", 0.03, "0.03"),
        ("gamma", 0.05, "0.05"),
        ("n_components", 1, "1"),
        ("n_components", 2, "2"),
        ("n_components", 4, "4"),
        ("n_components", 5, "5"),
        ("t_prune", 1.5, "1.5"),
        ("t_prune", 2.5, "2.5"),
        ("t_prune", 3.0, "3"),
    ]
    tasks: List[Dict[str, Any]] = []
    for ds in ALL_DATASETS:
        for param, val, vtag in sweep_specs:
            for s in SEEDS:
                out_path = os.path.join(SENS_DIR, ds, f"{param}_{vtag}", f"seed{s}.json")
                if not force and _is_done_scheme_b(out_path):
                    continue
                tasks.append({
                    "dataset": ds, "param": param, "value": val, "vtag": vtag,
                    "seed": s, "threads": threads,
                })

    print(f"  Phase 3 tasks to run: {len(tasks)}", flush=True)
    if not tasks:
        return
    t0 = time.perf_counter()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fmap = {ex.submit(_worker_phase3_sens, t): t for t in tasks}
        for fut in as_completed(fmap):
            done += 1
            msg = fut.result()
            if done <= 6 or done % 20 == 0 or done == len(tasks):
                print(f"  [P3 {done:3d}/{len(tasks)} | {(time.perf_counter()-t0)/60:5.1f}m] {msg}", flush=True)


def _render_outputs(include_fig3: bool) -> None:
    py_plot = r"C:\PL\anaconda3\python.exe"
    scripts = [
        os.path.join(PROJECT_ROOT, "paper_figures", "plot_fig2_ablation.py"),
        os.path.join(PROJECT_ROOT, "paper_figures", "plot_fig4_methods_time.py"),
        os.path.join(PROJECT_ROOT, "paper_figures", "plot_fig5_modules_time.py"),
        os.path.join(PROJECT_ROOT, "figures", "fig6_runtime_comparison.py"),
        os.path.join(PROJECT_ROOT, "scripts", "make_results_xlsx.py"),
    ]
    if include_fig3:
        scripts.insert(1, os.path.join(PROJECT_ROOT, "paper_figures", "plot_fig3_sensitivity.py"))
    for sc in scripts:
        print(f"  Running {os.path.basename(sc)} ...", flush=True)
        subprocess.run([py_plot, sc], check=True)


def _print_summary() -> None:
    print(f"\n=== FINAL BCN ({SCHEME_TAG}) SUMMARY ACROSS ALL 3 DATASETS ===", flush=True)
    for gname, dlist in [
        ("LightTunnel", ["light_tunnel"]),
        ("ECOLI70", ["ecoli70"]),
        ("CauScale", [f"causcale_nl_{k}" for k in range(1, 6)]),
    ]:
        print(f"\n[{gname}]", flush=True)
        for v_name, _, _ in ABLATION_SPECS:
            f1s, shds, rts, nlls, rmses = [], [], [], [], []
            for ds in dlist:
                recs = [json.load(open(os.path.join(ABL_DIR, ds, v_name, f"seed{s}.json"), encoding="utf-8")) for s in SEEDS]
                precs = [json.load(open(os.path.join(ABL_PROB_DIR, ds, v_name, f"seed{s}.json"), encoding="utf-8")) for s in SEEDS]
                f1s.append(st.mean([r["f1"] for r in recs]))
                shds.append(st.mean([r["shd"] for r in recs]))
                rts.append(st.mean([r["runtime"] for r in recs]))
                nlls.append(st.mean([r["nll"] for r in precs]))
                rmses.append(st.mean([r["test_rmse"] for r in precs]))
            print(
                f"  {v_name:11s}: F1={st.mean(f1s):.4f} SHD={st.mean(shds):6.2f} "
                f"NLL={st.mean(nlls):6.2f} RMSE={st.mean(rmses):.4f} rt={st.mean(rts):5.1f}s",
                flush=True,
            )


class _Tee:
    def __init__(self, stream, log_file):
        self._stream = stream
        self._log = log_file

    def write(self, data):
        self._stream.write(data)
        self._log.write(data)
        self._log.flush()

    def flush(self):
        self._stream.flush()
        self._log.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2-workers", type=int, default=6)
    parser.add_argument("--p2-threads", type=int, default=4)
    parser.add_argument("--p3-workers", type=int, default=10)
    parser.add_argument("--p3-threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log", default=os.path.join(PROJECT_ROOT, "run_logs", "schemeB_refresh.log"))
    args = parser.parse_args()

    log_fp = None
    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
        log_fp = open(args.log, "w", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(sys.__stdout__, log_fp)
        sys.stderr = _Tee(sys.__stderr__, log_fp)

    try:
        t_all = time.perf_counter()
        print(f"Starting full {SCHEME_TAG} refresh at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        _run_phase1_serial(force=args.force)
        _run_phase2_prob(workers=args.p2_workers, threads=args.p2_threads, force=args.force)

        print("\n--- Interim Render (Fig 2, Fig 4, Fig 5, Fig 6 & Excel ready!) ---", flush=True)
        _render_outputs(include_fig3=False)
        _print_summary()

        _run_phase3_sens(workers=args.p3_workers, threads=args.p3_threads, force=args.force)

        print("\n" + "=" * 78, flush=True)
        print("PHASE 4: Final Render of ALL Paper Figures (Fig 2-6) & Excel Workbook", flush=True)
        print("=" * 78, flush=True)
        _render_outputs(include_fig3=True)
        _print_summary()
        print(f"\nALL PHASES COMPLETE in {(time.perf_counter() - t_all) / 3600:.2f} hours!", flush=True)
    finally:
        if log_fp is not None:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
            log_fp.close()


if __name__ == "__main__":
    main()
