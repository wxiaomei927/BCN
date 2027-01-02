"""Evaluate all 5 structure-only baselines on Table 3 using standard two-stage
Gaussian Neural ANM CPD fitting (without gifting them BCN's 3-component GMM).

For deterministic methods LGES and CauScale, re-learns their estimated graphs
strictly on the 80% training split x_fit to eliminate 20% test-set structure
leakage.

Outputs are saved cleanly into results/probability_gauss/ alongside BCN's
existing jointly-learned results in results/probability/.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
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
OUT_DIR = os.path.join(RESULTS, "probability_gauss")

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


def _load_x(dataset: str) -> np.ndarray:
    from datasets import load_causcale_nl, load_ecoli70, load_light_tunnel

    if dataset == "light_tunnel":
        return load_light_tunnel()[0]
    if dataset == "ecoli70":
        return load_ecoli70(seed=1)[0]
    k = int(dataset.rsplit("_", 1)[-1])
    return load_causcale_nl(k)[0]


def _fit_gauss_anm(x_fit: np.ndarray, dag: np.ndarray, steps: int = 600,
                   hidden: int = 32, lr: float = 0.01, seed: int = 1):
    import torch
    from bcn.anm import NeuralANM, gaussian_mle_nll

    torch.manual_seed(seed)
    xf = torch.as_tensor(np.asarray(x_fit, dtype=np.float64), dtype=torch.float64)
    g = torch.as_tensor(np.asarray(dag, dtype=np.float64), dtype=torch.float64)
    anm = NeuralANM(d=xf.shape[1], hidden=hidden, n_components=1, seed=seed, use_skip=True)
    opt = torch.optim.Adam(anm.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = gaussian_mle_nll(xf, g, anm)
        loss.backward()
        opt.step()
    return anm


def _worker_lges_80(task: Dict[str, Any]) -> str:
    _set_threads(task["threads"])
    from baselines.runners import RUNNERS
    from bcn.cpd import cpdag_to_dag, evaluate_probability

    ds = task["dataset"]
    out_json = task["out_path"]
    graph_out = os.path.join(OUT_DIR, f"{ds}_lges_80_graph.npy")
    x = _load_x(ds)
    split = int(0.8 * x.shape[0])
    xf, xt = x[:split], x[split:]

    t0 = time.perf_counter()
    if os.path.exists(graph_out) and not task["force"]:
        est = np.load(graph_out)
    else:
        est = np.asarray(RUNNERS["lges"](xf, seed=0), dtype=np.int8)
        os.makedirs(OUT_DIR, exist_ok=True)
        np.save(graph_out, est)

    dag, gtype = cpdag_to_dag(est)
    if dag is None:
        res = {"status": "not_applicable", "graph_type": gtype, "nll": None, "test_rmse": None}
    else:
        anm = _fit_gauss_anm(xf, dag, seed=1)
        res = evaluate_probability(xf, dag, xt, anm=anm, use_gmm=False)
    res["graph"] = os.path.basename(graph_out)
    res["train_split_only"] = True
    res["runtime"] = round(time.perf_counter() - t0, 2)
    _atomic_write(out_json, res)
    return f"[LGES-80 {ds}] NLL={res['nll']:.2f} RMSE={res['test_rmse']:.4f} ({res['runtime']:.1f}s)"


def _worker_causcale_80(task: Dict[str, Any]) -> str:
    _set_threads(task["threads"])
    from paths import env_python
    from bcn.cpd import cpdag_to_dag, evaluate_probability

    ds = task["dataset"]
    out_json = task["out_path"]
    graph_out = os.path.join(OUT_DIR, f"{ds}_causcale_80_graph.npy")
    x = _load_x(ds)
    split = int(0.8 * x.shape[0])
    xf, xt = x[:split], x[split:]

    t0 = time.perf_counter()
    if os.path.exists(graph_out) and not task["force"]:
        est = np.load(graph_out)
    else:
        os.makedirs(OUT_DIR, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpd:
            x_in = os.path.join(tmpd, "xf.npy")
            np.save(x_in, xf)
            code = (
                "import sys, numpy as np; "
                f"sys.path.insert(0, {ROOT!r}); "
                "from baselines.runners import run_causcale; "
                f"x = np.load({x_in!r}); "
                "g = run_causcale(x, seed=0); "
                f"np.save({graph_out!r}, np.asarray(g, dtype=np.int8))"
            )
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(task["threads"])
            env["MKL_NUM_THREADS"] = str(task["threads"])
            subprocess.run([env_python("causcale"), "-c", code], check=True, env=env)
        est = np.load(graph_out)

    dag, gtype = cpdag_to_dag(est)
    if dag is None:
        res = {"status": "not_applicable", "graph_type": gtype, "nll": None, "test_rmse": None}
    else:
        anm = _fit_gauss_anm(xf, dag, seed=1)
        res = evaluate_probability(xf, dag, xt, anm=anm, use_gmm=False)
    res["graph"] = os.path.basename(graph_out)
    res["train_split_only"] = True
    res["runtime"] = round(time.perf_counter() - t0, 2)
    _atomic_write(out_json, res)
    return f"[CauScale-80 {ds}] NLL={res['nll']:.2f} RMSE={res['test_rmse']:.4f} ({res['runtime']:.1f}s)"


def _worker_gauss_baseline(task: Dict[str, Any]) -> str:
    _set_threads(task["threads"])
    from bcn.cpd import cpdag_to_dag, evaluate_probability

    ds = task["dataset"]
    out_json = task["out_path"]
    gpath = task["graph_path"]
    x = _load_x(ds)
    split = int(0.8 * x.shape[0])
    xf, xt = x[:split], x[split:]

    est = np.load(gpath)
    dag, gtype = cpdag_to_dag(est)
    t0 = time.perf_counter()
    if dag is None:
        res = {
            "status": "not_applicable",
            "graph_type": gtype,
            "nll": None,
            "test_rmse": None,
            "residual_tc": None,
        }
    else:
        anm = _fit_gauss_anm(xf, dag, seed=1)
        res = evaluate_probability(xf, dag, xt, anm=anm, use_gmm=False)
    res["graph"] = os.path.basename(gpath)
    res["runtime"] = round(time.perf_counter() - t0, 2)
    _atomic_write(out_json, res)
    if res["nll"] is None:
        return f"[{task['label']}] N/A"
    return f"[{task['label']}] NLL={res['nll']:.2f} RMSE={res['test_rmse']:.4f} ({res['runtime']:.1f}s)"


def _print_summary() -> None:
    print("\n=== TABLE 3 FINAL SUMMARY (Baselines: standard 2-stage Gaussian ANM | BCN: joint 3-GMM) ===", flush=True)
    for gname, dlist in [
        ("light_tunnel", ["light_tunnel"]),
        ("ecoli70", ["ecoli70"]),
        ("causcale_nl", [f"causcale_nl_{k}" for k in range(1, 6)]),
    ]:
        print(f"-- {gname} --", flush=True)
        for m in ["lges", "causcale", "sdcd", "dicola", "hybrid", "bcn_joint"]:
            gn, gr = [], []
            sn_s, sr_s = [], []
            for ds in dlist:
                if m in ("lges", "causcale"):
                    p = os.path.join(OUT_DIR, f"{ds}_{m}.json")
                    if os.path.exists(p):
                        r = json.load(open(p, encoding="utf-8"))
                        if r.get("status") == "ok" and r.get("nll") is not None:
                            gn.append(r["nll"])
                            gr.append(r["test_rmse"])
                            sn_s, sr_s = [r["nll"]], [r["test_rmse"]]
                elif m == "bcn_joint":
                    sn, sr = [], []
                    for s in SEEDS:
                        suf = "" if s == 0 else f"_seed{s}"
                        p = os.path.join(PROB_DIR, f"{ds}_bcn_joint{suf}.json")
                        if os.path.exists(p):
                            r = json.load(open(p, encoding="utf-8"))
                            if r.get("status") == "ok" and r.get("test_rmse") is not None:
                                sn.append(r["nll"])
                                sr.append(r["test_rmse"])
                    if sn:
                        gn.append(st.mean(sn))
                        gr.append(st.mean(sr))
                        sn_s, sr_s = sn, sr
                else:
                    sn, sr = [], []
                    for s in SEEDS:
                        suf = "" if s == 0 else f"_seed{s}"
                        p = os.path.join(OUT_DIR, f"{ds}_{m}{suf}.json")
                        if os.path.exists(p):
                            r = json.load(open(p, encoding="utf-8"))
                            if r.get("status") == "ok" and r.get("nll") is not None:
                                sn.append(r["nll"])
                                sr.append(r["test_rmse"])
                    if sn:
                        gn.append(st.mean(sn))
                        gr.append(st.mean(sr))
                        sn_s, sr_s = sn, sr
            if not gn:
                print(f"  {m:10s}: N/A", flush=True)
            elif len(dlist) == 1:
                print(f"  {m:10s}: NLL={st.mean(sn_s):.2f} | RMSE={st.mean(sr_s):.4f}", flush=True)
            else:
                print(f"  {m:10s}: NLL={st.mean(gn):.2f} | RMSE={st.mean(gr):.4f} (g={len(gn)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    tasks: List[Tuple[Any, Dict[str, Any]]] = []

    for ds in ALL_DATASETS:
        # LGES strictly on 80% split (for light_tunnel & ecoli70; timed out on causcale)
        if ds in ("light_tunnel", "ecoli70"):
            out_p = os.path.join(OUT_DIR, f"{ds}_lges.json")
            if args.force or not os.path.exists(out_p):
                tasks.append((_worker_lges_80, {
                    "dataset": ds, "out_path": out_p, "threads": args.threads,
                    "force": args.force, "label": f"lges-80 {ds}",
                }))

        # CauScale strictly on 80% split across all 7 datasets
        cs_out = os.path.join(OUT_DIR, f"{ds}_causcale.json")
        if args.force or not os.path.exists(cs_out):
            tasks.append((_worker_causcale_80, {
                "dataset": ds, "out_path": cs_out, "threads": args.threads,
                "force": args.force, "label": f"causcale-80 {ds}",
            }))

        bdir = os.path.join(RESULTS, "baselines", ds)
        for m in ("sdcd", "dicola", "hybrid"):
            for s in SEEDS:
                suf = "" if s == 0 else f"_seed{s}"
                gp = os.path.join(bdir, f"{m}{suf}_graph.npy")
                if not os.path.exists(gp):
                    continue
                out_p = os.path.join(OUT_DIR, f"{ds}_{m}{suf}.json")
                if args.force or not os.path.exists(out_p):
                    tasks.append((_worker_gauss_baseline, {
                        "dataset": ds, "graph_path": gp, "out_path": out_p,
                        "threads": args.threads, "label": f"{m}{suf} {ds}",
                    }))

    print(f"Table 3 standard 2-stage Gaussian baselines: {len(tasks)} tasks across {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    done = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fmap = {ex.submit(fn, t): t for fn, t in tasks}
            for fut in as_completed(fmap):
                done += 1
                try:
                    msg = fut.result()
                    if done <= 6 or done % 10 == 0 or done == len(tasks):
                        print(f"  ({done}/{len(tasks)}, {time.perf_counter()-t0:.0f}s) {msg}", flush=True)
                except Exception as exc:
                    print(f"  [ERROR] {fmap[fut]}: {exc}", flush=True)
                    traceback.print_exc()
                    raise

    _print_summary()


if __name__ == "__main__":
    main()
