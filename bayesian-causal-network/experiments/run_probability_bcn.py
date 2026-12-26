"""Generate the BCN and ground-truth rows of the probability and intervention tables.

The shared fitter handles the five baselines in run_probability.py. Four groups
of records need BCN's jointly learned parameters or the ground-truth DAG:
  * BCN jointly learned CPD parameters on the 80% fitting split (5 seeds);
  * the identical BCN structure fitted post-hoc with the shared fitter (5 seeds);
  * the strictly acyclic ground-truth DAG (w_dag) fitted with the shared fitter;
  * on ECOLI70, interventional ATE RMSE for truth (w_dag), BCN joint parameters,
    and BCN post-hoc fitted parameters across all 22 non-leaf nodes.

Both LightTunnel and ECOLI70 are covered so Table 3 has complete 5-seed
mean +/- std statistics with zero placeholder cells.

Usage:
    python run_probability_bcn.py [--datasets light_tunnel,ecoli70] [--repeats 5]
                                  [--steps 600] [--hidden 32] [--lr 0.005]
                                  [--force] [key=value ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bcn.cpd import evaluate_probability
from bcn.intervene import evaluate_intervention
from bcn.train import BCNConfig, train
from datasets import load_causcale_nl, load_ecoli70, load_light_tunnel
from experiments._worker_bcn import load_overrides

OUT_DIR = os.path.join(ROOT, "results", "probability")


def write(name: str, record: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"  wrote {name}", flush=True)


def build_config(items, seed: int) -> BCNConfig:
    overrides = load_overrides(items)
    cfg = BCNConfig(seed=seed)
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown config field: {key}")
        original = getattr(cfg, key)
        if isinstance(original, bool):
            setattr(cfg, key, bool(float(value)))
        else:
            setattr(cfg, key, type(original)(value))
    cfg.seed = seed
    return cfg


def load_data(dataset: str):
    if dataset == "light_tunnel":
        x, w_dag, w_mec = load_light_tunnel()
        return x, w_dag, w_mec, None
    if dataset == "ecoli70":
        x, w_dag, w_mec, true_model = load_ecoli70(seed=1)
        return x, w_dag, w_mec, true_model
    if dataset.startswith("causcale_nl_"):
        k = int(dataset.rsplit("_", 1)[-1])
        x, w_dag, w_mec = load_causcale_nl(k)
        return x, w_dag, w_mec, None
    raise ValueError(f"unsupported dataset for run_probability_bcn: {dataset}")


def run_dataset(
    dataset: str,
    repeats: int,
    steps: int,
    hidden: int,
    lr: float,
    force: bool,
    kv_overrides: list,
) -> None:
    print(f"\n=== BCN probability & intervention: {dataset} (repeats={repeats})", flush=True)
    x, w_dag, _w_mec, true_model = load_data(dataset)
    split = int(0.8 * x.shape[0])
    x_fit, x_test = x[:split], x[split:]
    fit_kw = {"steps": steps, "hidden": hidden, "lr": lr, "use_skip": True}

    # 1. Ground-truth strictly acyclic DAG reference (w_dag, NOT w_mec).
    truth_prob_name = f"{dataset}_truth_graph.json"
    if force or not os.path.exists(os.path.join(OUT_DIR, truth_prob_name)):
        t0 = time.time()
        truth = evaluate_probability(x_fit, w_dag, x_test, seed=1, **fit_kw)
        truth["graph"] = f"{dataset}_W_dag.npy"
        write(truth_prob_name, truth)
        print(f"    truth NLL={truth['nll']:.4f} TC={truth['residual_tc']:.2f} "
              f"({time.time() - t0:.1f}s)", flush=True)
    else:
        print(f"  {truth_prob_name}: 已有结果，跳过", flush=True)

    if true_model is not None:
        truth_int_name = f"intervene_{dataset}_truth.json"
        if force or not os.path.exists(os.path.join(OUT_DIR, truth_int_name)):
            t0 = time.time()
            rec = evaluate_intervention(
                x_fit, w_dag, true_model, n_targets=0,
                fit_kwargs={**fit_kw, "seed": 1},
            )
            rec["structure"] = "truth"
            rec["graph"] = f"{dataset}_W_dag.npy"
            write(truth_int_name, rec)
            print(f"    truth ATE_RMSE={rec['ate_rmse']:.4f} "
                  f"(targets={rec['n_targets']}, effects={rec['n_effects']}, "
                  f"{time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"  {truth_int_name}: 已有结果，跳过", flush=True)

    # 2. BCN 5-seed joint parameters + post-hoc refit on identical DAG.
    for seed in range(repeats):
        suffix = "" if seed == 0 else f"_seed{seed}"
        joint_name = f"{dataset}_bcn_joint{suffix}.json"
        post_name = f"{dataset}_bcn_postfit{suffix}.json"
        needed = [joint_name, post_name]
        if true_model is not None:
            int_joint_name = f"intervene_{dataset}_bcn_joint{suffix}.json"
            int_post_name = f"intervene_{dataset}_bcn{suffix}.json"
            needed.extend([int_joint_name, int_post_name])

        if not force and all(os.path.exists(os.path.join(OUT_DIR, fn)) for fn in needed):
            print(f"  seed={seed}: 所有结果已存在，跳过", flush=True)
            continue

        cfg = build_config(kv_overrides, seed=seed)
        t0 = time.time()
        print(f"  [{dataset}] training BCN seed={seed} (lam_s={cfg.lam_s}, "
              f"lam_c={cfg.lam_c}, t_prune={cfg.t_prune}) on 80% split ({x_fit.shape[0]} rows)...",
              flush=True)
        model = train(x_fit, cfg)
        train_sec = time.time() - t0
        graph = model.graph
        os.makedirs(OUT_DIR, exist_ok=True)
        graph_fn = f"{dataset}_bcn{suffix}_graph.npy"
        np.save(os.path.join(OUT_DIR, graph_fn), graph.astype(np.int8))
        print(f"    trained in {train_sec:.1f}s (edges={int(graph.sum())})", flush=True)

        joint = evaluate_probability(x_fit, graph, x_test, anm=model.anm)
        joint["seed"] = seed
        joint["graph"] = graph_fn
        write(joint_name, joint)
        print(f"    bcn_joint   NLL={joint['nll']:.4f} TC={joint['residual_tc']:.2f}",
              flush=True)

        post = evaluate_probability(x_fit, graph, x_test, seed=seed + 1, **fit_kw)
        post["seed"] = seed
        post["graph"] = graph_fn
        write(post_name, post)
        print(f"    bcn_postfit NLL={post['nll']:.4f} TC={post['residual_tc']:.2f}",
              flush=True)

        if true_model is not None:
            rec_j = evaluate_intervention(
                x_fit, graph, true_model, n_targets=0, anm=model.anm,
            )
            rec_j["seed"] = seed
            rec_j["structure"] = "bcn_joint"
            rec_j["graph"] = graph_fn
            write(int_joint_name, rec_j)
            print(f"    intervene bcn_joint   ATE_RMSE={rec_j['ate_rmse']:.4f}",
                  flush=True)

            rec_p = evaluate_intervention(
                x_fit, graph, true_model, n_targets=0,
                fit_kwargs={**fit_kw, "seed": seed + 1},
            )
            rec_p["seed"] = seed
            rec_p["structure"] = "bcn"
            rec_p["graph"] = graph_fn
            write(int_post_name, rec_p)
            print(f"    intervene bcn_postfit ATE_RMSE={rec_p['ate_rmse']:.4f}",
                  flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="light_tunnel,ecoli70")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--force", action="store_true")
    args, extra = parser.parse_known_args()

    kv_overrides = [item for item in extra if "=" in item]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for ds in datasets:
        run_dataset(ds, args.repeats, args.steps, args.hidden, args.lr,
                    args.force, kv_overrides)


if __name__ == "__main__":
    main()
