"""Callers for the five baseline methods.

Every method keeps its own virtual environment, so the runner dispatches one
method per process and the interpreter of that method's environment is used.

The call signatures follow the official repositories:
  lges      ges.fit(score_class, prune=..., score_based=True)
  causcale  official OpenCausaLab/CauScale pretrained zero-shot inference (+ greedy cycle breaking)
  sdcd      SDCD().train(dataset) then get_adjacency_matrix()
  dicola    the official implementation, which outputs a partial ancestral graph
  hybrid    the official implementation, with two documented fixes

All of them return a d x d adjacency matrix with A[i, j] = 1 meaning i -> j.

Every caller takes the seed of the run. The seed reaches the method in one of
two ways: the global random generators are seeded before the call, which covers
the methods that draw from them, or the method takes a seed argument of its
own, which is the case for SDCD. Deterministic methods (LGES and official
zero-shot CauScale inference) return the same graph on every run and are
therefore run once.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Dict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paths import REPOS_ROOT as REPOS
from paths import env_python

# Each method needs a different set of packages, so the repository paths are
# added lazily inside the individual runners.
#
# The repository root must stay out of the path entirely. It holds a directory
# called dodiscover, which is the source checkout rather than an importable
# package. Python merges every directory of that name on the path into one
# implicit namespace package, and the checkout contributes no modules, so the
# real package installed in the environment gets shadowed and the attribute
# access fails with "module 'dodiscover' has no attribute 'toporder'".
if os.path.join(REPOS, "mywork") not in sys.path:
    sys.path.insert(0, os.path.join(REPOS, "mywork"))
if os.path.join(REPOS, "mywork", "1022") not in sys.path:
    sys.path.insert(0, os.path.join(REPOS, "mywork", "1022"))


def run_lges(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """LGES (NeurIPS 2025).

    The paper offers two operator selection strategies, ConservativeInsert and
    SafeInsert. ConservativeInsert is the one its own results are reported
    with, so that is the setting used here: prune=True together with
    score_based=True, which is what enables the less-greedy insertion.

    The search draws no random numbers, so the seed has no effect and the
    result is the same on every run.
    """
    sys.path.insert(0, os.path.join(REPOS, "lges"))
    import ges.ges as ges

    score = ges.scores.GaussObsL0Pen(x)
    est, _ = ges.fit(score_class=score, prune=True, score_based=True)
    return np.asarray(est)


def run_causcale(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """CauScale (ICML 2026) official pretrained zero-shot inference on CPU.

    Follows OpenCausaLab/CauScale (config/inference.yaml, src/data/dataset.py,
    src/model/causcale.py, src/eval_results.py) with the official synthetic
    checkpoint (auprc=0.905_migrated.ckpt), threshold=0.5, and confidence-guided
    greedy cycle breaking (--break_cycles) so the returned graph is a strict DAG.
    """
    import types
    import networkx as nx
    import torch
    import torch.nn.functional as F
    from sklearn.covariance import LedoitWolf

    causcale_repo = os.path.join(REPOS, "causcale")
    model_dir = os.path.join(causcale_repo, "src", "model")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    from modules import TopLayer, TwoStreamEncoder

    ckpt_path = os.path.join(
        causcale_repo, "checkpoints", "synthetic", "auprc=0.905_migrated.ckpt"
    )
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"CauScale checkpoint not found: {ckpt_path}")

    args = types.SimpleNamespace(
        embed_dim=128,
        ffn_embed_dim=512,
        n_heads=16,
        transformer_num_layers=10,
        dropout=0.1,
        scale_graph_rows=False,
        scale_graph_cols=False,
        scale_data_cols=True,
        attn_shape="hnij",
        head_dim=-1,
        disable_reduction_unit=False,
    )
    encoder = TwoStreamEncoder(args)
    top_layer = TopLayer(embed_dim=args.embed_dim * 2, output_dim=3)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    top_sd = {k[len("top_layer."):]: v for k, v in sd.items() if k.startswith("top_layer.")}
    encoder.load_state_dict(enc_sd, strict=True)
    top_layer.load_state_dict(top_sd, strict=True)
    encoder.eval()
    top_layer.eval()

    x = np.asarray(x, dtype=np.float64)
    n_rows, n_nodes = x.shape

    # Official deterministic prior sampling (seed=42, feature_sample_size=500)
    rng = np.random.RandomState(42)
    k_feat = min(500, n_rows)
    idxs = rng.choice(n_rows, size=k_feat, replace=False)
    x_sub = np.clip(np.nan_to_num(x[idxs].T), -1e6, 1e6)
    if x_sub.shape[0] < 100:
        feats = np.linalg.pinv(np.cov(x_sub), rcond=1e-10)
    else:
        lw = LedoitWolf()
        lw.fit(x_sub.T)
        feats = lw.get_precision()

    # Official subsampling (sample_size=1000) and variable-wise standardization
    step = max(1, n_rows // 1000)
    data = x[::step, :]
    mean = data.mean(0, keepdims=True)
    std = data.std(0, keepdims=True)
    data = (data - mean) / np.where(std == 0, 1.0, std)
    interv = np.zeros_like(data, dtype=np.float32)

    batch = {
        "data": torch.from_numpy(data).float().unsqueeze(0),
        "interv": torch.from_numpy(interv).float().unsqueeze(0),
        "feats": torch.from_numpy(feats).float().unsqueeze(0),
    }
    with torch.no_grad():
        out = encoder(batch)
        out_p = out.permute(0, 3, 1, 2)
        fwd_edge = torch.triu(out_p, 1).permute(0, 2, 3, 1)
        bwd_edge = torch.triu(out_p.transpose(2, 3), 1).permute(0, 2, 3, 1)
        mask = torch.triu(torch.ones(n_nodes, n_nodes, dtype=torch.bool), 1)
        logits = torch.cat([fwd_edge[0][mask], bwd_edge[0][mask]], dim=-1)
        probs = F.softmax(top_layer(logits), dim=-1)
        p_fwd = probs[:, 1].cpu().numpy()
        p_bwd = probs[:, 2].cpu().numpy()

    scores = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    mask_np = mask.numpy()
    scores[mask_np] = p_fwd
    scores.T[mask_np] = p_bwd

    pred_bin = (scores > 0.5).astype(np.int8)
    G = nx.from_numpy_array(pred_bin, create_using=nx.DiGraph)
    while not nx.is_directed_acyclic_graph(G):
        try:
            cycle = nx.find_cycle(G)
        except nx.NetworkXNoCycle:
            break
        min_edge = min(cycle, key=lambda e: scores[e[0], e[1]])
        G.remove_edge(*min_edge)
    return nx.to_numpy_array(G, dtype=np.int8)


def run_sdcd(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """SDCD (ICML 2024)."""
    import pandas as pd

    sys.path.insert(0, os.path.join(REPOS, "sdcd"))
    from sdcd.models import SDCD
    from sdcd.utils import create_intervention_dataset

    df = pd.DataFrame(x, columns=[f"X{i}" for i in range(x.shape[1])])
    df["perturbation_label"] = "obs"
    dataset = create_intervention_dataset(df, perturbation_colname="perturbation_label")
    model = SDCD()
    # The model seeds itself in its constructor, so the seed has to be passed
    # to the training call to make the run reproducible.
    model.train(dataset, finetune=True, verbose=False, seed=seed)
    return np.asarray(model.get_adjacency_matrix())


def run_dicola(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """DiCoLa (ICML 2026). The official implementation returns a PAG."""
    from _worker import run_dicola as _impl
    return _impl(x, seed=seed)


def run_hybrid(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Hybrid Top-Down (NeurIPS 2024)."""
    from _worker import run_hybrid as _impl
    return _impl(x, seed=seed)


# Methods that output a partial ancestral graph and therefore need the PAG
# conversion before the directed metrics apply.
PAG_METHODS = {"dicola"}

RUNNERS: Dict[str, Callable[..., np.ndarray]] = {
    "lges": run_lges,
    "causcale": run_causcale,
    "sdcd": run_sdcd,
    "dicola": run_dicola,
    "hybrid": run_hybrid,
}

# The interpreter of each method's environment.
ENVIRONMENTS = {
    "lges": env_python("lges"),
    "causcale": env_python("causcale"),
    "sdcd": env_python("sdcd"),
    "dicola": env_python("dicola"),
    "hybrid": env_python("hybrid"),
}
