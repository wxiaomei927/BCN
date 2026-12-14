"""Callers for the five baseline methods.

Every method keeps its own virtual environment, so the runner dispatches one
method per process and the interpreter of that method's environment is used.

The call signatures follow the official repositories:
  lges     ges.fit(score_class, prune=..., score_based=True)
  losam    the algorithm is inlined in the author's experiment script
  sdcd     SDCD().train(dataset) then get_adjacency_matrix()
  dicola   the official implementation, which outputs a partial ancestral graph
  hybrid   the official implementation, with two documented fixes

All of them return a d x d adjacency matrix with A[i, j] = 1 meaning i -> j.

Every caller takes the seed of the run. The seed reaches the method in one of
two ways: the global random generators are seeded before the call, which covers
the methods that draw from them, or the method takes a seed argument of its
own, which is the case for SDCD. A method that draws no random numbers returns
the same graph on every run, which is why LGES is run only once.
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


def run_losam(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """LoSAM (UAI 2025)."""
    from _worker import run_losam as _impl
    return _impl(x, seed=seed)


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
    "losam": run_losam,
    "sdcd": run_sdcd,
    "dicola": run_dicola,
    "hybrid": run_hybrid,
}

# The interpreter of each method's environment.
ENVIRONMENTS = {
    "lges": env_python("lges"),
    "losam": env_python("losam"),
    "sdcd": env_python("sdcd"),
    "dicola": env_python("dicola"),
    "hybrid": env_python("hybrid"),
}
