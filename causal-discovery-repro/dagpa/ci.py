import torch, os, sys, itertools, argparse
from torch import Tensor
from typing import Union
from multiprocessing import Pool
import numpy as np
import pandas as pd
from causallearn.utils.cit import CIT
from tqdm import tqdm


def compute_pvalues(data: Tensor, test_name="chisq", epsilon=1e-6, negate=True) -> Tensor:
    """
    This method computes the p-values instead of CMI values using statistical independence tests.
    Note that p-values are CMI values are inverse in their semantics:
        For p-values, 0 means dependent, 1 means independent, whereas for CMI values, 0 means independent, and large positve means dependent.
    If negate=True, This semantic of p-value will be inverted to match the CMI semantic.
    """
    assert data.dim() == 2, f"Expect input data to be 2D tensor, but got {data.dim()} dimensions."
    assert data.dtype == torch.long, f"Expect input data to be LongTensor, but got {data.dtype}."

    m, n = data.shape
    data = data.cpu().numpy()  # Convert to numpy first
    chisq_obj = CIT(data, test_name)  # Create CIT object

    pvalues = np.zeros((n+1, n, n))  # Placeholder

    # Compute indepedence tests p values for all pairs
    for i in tqdm(range(n), desc="Computing independence tests p-values..."):
        for j in range(i+1, n):
            try:
                pvalues[0, i, j] = pvalues[0, j, i] = chisq_obj(i, j, set())
            except ValueError:
                # Put a p-value of 0.5 to represent maximum uncertainty for this pair
                # This is to cope to extreme low-sample cases where the correlation matrix is not singular
                pvalues[0, i, j] = pvalues[0, j, i] = 0.5
    
    # Compute conditional independence tests p values for all triplets
    for k in tqdm(range(n), desc="Computing conditional independence tests p-values..."):
        for i in range(n):
            for j in range(i+1, n):
                if i != k and j != k:
                    try:
                        pvalues[k+1, i, j] = pvalues[k+1, j, i] = chisq_obj(i, j, set([k]))
                    except ValueError:
                        # Put a p-value of 0.5 to represent maximum uncertainty for this triplet
                        # This is to cope to extreme low-sample cases where the correlation matrix is not singular
                        pvalues[k+1, i, j] = pvalues[k+1, j, i] = 0.5
                else:
                    pvalues[k+1, i, j] = pvalues[k+1, j, i] = 1.0  # Set to 1.0 for self-conditional independence tests - always independent
    
    # Clip p-values to be in the range [0, 1]
    pvalues = np.clip(pvalues, 0.0, 1.0)
    # If there are more NaN entries, set them to 0.5 to represent maximum uncertainty
    pvalues[np.isnan(pvalues)] = 0.5

    # Optionally, negate the p-values to match the semantics of CMI values
    if negate:
        pvalues = 1 - pvalues

    return torch.tensor(pvalues, dtype=torch.float32)

