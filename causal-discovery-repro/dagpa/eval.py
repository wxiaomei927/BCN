"""
    Evaluate model's predicted DAG and the ground truth DAG
"""
import os
from copy import deepcopy
import numpy as np
import networkx as nx

from true_cpdag import convert_cpdag_to_01
from utils import true_d_sep, true_d_sep_pdag

"""
    Metrics that compare DAGs to DAGs
"""
def f1(dag_pred: np.ndarray, dag_true: np.ndarray) -> float:
    """
    Calculate the F1 score between the predicted DAG and the ground truth DAG.
    """
    assert dag_pred.shape == dag_true.shape, "DAG shapes do not match"
    assert dag_pred.ndim == 2, "DAG must be a 2D array"
    assert dag_pred.shape[0] == dag_pred.shape[1], "DAG must be a square matrix"
    dag_pred = dag_pred.astype(np.int32)
    dag_true = dag_true.astype(np.int32)

    TP = np.sum(np.logical_and(dag_pred == 1, dag_true == 1))
    FP = np.sum(np.logical_and(dag_pred == 1, dag_true == 0))
    FN = np.sum(np.logical_and(dag_pred == 0, dag_true == 1))

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    return float(f1)


def f1_skeleton(dag_pred: np.ndarray, dag_true: np.ndarray) -> float:
    """
    Calculate the skeleton F1 score between the predicted DAG and the ground truth DAG.
    Here, we convert the DAGs to undirected graphs by symmetrizing them, then compare only the upper triangle.
    """
    assert dag_pred.shape == dag_true.shape, "DAG shapes do not match"
    assert dag_pred.ndim == 2, "DAG must be a 2D array"
    assert dag_pred.shape[0] == dag_pred.shape[1], "DAG must be a square matrix"

    # Convert to undirected graphs
    dag_pred = np.logical_or(dag_pred, dag_pred.T).astype(np.int32)
    dag_true = np.logical_or(dag_true, dag_true.T).astype(np.int32)
    # Get the upper triangle indices
    upper_triangle_indices = np.triu_indices(dag_pred.shape[0], k=1)
    # Calculate TP, FP, FN
    TP = np.sum(np.logical_and(dag_pred[upper_triangle_indices] == 1, dag_true[upper_triangle_indices] == 1))
    FP = np.sum(np.logical_and(dag_pred[upper_triangle_indices] == 1, dag_true[upper_triangle_indices] == 0))
    FN = np.sum(np.logical_and(dag_pred[upper_triangle_indices] == 0, dag_true[upper_triangle_indices] == 1))
    # Calculate precision, recall, and F1 score
    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    return float(f1)


def shd(dag_pred: np.ndarray, dag_true: np.ndarray) -> int:
    """
    Calculate the Structural Hamming Distance (SHD) between the predicted DAG and the ground truth DAG.
    The SHD is the number of edges that need to be added or removed to transform one graph into the other.
    """
    assert dag_pred.shape == dag_true.shape, "DAG shapes do not match"
    assert dag_pred.ndim == 2, "DAG must be a 2D array"
    assert dag_pred.shape[0] == dag_pred.shape[1], "DAG must be a square matrix"

    # Compute the number of differences
    shd = np.sum(np.abs(dag_pred - dag_true))

    return int(shd)


def shd_skeleton(dag_pred: np.ndarray, dag_true: np.ndarray) -> int:
    """
    Calculate the Structural Hamming Distance (SHD) between the skeletons of the predicted DAG and the ground truth DAG.
    Here, we convert the DAGs to undirected graphs by symmetrizing them, then compare only the upper triangle.
    """
    assert dag_pred.shape == dag_true.shape, "DAG shapes do not match"
    assert dag_pred.ndim == 2, "DAG must be a 2D array"
    assert dag_pred.shape[0] == dag_pred.shape[1], "DAG must be a square matrix"

    # Convert to undirected graphs
    dag_pred = np.logical_or(dag_pred, dag_pred.T).astype(np.int32)
    dag_true = np.logical_or(dag_true, dag_true.T).astype(np.int32)
    # Get the upper triangle indices
    upper_triangle_indices = np.triu_indices(dag_pred.shape[0], k=1)
    # Calculate SHD
    shd = np.sum(np.abs(dag_pred[upper_triangle_indices] - dag_true[upper_triangle_indices]))

    return int(shd)


"""
    Metrics that compare DAGs to CPDAGs
"""
def dag_vs_cpdag_f1(pred_dag, cpdag):
    """
    Compute the arrowhead F1 score of a predicted DAG (NOT CPDAG) against the ground-truth CPDAG.
    Rules of comparison:
        - If i -> j in both pred_dag (pred_dag[i, j] == 1) and cpdag (cpdag[j, i] == 1 and cpdag[i, j] == -1,
          then it is a match (TP).
        - If i -> j in pred_dag (pred_dag[i, j] == 1) and i - j in cpdag (cpdag[i, j] == -1 and cpdag[j, i] == -1),
          we also count it as a match (TP).
    Preprocessing step on pred_dag:
        - For any [i, j] in the CPDAG that is undirected, if pred_dag[i, j] or pred_dag[j, i] is 1, 
          then we set the other direction, pred_dag[j, i] or pred_dag[i, j], also to 1.
    """
    assert pred_dag.shape == cpdag.shape, "The shapes of the predicted DAG and CPDAG do not match."
    n_nodes = pred_dag.shape[0]

    # Pre-processing
    # Convert cpdag to 0-1 matrix format
    cpdag_01 = convert_cpdag_to_01(cpdag)
    # Handle matching of directed edges in pre_dag with undirected edges in cpdag
    pred_dag = deepcopy(pred_dag)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if cpdag_01[i, j] == 1 and cpdag_01[j, i] == 1:   # -1 would be turned to 1 during conversion
                if pred_dag[i, j] == 1 or pred_dag[j, i] == 1:
                    pred_dag[i, j] = 1
                    pred_dag[j, i] = 1
    
    # Compute TP, FP, FN
    tp = np.sum((pred_dag == 1) & (cpdag_01 == 1))
    fp = np.sum((pred_dag == 1) & (cpdag_01 == 0))
    fn = np.sum((pred_dag == 0) & (cpdag_01 == 1))
    # Compute F1 score
    if tp + fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)
    if tp + fn == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)
    if precision + recall == 0:
        f1_score = 0
    else:
        f1_score = 2 * (precision * recall) / (precision + recall)

    return float(f1_score)


def dag_vs_cpdag_f1_skeleton(pred_dag, cpdag):
    """
    Compute the skeleton F1 score of a predicted DAG (NOT CPDAG) against the ground-truth CPDAG.
    Preprocessing step:
        - Convert pred_dag to undirected graph by symmetrizing it.
        - Convert cpdag to undirected skeleton by setting all -1 to 1 and symmetrizing it.
    """
    assert pred_dag.shape == cpdag.shape, "The shapes of the predicted DAG and CPDAG do not match."
    n_nodes = pred_dag.shape[0]

    # Pre-processing
    # Convert cpdag to 0-1 matrix format
    cpdag_01 = convert_cpdag_to_01(cpdag)
    # Convert to undirected graphs
    pred_dag = np.logical_or(pred_dag, pred_dag.T).astype(np.int32)
    cpdag_01 = np.logical_or(cpdag_01, cpdag_01.T).astype(np.int32)

    # Get the upper triangle indices
    upper_triangle_indices = np.triu_indices(n_nodes, k=1)
    
    # Compute TP, FP, FN
    tp = np.sum(np.logical_and(pred_dag[upper_triangle_indices] == 1, cpdag_01[upper_triangle_indices] == 1))
    fp = np.sum(np.logical_and(pred_dag[upper_triangle_indices] == 1, cpdag_01[upper_triangle_indices] == 0))
    fn = np.sum(np.logical_and(pred_dag[upper_triangle_indices] == 0, cpdag_01[upper_triangle_indices] == 1))
    
    # Compute precision, recall, and F1 score
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    return float(f1)


"""
    Metrics that compare CPDAGs to CPDAGs
"""
def cpdag_f1_arrowhead(pred_cpdag, true_cpdag):
    """
    Compute the arrowhead F1 score of a predicted CPDAG against the ground-truth CPDAG.
    A TP match is considered only if [i, j] is an directed edge in both CPDAGs.
    """
    assert pred_cpdag.shape == true_cpdag.shape, "The shapes of the predicted DAG and CPDAG do not match."

    # Create arrowhead matrices
    # An arrowhead i→j exists if cpdag[j, i] = 1 and cpdag[i, j] = -1
    pred_arrowheads = (pred_cpdag == 1) & (np.transpose(pred_cpdag) == -1)
    true_arrowheads = (true_cpdag == 1) & (np.transpose(true_cpdag) == -1)
    
    # Calculate TP, FP, FN
    tp = np.sum(pred_arrowheads & true_arrowheads)
    fp = np.sum(pred_arrowheads & ~true_arrowheads)
    fn = np.sum(~pred_arrowheads & true_arrowheads)
    
    # Calculate precision, recall, F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return float(f1)


def cpdag_f1_skeleton(pred_cpdag, true_cpdag):
    """
    Compute the skeleton F1 score of a predicted CPDAG against the ground-truth CPDAG.
    Preprocessing step:
        - Convert pred_cpdag to undirected graph by symmetrizing it.
        - Convert true_cpdag to undirected skeleton by setting all -1 to 1 and symmetrizing it.
    """
    assert pred_cpdag.shape == true_cpdag.shape, "The shapes of the predicted DAG and CPDAG do not match."

    # Create adjacency matrices (ignoring orientation)
    # An adjacency exists if at least one direction has a non-zero value
    pred_adj = (pred_cpdag != 0) | (np.transpose(pred_cpdag) != 0)
    true_adj = (true_cpdag != 0) | (np.transpose(true_cpdag) != 0)
    
    # Remove self-loops (diagonal elements) if any
    np.fill_diagonal(pred_adj, False)
    np.fill_diagonal(true_adj, False)
    
    # Since the adjacency matrix is symmetric for an undirected graph,
    # we only need to consider the upper triangular part to avoid counting each edge twice
    mask = np.triu(np.ones_like(pred_adj, dtype=bool), k=1)
    
    # Apply the mask to get only the upper triangular elements
    pred_adj = pred_adj & mask
    true_adj = true_adj & mask
    
    # Calculate TP, FP, FN
    tp = np.sum(pred_adj & true_adj)
    fp = np.sum(pred_adj & ~true_adj)
    fn = np.sum(~pred_adj & true_adj)
    
    # Calculate precision, recall, F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
 
    return float(f1)


def cpdag_shd(pred_cpdag, true_cpdag):
    """
    Compute the Structural Hamming Distance (SHD) between the predicted CPDAG and the ground truth CPDAG.
    For each node pair (i, j):
        - +1 if one CPDAG has an edge (either directed or undirected) and the other does not.
        - +1 if both have edges but differ in type (directed vs undirected), or direction (i->j vs j->i).
    """
    assert pred_cpdag.shape == true_cpdag.shape, "The shapes of the predicted DAG and CPDAG do not match."

    n_nodes = pred_cpdag.shape[0]
    i, j = np.triu_indices(n_nodes, k=1)   # upper triangle indices

    # Get edge representations from both CPDAGs
    pred_ij, pred_ji = pred_cpdag[i, j], pred_cpdag[j, i]
    true_ij, true_ji = true_cpdag[i, j], true_cpdag[j, i]

    # 1. Edge presence/absence mismatches
    pred_edge = (pred_ij != 0) | (pred_ji != 0)   # Only consider upper triangle. 1 if edge of any type/direction exists
    true_edge = (true_ij != 0) | (true_ji != 0)   
    edge_presence_shd = np.sum(pred_edge != true_edge)

    # 2. Edge type mismatches (only for existing edges)
    overlap = true_edge & pred_edge

    # 2a. Undirected vs directed mismatches
    pred_undir = (pred_ij == -1) & (pred_ji == -1)
    true_undir = (true_ij == -1) & (true_ji == -1)
    undir_shd = np.sum(overlap & (pred_undir != true_undir))

    # 2b. Directed edge direction mismatches
    directed_both = overlap & (~pred_undir) & (~true_undir)
    dir_shd = np.sum(directed_both & (true_ij != pred_ij))

    shd = edge_presence_shd + undir_shd + dir_shd

    return int(shd)


def cpdag_shd_skeleton(pred_cpdag, true_cpdag):
    """
    Compute the Structural Hamming Distance (SHD) between the skeletons of the predicted CPDAG and the ground truth CPDAG.
    Here, we convert the CPDAGs to undirected graphs by symmetrizing them, then compare only the upper triangle.
    """
    assert pred_cpdag.shape == true_cpdag.shape, "The shapes of the predicted DAG and CPDAG do not match."

    # Create adjacency matrices (ignoring orientation)
    pred_adj = (pred_cpdag != 0) | (np.transpose(pred_cpdag) != 0)
    true_adj = (true_cpdag != 0) | (np.transpose(true_cpdag) != 0)
    
    # Remove self-loops
    np.fill_diagonal(pred_adj, False)
    np.fill_diagonal(true_adj, False)
    
    # Get upper triangular mask to avoid counting each edge twice
    mask = np.triu(np.ones_like(pred_adj, dtype=bool), k=1)
    
    # Apply mask and compute symmetric difference (XOR)
    # This gives us edges that are in one graph but not the other
    diff = (pred_adj ^ true_adj) & mask
    
    # Count the differences
    shd = np.sum(diff)
    
    return int(shd)

"""
    Metrics that measure alignments between the low-order d-separation staments from the predicted DAG/PDAG/CPDAG
    and the ground truth DAG.
"""
# def ci_mcc(pred_dag, true_dag):
#     """
#     Compute the Matthews Correlation Coefficient (MCC) for low-order d-separation statements.
#     The MCC is a measure of the quality of binary classifications.
#     """
#     n_nodes = pred_dag.shape[0]
#     # Convert to networkx graphs
#     pred_G = nx.from_numpy_array(pred_dag, create_using=nx.DiGraph)
#     true_G = nx.from_numpy_array(true_dag, create_using=nx.DiGraph)
#     # Get the d-separation statements from these 2 graphs
#     pred_dsep = true_d_sep(pred_G, n_nodes).numpy()    # (n+1, n, n)
#     true_dsep = true_d_sep(true_G, n_nodes).numpy()    # (n+1, n, n)
#     pred = pred_dsep.flatten()
#     true = true_dsep.flatten()

#     # Calculate weighted confusion matrix components
#     mask_1 = (pred == 1)
#     mask_0 = (pred == 0)
    
#     tp = np.sum(true[mask_1])          # True positives (confidence in class 1)
#     fp = np.sum(1 - true[mask_1])      # False positives (penalty for class 0)
#     tn = np.sum(1 - true[mask_0])      # True negatives (confidence in class 0)
#     fn = np.sum(true[mask_0])          # False negatives (penalty for class 1)
    
#     # Calculate MCC components
#     numerator = tp * tn - fp * fn
#     denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    
#     # Handle edge case with zero denominator
#     if denominator == 0:
#         return 0.0
#     return (numerator / denominator).item()


def ci_mcc(pred_dag, true_ci=None, true_dag=None):
    """
    Compute the Matthews Correlation Coefficient (MCC) between the 0th- and 1st-order d-separation statements implied by
        the predicted DAG and those given in true_ci.

    Args:
        pred_dag (np.ndarray): The predicted DAG, of shape (n, n).
        true_ci (np.ndarray): Tthe ground-truth 0th- and 1st-order d-separation statements, of shape (n+1, n, n).
                              The first slice is the 0th-order ci, and the rest are the 1st-order ci.
        true_dag (np.ndarray): Alternatively, the ground-truth DAG, of shape (n, n).
    """
    n_nodes = pred_dag.shape[0]
    # Convert to networkx graphs
    pred_G = nx.from_numpy_array(pred_dag, create_using=nx.DiGraph)
    # Get the d-separation statements from these 2 graphs
    pred_dsep = true_d_sep(pred_G, n_nodes).numpy()   # (n+1, n, n)
    if true_ci is None:
        true_G = nx.from_numpy_array(true_dag, create_using=nx.DiGraph)
        # Get the d-separation statements from the ground truth graph
        true_ci = true_d_sep(true_G, n_nodes).numpy()
    # Flatten the statements
    pred = pred_dsep.flatten()
    true = true_ci.flatten()

    # Calculate weighted confusion matrix components
    mask_1 = (pred == 1)
    mask_0 = (pred == 0)
    
    tp = np.sum(true[mask_1])          # True positives (confidence in class 1)
    fp = np.sum(1 - true[mask_1])      # False positives (penalty for class 0)
    tn = np.sum(1 - true[mask_0])      # True negatives (confidence in class 0)
    fn = np.sum(true[mask_0])          # False negatives (penalty for class 1)
    
    # Calculate MCC components
    numerator = tp * tn - fp * fn
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    
    # Handle edge case with zero denominator
    if denominator == 0:
        return 0.0
    return (numerator / denominator).item()


def ci_mcc_pdag(pred_pdag, true_dag):
    """
    Compute the Matthews Correlation Coefficient (MCC) for low-order d-separation statements.
    The MCC is a measure of the quality of binary classifications.

    Here the predicted graph is a PDAG, and the ground truth graph is a DAG.
    """
    n_nodes = pred_pdag.shape[0]
    # Convert to networkx graphs
    # pred_G = nx.from_numpy_array(pred_pdag, create_using=nx.DiGraph)
    true_G = nx.from_numpy_array(true_dag, create_using=nx.DiGraph)
    # Get the d-separation statements from these 2 graphs
    pred_dsep = true_d_sep_pdag(pred_pdag, n_nodes)    # Use PDAG-special function. (n+1, n, n)
    true_dsep = true_d_sep(true_G, n_nodes).numpy()    # (n+1, n, n)
    pred = pred_dsep.flatten()
    true = true_dsep.flatten()

    # Calculate weighted confusion matrix components
    mask_1 = (pred == 1)
    mask_0 = (pred == 0)
    
    tp = np.sum(true[mask_1])          # True positives (confidence in class 1)
    fp = np.sum(1 - true[mask_1])      # False positives (penalty for class 0)
    tn = np.sum(1 - true[mask_0])      # True negatives (confidence in class 0)
    fn = np.sum(true[mask_0])          # False negatives (penalty for class 1)

    # Calculate MCC components
    numerator = tp * tn - fp * fn
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    # Handle edge case with zero denominator
    if denominator == 0:
        return 0.0
    return (numerator / denominator).item()


DAG_METRICS = {
    "dag_f1": f1,
    "dag_f1_skeleton": f1_skeleton,
    "dag_shd": shd,
    "dag_shd_skeleton": shd_skeleton
}
DAG_VS_CPDAG_METRICS = {
    "dag_vs_cpdag_f1": dag_vs_cpdag_f1,
    "dag_vs_cpdag_f1_skeleton": dag_vs_cpdag_f1_skeleton
}
CPDAG_METRICS = {
    "cpdag_f1_arrowhead": cpdag_f1_arrowhead,
    "cpdag_f1_skeleton": cpdag_f1_skeleton,
    "cpdag_shd": cpdag_shd,
    "cpdag_shd_skeleton": cpdag_shd_skeleton,
}
CI_METRICS = {
    "ci_mcc": ci_mcc
}

ALL_METRICS = {
    **DAG_METRICS,
    **DAG_VS_CPDAG_METRICS,
    **CPDAG_METRICS,
    **CI_METRICS,
}

METRIC_DIRECTION = {
    "dag_f1": "up",  # higher is better
    "dag_f1_skeleton": "up",  # higher is better
    "dag_shd": "down",  # lower is better
    "dag_shd_skeleton": "down",  # lower is better
    #
    "dag_vs_cpdag_f1": "up",  # higher is better
    "dag_vs_cpdag_f1_skeleton": "up",  # higher is better
    #
    "cpdag_f1_arrowhead": "up",  # higher is better
    "cpdag_f1_skeleton": "up",  # higher is better
    "cpdag_shd": "down",  # lower is better
    "cpdag_shd_skeleton": "down",  # lower is better
    #
    "ci_mcc": "up"  # higher is better
}

