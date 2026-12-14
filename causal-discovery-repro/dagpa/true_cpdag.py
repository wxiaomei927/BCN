"""
    Compute the ground-truth CPDAG from the ground-truth DAG via the PC algorithm.
    Create a mock causal-learn CI test object that returns d-separation statements using netwokrx on the ground-truth DAG.
"""
import os
import argparse
from collections import deque
from copy import deepcopy
import numpy as np
import pandas as pd
import networkx as nx
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.DAG2CPDAG import dag2cpdag
# from causallearn.utils.PDAG2DAG import pdag2dag
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.Edge import Edge
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.Dag import Dag
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.Edges import Edges

from utils import is_dag, graph2dag


def cpdag_f1_score(pred_dag, cpdag_01):
    """
    Compute the F1 score of a predicted DAG (NOT CPDAG) against the ground-truth CPDAG.
    The CPDAG should be already converted to a 0-1 matrix, where
        - 1 indicates a directed edge
        - 0 indicates no edge
        - there could be bi-directional edges. 
    Preprocessing step on pred_dag:
        - For any [i, j] in the CPDAG that is bidirectional, if pred_dag[i, j] or pred_dag[j, i] is 1, 
          then we set the other direction, pred_dag[j, i] or pred_dag[i, j], also to 1.
    Then compute TP, FP, FN, precision, recall, and F1 score.
    """
    assert pred_dag.shape == cpdag_01.shape, "The shapes of the predicted DAG and CPDAG do not match."
    # assert np.unique(cpdag_01) in [0, 1], "The CPDAG adjacency matrix should be a 0-1 matrix format."
    n_nodes = pred_dag.shape[0]

    # Preprocess pred_dag
    pred_dag = deepcopy(pred_dag)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if cpdag_01[i, j] == 1 and cpdag_01[j, i] == 1:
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

    # return tp, fp, fn, precision, recall, f1_score
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recal": float(recall),
        "f1_score": float(f1_score)
    }


def convert_cpdag_to_01(cpdag_adj):
    """
    Convert the original CPDAG adjacency matrix to a 0-1 matrix, where we allow bi-directional edges.
    Conversion rule:
        - cpdag_adj[j, i] = 1 and cpdag_adj[i, j] = -1 means i -> j.
          Convert to cpdag_adj[i, j] = 1 and cpdag_adj[j, i] = 0.
        - cpdag_adj[i, j] = cpdag_adj[j, i] = 1 means i <-> j.
          These indicate potential latent confounders.
          WE DO NOT HANDLE THIS CASE FOR NOW. Raise an error.
        - cpdag_adj[i, j] = cpdag_adj[j, i] = -1 means i - j.
          Convert to cpdag_adj[i, j] = cpdag_adj[j, i] = 1.
    """
    n_nodes = cpdag_adj.shape[0]
    converted_cpdag_adj = deepcopy(cpdag_adj)
    
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if cpdag_adj[j, i] == 1 and cpdag_adj[i, j] == -1:
                converted_cpdag_adj[i, j] = 1
                converted_cpdag_adj[j, i] = 0
            elif cpdag_adj[j, i] == -1 and cpdag_adj[i, j] == 1:
                converted_cpdag_adj[i, j] = 0
                converted_cpdag_adj[j, i] = 1
            elif cpdag_adj[i, j] == 1 and cpdag_adj[j, i] == 1:
                raise ValueError(f"We do not handle the latent confounder case for now. Error indicated by {i} - {j}.")
            elif cpdag_adj[i, j] == -1 and cpdag_adj[j, i] == -1:
                converted_cpdag_adj[i, j] = 1
                converted_cpdag_adj[j, i] = 1
            
    return converted_cpdag_adj


def dag_to_cpdag(dag_adj):
    """
    Compute the ground-truth CPDAG from the CI/d-separation statements implied by the given DAG.
    """
    # Create a list of causal learn graph nodes
    n_nodes = dag_adj.shape[0]
    nodes = [GraphNode(str(i)) for i in range(n_nodes)]
    # Create a causal learn DAG object from the adjacency matrix
    G = Dag(nodes)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if dag_adj[i, j] == 1:
                G.add_directed_edge(nodes[i], nodes[j])

    # Use the built-in function from causallearn
    cpdag = dag2cpdag(G)
    cpdag_adj = cpdag.graph

    return cpdag_adj


class MyGeneralGraph(GeneralGraph):
    """
    A vanilla subclass of GeneralGraph to represent the CPDAG since GeneralGraph is an ABC.
    """
    def __init__(self, nodes):
        super().__init__(nodes)


def check2(G: GeneralGraph, Nx, Ax):
    """Verify if neighbors form a valid clique for orientation."""
    # Check if all neighbors in Nx are completely connected
    for node in Nx:
        # Get all adjacent nodes except self
        adj = [n for n in Ax if n != node]
        # Check if node is connected to all other adjacent nodes
        for other in adj:
            if G.graph[node, other] == 0 or G.graph[other, node] == 0:
                return 0
    return 1

def pdag2dag(G: GeneralGraph) -> GeneralGraph:
    """
    Convert PDAG to DAG with infinite loop protection and optimized orientation.

    Note: if there are un-orientable edges in PDAG that would necessarily introduce cycles when oriented, this method
        will NOT raise an error, but instead will orient the edges arbitrarily, and prune the graph into a DAG via 
        heuristics (feedback arc set).
    
    Parameters
    ----------
    G : GeneralGraph
        Input PDAG (-1 for undirected, 1 for directed edges)
        
    Returns
    -------
    GeneralGraph
        Output DAG with all edges oriented
    """
    nodes = G.get_nodes()
    Gd = deepcopy(G)
    
    # Remove undirected edges from DAG copy
    edges = Gd.get_graph_edges()
    for edge in edges:
        if not (edge.get_endpoint1() == Endpoint.ARROW and edge.get_endpoint2() == Endpoint.TAIL) \
            and not (edge.get_endpoint1() == Endpoint.TAIL and edge.get_endpoint2() == Endpoint.ARROW):
            Gd.remove_edge(edge)

    Gp = deepcopy(G)
    num_nodes = Gp.num_vars
    inde = np.zeros(num_nodes, dtype=int)  # 0=not processed, 1=processed
    iteration = 0
    max_iterations = num_nodes * 3  # Fail-safe for infinite loops
    
    # Initialize queue with nodes sorted by adjacency count (process least connected first)
    node_queue = deque(sorted(range(num_nodes), 
                            key=lambda x: len(np.where(Gp.graph[x] != 0)[0]),
                            reverse=True))

    while np.any(inde == 0) and iteration < max_iterations:
        iteration += 1
        current_size = len(node_queue)
        
        for _ in range(current_size):
            i = node_queue.popleft()
            if inde[i] == 1:
                continue

            sign = 0
            # Check if node has no outgoing edges
            outgoing = np.intersect1d(np.where(Gp.graph[:, i] == 1)[0], np.where(inde == 0)[0])
            if len(outgoing) == 0:
                sign += 1
                
                # Find neighbors and adjacent nodes
                neighbors = np.intersect1d(
                    np.intersect1d(np.where(Gp.graph[:, i] == -1)[0], 
                                  np.where(Gp.graph[i, :] == -1)[0]),
                    np.where(inde == 0)[0]
                )
                adjacent = np.union1d(
                    np.union1d(np.where(Gp.graph[i, :] == 1)[0],
                              np.where(Gp.graph[:, i] == 1)[0]),
                    neighbors
                )
                adjacent = np.intersect1d(adjacent, np.where(inde == 0)[0])

                if len(neighbors) > 0:
                    if check2(Gp, neighbors, adjacent):
                        sign += 1
                else:
                    sign += 1

            if sign == 2:
                # Orient all undirected edges to this node
                undirected = np.intersect1d(
                    np.where(Gp.graph[:, i] == -1)[0],
                    np.where(Gp.graph[i, :] == -1)[0]
                )
                for j in undirected:
                    Gd.add_edge(Edge(nodes[j], nodes[i], Endpoint.TAIL, Endpoint.ARROW))
                    # Remove undirected edge from working copy
                    Gp.graph[j, i] = 0
                    Gp.graph[i, j] = 0
                inde[i] = 1
            else:
                # Requeue to check later
                node_queue.append(i)

        # Early exit if queue empties unexpectedly
        if not node_queue:
            break

    # Phase 2: Fallback processing if orientation failed
    if np.any(inde == 0) or iteration >= max_iterations:
        # raise RuntimeError(f"Failed to orient PDAG after {max_iterations} iterations. "
        #                   "Graph may contain unresolvable cycles or invalid structures.")

        # Convert to adjacency matrix format for graph2dag
        adj_matrix = np.zeros((num_nodes, num_nodes))
        
        # Add successfully oriented edges
        for edge in Gd.get_graph_edges():
            if edge.get_endpoint1() == Endpoint.TAIL:
                i = nodes.index(edge.get_node1())
                j = nodes.index(edge.get_node2())
                adj_matrix[i][j] = 1

        # Add remaining undirected edges with arbitrary orientation
        remaining = np.where((Gp.graph == -1) & (Gp.graph.T == -1))
        for i, j in zip(*remaining):
            if i < j:  # Avoid duplicates
                adj_matrix[i][j] = 1  # Arbitrary i->j

        # Prune cycles using user's function
        adj_matrix = graph2dag(adj_matrix)

        # Convert back to causal-learn format
        Gd = GeneralGraph(nodes)
        for i, j in np.argwhere(adj_matrix == 1):
            Gd.add_edge(Edge(nodes[i], nodes[j], Endpoint.TAIL, Endpoint.ARROW))

    return Gd


def cpdag_to_dag(cpdag_adj):
    """
    Convert a CPDAG adjacency matrix to a DAG adjacency matrix.
    For each undirected edge i - j, we randomly assign a direction to it.
    """
    n_nodes = cpdag_adj.shape[0]

    # First construct a causallearn GeneralGraph object to represent the CPDAG
    nodes = [GraphNode(str(i)) for i in range(n_nodes)]
    edge_factory = Edges()
    cpdag_graph = MyGeneralGraph(nodes)
    # Add edges to the CPDAG graph. Call class method in Edges to add edge of different types.
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if cpdag_adj[i, j] == 1 and cpdag_adj[j, i] == -1:
                # Directed edge i -> j.
                edge = edge_factory.directed_edge(nodes[i], nodes[j])
                cpdag_graph.add_edge(edge)
            elif cpdag_adj[i, j] == -1 and cpdag_adj[j, i] == 1:
                # Directed edge j -> i.
                edge = edge_factory.directed_edge(nodes[j], nodes[i])
                cpdag_graph.add_edge(edge)
            elif cpdag_adj[i, j] == -1 and cpdag_adj[j, i] == -1:
                # Undirected edge i - j.
                edge = edge_factory.undirected_edge(nodes[i], nodes[j])
                cpdag_graph.add_edge(edge)

    # Call causallearn's built-in function to convert CPDAG to DAG
    dag = pdag2dag(cpdag_graph)
    dag_adj_cl = dag.graph   # Causallearn's DAG adjacency matrix, which has {-1, 0, 1} values.

    # Convert the DAG adjacency matrix to a 0-1 matrix
    dag_adj = np.zeros((n_nodes, n_nodes), dtype=int)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if dag_adj_cl[i, j] == 1:
                assert dag_adj_cl[j, i] == -1, "The dag adjacency matrix contains bad edges."
                dag_adj[i, j] = 1
            elif dag_adj_cl[i, j] == -1:
                assert dag_adj_cl[j, i] == 1, "The dag adjacency matrix contains bad edges."
                dag_adj[j, i] = 1
            else:
                assert dag_adj_cl[i, j] == dag_adj_cl[j, i] == 0, "The dag adjacency matrix contains bad edges."

    # Sanity check: resulting adj should only contain 0s and 1s, and it should be a DAG
    assert np.all(np.isin(dag_adj, [0, 1])), "The resulting adjacency matrix should only contain 0s and 1s."
    assert is_dag(dag_adj), "The resulting adjacency matrix somehow is not a DAG."

    return dag_adj


def main():
    # Create argparse object
    parser = argparse.ArgumentParser(description="Compute the CPDAG from the ground-truth DAG.")

    parser.add_argument("--data_dir", type=str, default="data/synthetic_binary/n_10.N_10000.r_2.batch_1", 
        help="Directory containing the data files.")

    args = parser.parse_args()

    # Load the ground-truth dag
    data_name = os.path.basename(args.data_dir)

    try:
        dag_name = f"{data_name}.dag.npy"
        # Load DAG array
        dag_array = np.load(os.path.join(args.data_dir, dag_name))
    except FileNotFoundError:
        # Otherwise, try to load from {data_name}.dag.txt, which is a flattened list of 0s and 1s separated by spaces
        dag_name = f"{data_name}.dag.txt"
        dag_array = np.loadtxt(os.path.join(args.data_dir, dag_name), dtype=int)
        if dag_array.ndim == 1:
            n_nodes = np.sqrt(dag_array.shape[0])
            assert n_nodes.is_integer(), "The number of nodes is not an integer. The .dag.txt file may be corrupted."
            n_nodes = int(n_nodes)
            dag_array = dag_array.reshape((n_nodes, n_nodes))
        elif dag_array.ndim == 2:
            n_nodes = dag_array.shape[0]
            assert dag_array.shape == (n_nodes, n_nodes), "The .dag.txt file is not a square matrix. The .dag.txt file may be corrupted."
        else:
            raise ValueError("The .dag.txt file is not a 1D or 2D array. The .dag.txt file may be corrupted.")
        # For future convenience, save the reshaped array as a .npy file
        np.save(os.path.join(args.data_dir, f"{data_name}.dag.npy"), dag_array)
        print(f"Loaded DAG array from {dag_name}.")
        print(f"Saved reshaped DAG array to {data_name}.dag.npy.")

    # Convert the DAG array to a CPDAG adjacency matrix
    cpdag_adj = dag_to_cpdag(dag_array)

    np.save(os.path.join(args.data_dir, f"{data_name}.dsep_cpdag.npy"), cpdag_adj)

    # Save the converted CPDAG adjacency matrix to file
    converted_cpdag_adj = convert_cpdag_to_01(cpdag_adj)
    np.save(os.path.join(args.data_dir, f"{data_name}.dsep_cpdag_01.npy"), converted_cpdag_adj)

    # Sanity check: compute the F1 score of the original ground-truth DAG, against the CPDAG returned by the PC algorithm
    f1_results = cpdag_f1_score(dag_array, converted_cpdag_adj)
    print(f"F1 scores of the original ground-truth DAG against the CPDAG returned by the PC algorithm:")
    for key, value in f1_results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

if __name__ == "__main__":
    main()
    