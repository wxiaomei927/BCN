"""
    Causal discovery on synthetic binary data with ModelFreeDAGFNFPDLP model.
"""
from functools import partial
import argparse
import json
import math

import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn.functional as F
import wandb

try:
    import os
    from dagpa import ModelFreeDAGFPFNDLP
    from utils import set_random_seed, create_hash, is_dag, true_d_sep
    from ci import compute_pvalues
    from eval import DAG_METRICS, DAG_VS_CPDAG_METRICS, CPDAG_METRICS, CI_METRICS, ALL_METRICS, METRIC_DIRECTION
    from true_cpdag import dag_to_cpdag, cpdag_to_dag
except ImportError:
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from dagpa import ModelFreeDAGFPFNDLP
    from utils import set_random_seed, create_hash, is_dag, true_d_sep
    from ci import compute_pvalues
    from eval import DAG_METRICS, DAG_VS_CPDAG_METRICS, CPDAG_METRICS, CI_METRICS, ALL_METRICS, METRIC_DIRECTION
    from true_cpdag import dag_to_cpdag, cpdag_to_dag


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class EvalCallback:
    """
    Eval callback class. Record additional presisting information.
    """
    def __init__(self, save_dir, dag_true, cpdag_true, weights_true=None, save_checkpoint=True):
        """
        If save_checkpoint is True, will save every model checkpoint per evaluation step.
        """
        self.save_dir = save_dir
        self.dag_true = dag_true
        self.cpdag_true = cpdag_true
        self.weights_true = weights_true
        self.save_checkpoint = save_checkpoint

        n_nodes = dag_true.shape[0] if dag_true is not None else 0
        max_edges = n_nodes * (n_nodes - 1) / 2

        # Some constants
        self.default_metric_values = {
            k: 0.0 if v == "up" else max_edges for k, v in METRIC_DIRECTION.items()
        }

        # Initialize buffer dictionary to store the best metric values
        self.best_metrics = {
            k: 0.0 if v == "up" else max_edges for k, v in METRIC_DIRECTION.items()
        }
        self.best_metrics_when_dag = {
            k: 0.0 if v == "up" else max_edges for k, v in METRIC_DIRECTION.items()
        }

        # If dag_true is given, compute and store its implied ground-truth CI Statements
        if dag_true is not None:
            self.dag_true_G = nx.from_numpy_array(dag_true, create_using=nx.DiGraph)
            self.true_ci = true_d_sep(self.dag_true_G, n_nodes).cpu().numpy()

    def compute_metric(self, metric_name, graph_pred, graph_true, dagness, results):
        """
        Compute and do the bookkeeping for the specified metric.
        """
        metric_func = ALL_METRICS[metric_name]
        # Compute metric
        metric_value = metric_func(graph_pred, graph_true)
        metric_value_when_dag = metric_value if dagness else self.default_metric_values[metric_name]
        # Update the best metric values
        if METRIC_DIRECTION[metric_name] == "up":
            self.best_metrics[metric_name] = max(self.best_metrics[metric_name], metric_value)
            self.best_metrics_when_dag[metric_name] = max(self.best_metrics_when_dag[metric_name], metric_value_when_dag)
        else:
            self.best_metrics[metric_name] = min(self.best_metrics[metric_name], metric_value)
            self.best_metrics_when_dag[metric_name] = min(self.best_metrics_when_dag[metric_name], metric_value_when_dag)
        # Update the logging dictionary
        results[metric_name] = metric_value
        results[f"{metric_name}_when_dag"] = metric_value_when_dag
        # Log the best metric values
        results[f"best_{metric_name}"] = self.best_metrics[metric_name]
        results[f"best_{metric_name}_when_dag"] = self.best_metrics_when_dag[metric_name]
        return results
            
    def __call__(self, model, i, results, **kwargs):
        # Get model's binary adjacency matrix
        dag_pred = model.G.cpu().numpy()
        dagness = is_dag(dag_pred)
        # Other constants

        # If ground-truth DAG is specified, compute all the dag-vs-dag metrics
        test_results = {}
        if self.dag_true is not None:
            for metric in DAG_METRICS:
                test_results = self.compute_metric(metric, dag_pred, self.dag_true, dagness, test_results)
            for metric in CI_METRICS:
                # Here we overload the `graph_true` argument but the content is the CI statements
                test_results = self.compute_metric(metric, dag_pred, self.true_ci, dagness, test_results)

        # If ground-truth CPDAG is specified, compute all dag-vs-cpdags and cpdags-vs-cpdags metrics
        if self.cpdag_true is not None:
            # Compute all the dag-vs-cpdags metrics
            for metric in DAG_VS_CPDAG_METRICS:
                test_results = self.compute_metric(metric, dag_pred, self.cpdag_true, dagness, test_results)
            # Compute all the cpdags-vs-cpdags metrics. Only compute if the predicted DAG is a DAG.
            # For this part, we need to convert the predicted DAG to a CPDAG
            if dagness:
                cpdag_pred = dag_to_cpdag(dag_pred)
                for metric in CPDAG_METRICS:
                    test_results = self.compute_metric(metric, cpdag_pred, self.cpdag_true, dagness, test_results)

        # Put "test/" prefix to all the metrics, and merge with results dict
        prefix = kwargs.get("prefix", "test")
        test_results = {f"{prefix}/{k}": v for k, v in test_results.items()}
        results.update(test_results)

        # Log to wandb
        wandb.log(results) 

        # Also write the results to a jsonl file
        # Create the file if it doesn't exist
        log_file = os.path.join(self.save_dir, "eval_results.jsonl")
        if not os.path.exists(log_file):
            with open(log_file, "w") as f:
                f.write("")
        # Append the results to the file
        with open(log_file, "a") as f:
            json.dump(results, f)
            f.write("\n")

        # Optionally, save the model checkpoint to disk
        if self.save_checkpoint:
            checkpoint_path = os.path.join(self.save_dir, f"checkpoint_{i}.pt")
            torch.save(model.weights, checkpoint_path)


class FinalEvalCallback:
    """
    Final evaluation on the top-k samples.
    """
    def __init__(self, eval_callback, total_steps):
        # Single sample evaluation callback. Should be an instance of EvalCallback
        assert isinstance(eval_callback, EvalCallback), "eval_callback should be an instance of EvalCallback"
        self.eval_callback = eval_callback
        self.total_steps = total_steps

    def __call__(self, model, best_dags):
        # Return if no best DAGs are found
        if len(best_dags) == 0:
            print("No best DAGs found. Skipping final evaluation.")
            return
        # Call single-sample eval_callback to Evaluate on the best DAG
        best_score, best_weights = best_dags[0]
        model.init_weights(best_weights)
        self.eval_callback(
            model,
            self.total_steps + 1,
            {},      # Empty model evaluation dict
            prefix="final",
        )

        # TODO: Evaluate on the full set of top-k samples
        pass


def main():

    parser = argparse.ArgumentParser(description="Model-Free Causal Discovery")

    # Experiment parameters
    parser.add_argument("--experiment_name", type=str, default="synthetic_binary", help="Name of the experiment")
    parser.add_argument("--data_path", type=str, default="data/synthetic_binary.csv", help="Path to the synthetic binary data")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--pvals_cache_dir", type=str, default="cache", help="Cache dir of p values matrix for the specified dataset to avoid recomputation")
    parser.add_argument("--save_checkpoint", action="store_true", help="Save the model checkpoint to disk EVERY evaluation step")
    # Data independence test parameters
    parser.add_argument("--indep_test_name", type=str, default="fisher_z", help="Name of the independence test to use")
    parser.add_argument("--debug_with_true_dsep", action="store_true", help="DEBUG ONLY! If specified, will use the ground-truth d-separation statements rather than data p-valuies as inputs to the model.")
    # DAG model parameters
    parser.add_argument("--alpha", type=float, default=1e-5, help="Alpha parameter for the LogMeanExp (LME) logarithmic t-conorm operation")
    parser.add_argument("--binary_threshold", type=float, default=0.5, help="Threshold for binarizing the edge weights into binary adjacency matrix")
    parser.add_argument("--max_path_length", type=int, default=50, help="Maximum path length for the Bellman-Ford Reachability computation")
    parser.add_argument("--use_cache", action="store_true", help="Use cached reachability matrix in Bellman-Ford computation to save memory")
    parser.add_argument("--reuse_R_for_U", action="store_true", help="Whether to reuse reachability Bellman-Ford for unreachability and d-separation computation. If False, will separately compute Bellman-Ford unreachability, but this may cause numerical issues due to error accumulation.")
    parser.add_argument("--debug_init_true_dag", action="store_true", help="DEBUG ONLY! If specified, will initialize the model with the ground-truth DAG. This is only for debugging purposes and should not be used in production.")
    parser.add_argument("--init_cpdag_suffix", type=str, default="", help="Optional txt files name suffix of the CPDAG from which to initialize the model. If specified, will overall other init options")
    # Sampling and Multi-Task Gradient parameters
    parser.add_argument("--support_logits", type=str, default="[-2.0,0.0,2.0]", help="The sigmoid logits for the support of the binary edge random variables. Delimited by a comma, enclosed in square brackets.")
    parser.add_argument("--init_logits_idx", type=int, default=0, help="The index of the support logits to use for initialization. 0 for the first element, -1 for the last element.")
    parser.add_argument("--s", type=float, default=3.0, help="DAG constraint boundary")
    parser.add_argument("--dlp_step_size", type=float, default=0.1, help="Step size for the Discrete Longevian Proposal (DLP) sampler")
    parser.add_argument("--mtl_method", type=str, choices=["ls", "pcgrad", "dwa", "imtl", "rlw", "cagrad", "nashmtl", "mgda", "dagfpfn"], default="pcgrad", help="Multi-task learning method.")
    # Training parameters
    parser.add_argument("--n_epochs", type=int, default=1000, help="Number of optimization steps")
    parser.add_argument("--alpha_init", type=float, default=0.01, help="Initial value of the alpha parameter for the LogMeanExp (LME) logarithmic t-conorm operation in training mode")
    parser.add_argument("--alpha_decay", type=float, default=0.0, help="Exponential decay rate of the alpha parameter for the LogMeanExp (LME) logarithmic t-conorm operation in training mode")
    parser.add_argument("--checkpoint", type=int, default=1, help="Evaluate every n iterations")
    parser.add_argument("--top_k", type=int, default=10, help="Keep track of the top k best DAGs as output samples. Note that the final number of output samples may be smaller than k.")
    parser.add_argument("--eval_before_fit", action="store_true", help="Evaluate the model before first optimization epoch")
    parser.add_argument("--eval_pruned_dag", action="store_true", help="Evaluate the model after its weights are pruned to a DAG via heuristics. This ensures that every step of the optimization process is evaluating a DAG.")
    parser.add_argument("--debug_gradients", action="store_true", help="DEBUG ONLY! If specified, print gradient direction to the ground-truth DAG. This is only for debugging purposes and should not be used in production.")
    # WandB parameters
    parser.add_argument("--wandb", action="store_true", help="Use Weights & Biases for logging")
    parser.add_argument("--wandb-entity", type=str, required=False, help="Weights & Biases team name/account username")
    parser.add_argument("--wandb-project", type=str, required=False, help="Weights & Biases project name")
    parser.add_argument("--wandb-job-type", type=str, required=False, default="debug", help="Weights & Biases job type")

    args, remaining_args = parser.parse_known_args()
    # Parse support_logits argument as a list of floats
    args.support_logits = eval(args.support_logits)

    # Create subparsers for MTL-method-specific parameters
    mtl_parser = argparse.ArgumentParser()
    if args.mtl_method == "ls":
        mtl_parser.add_argument("--task_weights", type=str, default="[1.0,1.0,1.0,1.0,1.0]", help="Linear scalarization(combination) weights for each task loss: 0th-order False Positive, 1st-order False Positive, 0th-order False Negative, 1st-order False Negative, Dagness. Delimited by comma, enclosed in square brackets.")
    elif args.mtl_method == "pcgrad":
        mtl_parser.add_argument("--reduction", type=str, choices=["mean", "sum"], default="sum", help="If 'mean', the gradients will be averaged over the number of tasks (5).")
    elif args.mtl_method == "dwa":
        mtl_parser.add_argument("--iteration_window", type=int, default=10, help="Number of iterations to average to get the iteration loss.")
        mtl_parser.add_argument("--temp", type=float, default=2.0, help="Temperature for the DWA method.")
    elif args.mtl_method == "cagrad":
        mtl_parser.add_argument("--cagrad_c", type=float, default=0.4, help="CAGrad parameter.")
    elif args.mtl_method == "nashmtl":
        mtl_parser.add_argument("--update_weights_every", type=int, default=5, help="Update weights per n iterations.")
        mtl_parser.add_argument("--optim_niter", type=int, default=20, help="Number of iterations to optimize the Nash equilibrium.")
        mtl_parser.add_argument("--max_norm", type=float, default=1.0, help="Max norm for the NashMTL method.")
    elif args.mtl_method == "mgda":
        mtl_parser.add_argument("--normalization", type=str, choices=["norm", "loss", "loss+", "none"], default="norm", help="Normalization method for the MGDA method.")
    elif args.mtl_method == "dagfpfn":
        mtl_parser.add_argument("--threshold", type=float, default=0.15, help="Threshold for the phase transition in the DAG-FP-FN method.")

    # Parse the remaining arguments
    mtl_args = mtl_parser.parse_args(remaining_args)
    if args.mtl_method == "ls":
        mtl_args.task_weights = eval(mtl_args.task_weights)
    mtl_args = vars(mtl_args)
    #
    if args.mtl_method == "cagrad":
        mtl_args["c"]=  mtl_args["cagrad_c"]
        del mtl_args["cagrad_c"]

    # Set pytorch print to NOT use scientific notation
    torch.set_printoptions(sci_mode=False)

    # Set random seed for reproducibility
    set_random_seed(args.seed)

    # Load data
    data_name = os.path.basename(args.data_path)[:-4]  # Remove the '.csv' extension
    data_df = pd.read_csv(args.data_path)
    data_np = data_df.to_numpy()
    data_torch = torch.tensor(data_np, dtype=torch.long, device=DEVICE)

    # Also read the ground-truth DAG if available
    dag_true = None
    dag_true_path = os.path.join(os.path.dirname(args.data_path), data_name + ".dag.npy")
    if os.path.exists(dag_true_path):
        dag_true = np.load(dag_true_path)
        print(f"\nLoaded ground-truth DAG from {dag_true_path}\n")
    else:
        print(f"\nGround-truth DAG not found at {dag_true_path}\n")

    n_nodes = data_np.shape[1]
    print(f"Data shape: {data_np.shape}")

    # Also read the ground-truth CPDAG if available
    # Note: this should be the CPDAG obtained from the CI Statements given by the ground-truth DAG
    cpdag_true = None
    cpdag_true_path = os.path.join(os.path.dirname(args.data_path), data_name + ".dsep_cpdag.npy")
    if os.path.exists(cpdag_true_path):
        cpdag_true = np.load(cpdag_true_path)
        print(f"\nLoaded ground-truth CPDAG from {cpdag_true_path}\n")
    else:
        print(f"\nGround-truth CPDAG not found at {cpdag_true_path}\n")

    # Initialize Weights & Biases logging, and log the arguments for this run
    run_config = vars(args)
    run_hash = create_hash(str(vars(args)))
    run_config["run_hash"] = run_hash
    wandb.init(
            mode="online" if args.wandb else "disabled",  # Turn on wandb logging only if --wandb is set
            project=args.wandb_project,
            entity=args.wandb_entity,
            job_type=args.wandb_job_type,
            config=run_config)
    # Custom run name: run hash + model name + task/dataset name
    wandb.run.name = f"{args.experiment_name}_{data_name}_{run_hash}"
    print(f"\n### Run Hash: {run_hash} ###\n")

    # Create the save directory
    save_dir = os.path.join("results", args.experiment_name, data_name, run_hash)
    os.makedirs(save_dir, exist_ok=True)

    # Compute CI Statements p-values from data. Use cache if available.
    # First check if there is a precomputed p-values matrix in the data directory.
    # If not, compute the p-values matrix from the data.
    pvals_file = os.path.join(os.path.dirname(args.data_path), data_name + f".{args.indep_test_name}.npy")
    if os.path.exists(pvals_file):
        pvals_matrix = np.load(pvals_file)  # (n+1, n, n)
        # Pre-processing to remove bad values
        # Replace NaN with 0.5 to represent maximum uncertainty
        pvals_matrix[np.isnan(pvals_matrix)] = 0.5
        # Clip p-values to be in the range [0, 1]
        pvals_matrix = np.clip(pvals_matrix, 0.0, 1.0)
        # Shape check: if the shape is (n, n, n+1), transpose to (n+1, n, n)
        if pvals_matrix.shape == (n_nodes, n_nodes, n_nodes + 1):
            pvals_matrix = np.transpose(pvals_matrix, (2, 0, 1))
        # Check shape
        assert pvals_matrix.shape == (n_nodes + 1, n_nodes, n_nodes), f"Invalid shape for fisher_exact p-values matrix: {pvals_matrix.shape}. Expected (n+1, n, n)."
        # Finally, convert to torch tensor
        pvals_matrix = torch.tensor(pvals_matrix, dtype=torch.float32)
    else:
        if len(args.pvals_cache_dir) > 0:
            os.makedirs(args.pvals_cache_dir, exist_ok=True)
            pvals_cache_path = os.path.join(args.pvals_cache_dir, f"{data_name}_{args.indep_test_name}_pvals.pt")
            if os.path.exists(pvals_cache_path):
                pvals_matrix = torch.load(pvals_cache_path)     # (n+1, n, n)
            else:
                pvals_matrix = compute_pvalues(data_torch, test_name=args.indep_test_name, negate=False)  # (n+1, n, n)
                torch.save(pvals_matrix, pvals_cache_path)
        else:
            pvals_matrix = compute_pvalues(data_torch, test_name=args.indep_test_name, negate=False)  # (n+1, n, n)
            
    # DEBUG ONLY! Use the ground-truth d-separation statements rather than data p-values
    if args.debug_with_true_dsep:
        assert dag_true is not None, "Ground-truth DAG is required for debug mode. Cannot find it at: " + dag_true_path
        # Convert the ground-truth DAG d-separation statements to a mock p-values matrix.
        #     d-sep == 1  =>  p-value -> 1.0, meaning null hypothesis (independence) is true
        #     d-sep == 0  =>  p-value -> 0.0, meaning null hypothesis (independence) is false
        dag_true_G = nx.from_numpy_array(dag_true, create_using=nx.DiGraph)
        pvals_matrix = true_d_sep(dag_true_G, n_nodes)

    torch.autograd.set_detect_anomaly(True)

    # Create model
    model = ModelFreeDAGFPFNDLP(
        # Base ModelFreeDAG parameters
        n_nodes, 
        alpha=args.alpha, 
        binary_threshold=args.binary_threshold, 
        max_path_length=args.max_path_length,
        use_cache=args.use_cache,
        reuse_R_for_U=args.reuse_R_for_U,
        # ModelFreeDAGFPFNDLP parameters
        support_logits=args.support_logits,
        init_logits_idx=args.init_logits_idx,
        s=args.s,
        step_size=args.dlp_step_size,
        mtl_method=args.mtl_method,
        mtl_kwargs=mtl_args,
        device=DEVICE)
    
    # If specified, load the CPDAG from which to initialize the model
    if len(args.init_cpdag_suffix) > 0:
        # Load the CPDAG from the specified file
        cpdag_init_path = os.path.join(os.path.dirname(args.data_path), f"{data_name}.{args.init_cpdag_suffix}")
        cpdag_init = np.loadtxt(cpdag_init_path, dtype=int)
        # Sanity check: the CPDAG should be a square matrix, and have values in {-1, 0, 1}
        assert cpdag_init.ndim == 2 and cpdag_init.shape[0] == cpdag_init.shape[1], "The initializing CPDAG is not a square matrix."
        assert cpdag_init.shape[0] == n_nodes, f"The initializing CPDAG has a different number of nodes than the data. Expected {n_nodes}, got {cpdag_init.shape[0]}."
        # If the CPDAG is actually the k-essential graph from kPC algorithm, it may contain circle edges with value 2.
        # If so, convert them to -1.
        if "kPC" in args.init_cpdag_suffix:
            assert np.all(np.isin(cpdag_init, [-1, 0, 1, 2])), "The initializing CPDAG has values other than -1, 0, 1, 2."
            # Convert any occurrences of 2 to -1, treating the k-essential graph as though it were a CPDAG
            cpdag_init[cpdag_init == 2] = -1
        assert np.all(np.isin(cpdag_init, [-1, 0, 1])), "The initializing CPDAG has values other than -1, 0, 1."
        # Convert the CPDAG to a DAG. Edge direction for unidirected edges is determined randomly.
        dag_init = cpdag_to_dag(cpdag_init)
        # Convert to torch tensor
        dat_init = torch.tensor(dag_init, dtype=torch.long, device=DEVICE)
        # Convert to the weights tensor - 0 for first logit and 1 for last logit in support_logits
        dag_init_weights = (dat_init == 0) * args.support_logits[0] + (dat_init == 1) * args.support_logits[-1]
        # Initialize the model with the CPDAG
        model.init_weights(dag_init_weights)
    
    # DEBUG ONLY! Re-initialize the model with the ground-truth DAG
    weights_true = None
    if dag_true is not None:
        dag_true_tensor = torch.tensor(dag_true, dtype=torch.long, device=DEVICE)
        weights_true = (dag_true_tensor == 0) * args.support_logits[0] + (dag_true_tensor == 1) * args.support_logits[-1]
    if args.debug_init_true_dag:
        # Initialize the model with the ground-truth DAG
        assert dag_true is not None, "Ground-truth DAG is required for debug mode. Cannot find it at: " + dag_true_path
        model.init_weights(weights_true)
    
    # Create eval callback
    eval_callback = EvalCallback(
        save_dir, dag_true, cpdag_true, weights_true, 
        save_checkpoint=args.save_checkpoint)
    final_eval_callback = FinalEvalCallback(
        eval_callback, args.n_epochs)

    # Fit the data
    W_samples = model.sample(
        pvals_matrix,
        n_epochs=args.n_epochs,
        alpha_init=args.alpha_init,
        alpha_decay=args.alpha_decay,
        checkpoint=args.checkpoint,
        top_k=args.top_k,
        eval_callback=eval_callback,
        final_eval_callback=final_eval_callback,
        eval_before_fit=args.eval_before_fit,
        eval_pruned_dag=args.eval_pruned_dag,
        debug_gradients=args.debug_gradients,
    )

    # Save all the top-k samples to disk
    torch.save(W_samples, os.path.join(save_dir, "W_samples.pt"))   


if __name__ == '__main__':
    main()
