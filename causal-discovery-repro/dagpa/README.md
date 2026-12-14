# DAGPA: Differentiable Constraint-Based Causal Discovery

This is the official implementation of the NeurIPS 2025 paper "Differentiable Constraint-Based Causal Discovery." [link to paper](https://arxiv.org/abs/2510.22031)

## Getting Started

Install requirements
```bash
pip install -r requirements.txt
```

## Run experiments

All datasets used in the paper are available in the `data` folder. 

For example, to run the experiments on one of the the synthetic binary datasets with ER graph, 10 nodes edge ratio 2, and 1000 samples, use the following command:

```bash
python main.py --experiment_name synthetic_binary --data_path data/paper_1/n_10.r_2.N_1000.batch_0/n_10.r_2.N_1000.batch_0.csv --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 3.0 --dlp_step_size 1.5 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
```

Several important parameters are:
- `--data_path`: Must point to the dataset CSV file, which is a tabular data with `n` rows and `d` columns, where `n` is the number of samples and `d` is the number of variables.
- `--indep_test_name`: The name of the independence test to use. Will check if a npy file with the same file basename as the `--data_path` exists in the same data directory. For example if `--data_path` is `data/paper_1/n_10.r_2.N_1000.batch_0/n_10.r_2.N_1000.batch_0.csv`, and `--indep_test_name` is `fisher_z`, then the code will look for `data/paper_1/n_10.r_2.N_1000.batch_0/n_10.r_2.N_1000.batch_0.fisher_z.npy` and treat it as the precomputed independence test p-values matrix. This matrix must be of shape either `(d + 1, d, d)` or `(d, d, d + 1)`. Otherwise, will compute the p-values on the fly using the causal-learn package. Available on-the-fly tests are `fisherz`, `chisq`, `kci`, `gsq`.
- `--alpha`, `--alpha_init`, and `--alpha_decay`: The all corresponds to the alpha parameter in the LogMeanExp t-conorm operator. `--alpha` is used during evaluation, so set it to a very small value (e.g. `1e-5`) for approximation accuracy. `--alpha_init` and `--alpha_decay` are used during training, so don't set them to too small values to ensure meaningful gradients. In the paper we used `--alpha_init 0.01` and `--alpha_decay 0.0`, which means that the alpha value will not change during training.
- `--support_logits`: A list of logit values that the model parameters can take on during DLP sampling. In the paper, we used `[-2.0, 0.0, 2.0]`.
- `--s`: The M-matrix domain size from [DAGMA](https://arxiv.org/abs/2209.08037). In the paper, we used `3.0` for small graphs (< 20 nodes) and `8.0` for larger graphs.
- `--dlp_step_size`: The most important hyperparameter that affects convergence for DLP sampling. We suggest always do a hyperparameter search for this value for each dataset.
- `--mtl_method`: The multi-task learning method to address gradient conflict issues. In the paper, we use [PCGrad](https://arxiv.org/abs/2001.06782).
- `--top_k`: The number of best DAGs to return as output, according to the DAG selection score.
- `--eval_pruned_dag`: If set, at each step, the current graph will be pruned to a DAG by removing the edges from the feedback arc set, and then be evaluated. 

After the experiment is finished, you may find under `<experiment_name>/<data_name>/<run_hash>` (`run_hash` is automatically generated from the command line arguments) the following files:
- `eval_results.jsonl`: Contains evaluation results for all DAGs sampled during the experiment.
- `W_samples.pt`: Contains all `top_k` best sampled DAGs, where `W_samples[i]` is a tensor of shape `(d, d)`.
- (Optionally) `checkpoint_{i}.pt`: If `--checkpoint` is set, the model parameters will be saved at every `i`-th epoch.

More experiment command examples can be found in the `run_experiments.sh` script.


## Run your own dataset

To run DAGPA on your own dataset, format the dataset folder as follows:

- Suppose the dataset folder is named `my_dataset` and placed under `data/`. The data CSV file must be named `my_dataset.csv`.
- To enable DAG-based evaluation metrics, you must provide a `my_dataset.dag.npy` and/or `my_dataset.dag.txt` file that contains a binary, square numpy array of shape `(d, d)` that represents the ground-truth DAG adjacency matrix.
- Then, to further enable CPDAG-based evaluation metrics, generate the ground-truth CPDAG from the DAG using the following command:
```bash
python true_cpdag.py --data_dir data/my_dataset
```
This will create a `my_dataset.dsep_cpdag.npy` file that contains the ground-truth CPDAG.
- Optionally, include a pre-computed independence test p-value matrix in the same folder, for example `my_dataset.fisher_z.npy`. The matrix must be of shape `(d + 1, d, d)` or `(d, d, d + 1)`. The first slice is the 0th-order (unconditional) independence tests, and the following slices are the 1st-order (conditional) independence tests for each variable. That is, `[i + 1, :, :]` or `[:, :, i + 1]` corresponds to independence tests conditioned on the `i`-th variable.

Then you can run DAGPA on your dataset using the same command as above, but with `--data_path data/my_dataset/my_dataset.csv` and `--indep_test_name fisher_z` (or any other test you have pre-computed).
