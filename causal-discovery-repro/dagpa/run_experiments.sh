#!/bin/bash
set -e

#### Run all experiments in the paper

# Run synthetic binary dataset, ER graph, 10 nodes
R_VALUES=(2 4)
N_VALUES=(100 1000 10000 100000)
NUM_BATCHES=10

for r in "${R_VALUES[@]}"; do
    for N in "${N_VALUES[@]}"; do
        for batch_id in $(seq 1 $NUM_BATCHES); do
            # Hyperparameter search on dlp_step_size
            STEP_SIZES=(0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2)
            #
            for dlp_step_size in "${STEP_SIZES[@]}"; do
                python main.py --experiment_name synthetic_binary_er \
                --data_path data/paper_1/n_10.r_${r}.N_${N}.batch_${batch_id}/n_10.r_${r}.N_${N}.batch_${batch_id}.csv \
                --dlp_step_size $dlp_step_size \
                --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 3.0 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
            done
        done
    done
done

# Run synthetic binary dataset, ER graph, 50 nodes
R_VALUES=(2 4)
N_VALUES=(100 1000 10000 100000)
NUM_BATCHES=10

for r in "${R_VALUES[@]}"; do
    for N in "${N_VALUES[@]}"; do
        for batch_id in $(seq 1 $NUM_BATCHES); do
            # Hyperparameter search on dlp_step_size
            STEP_SIZES=(0.31 0.32 0.33 0.34 0.35 0.36 0.37 0.38)
            #
            for dlp_step_size in "${STEP_SIZES[@]}"; do
                python main.py --experiment_name synthetic_binary_er \
                --data_path data/paper_1/n_50.r_${r}.N_${N}.batch_${batch_id}/n_50.r_${r}.N_${N}.batch_${batch_id}.csv \
                --dlp_step_size $dlp_step_size \
                --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 8.0 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
            done
        done
    done
done

# Run synthetic binary dataset, SF graph, 10 nodes
R_VALUES=(2 4)
N_VALUES=(100 1000 10000 100000)
NUM_BATCHES=10

for r in "${R_VALUES[@]}"; do
    for N in "${N_VALUES[@]}"; do
        for batch_id in $(seq 1 $NUM_BATCHES); do
            # Hyperparameter search on dlp_step_size
            STEP_SIZES=(0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2)
            #
            for dlp_step_size in "${STEP_SIZES[@]}"; do
                python main.py --experiment_name synthetic_binary_sf \
                --data_path data/paper_1_SF/n_10.r_${r}.N_${N}.batch_${batch_id}/n_10.r_${r}.N_${N}.batch_${batch_id}.csv \
                --dlp_step_size $dlp_step_size \
                --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 3.0 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
            done
        done
    done
done

# Run synthetic binary dataset, SF graph, 50 nodes
R_VALUES=(2 4)
N_VALUES=(100 1000 10000 100000)
NUM_BATCHES=10

for r in "${R_VALUES[@]}"; do
    for N in "${N_VALUES[@]}"; do
        for batch_id in $(seq 1 $NUM_BATCHES); do
            # Hyperparameter search on dlp_step_size
            STEP_SIZES=(0.31 0.32 0.33 0.34 0.35 0.36 0.37 0.38)
            #
            for dlp_step_size in "${STEP_SIZES[@]}"; do
                python main.py --experiment_name synthetic_binary_sf \
                --data_path data/paper_1_SF/n_50.r_${r}.N_${N}.batch_${batch_id}/n_50.r_${r}.N_${N}.batch_${batch_id}.csv \
                --dlp_step_size $dlp_step_size \
                --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 8.0 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
            done
        done
    done
done

# Run Sachs dataset
# Hyperparameter search on dlp_step_size
STEP_SIZES=(0.76 0.78 0.80 0.82 0.84 0.86 0.88 0.90)
#
for dlp_step_size in "${STEP_SIZES[@]}"; do
    python main.py --experiment_name sachs \
    --data_path data/sachs_data_array_discretized/sachs_data_array_discretized.csv \
    --dlp_step_size $dlp_step_size \
    --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 3.0 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
done

# Run Lucas dataset
# Hyperparameter search on dlp_step_size
STEP_SIZES=(0.76 0.78 0.80 0.82 0.84 0.86 0.88 0.90)
#
for dlp_step_size in "${STEP_SIZES[@]}"; do
    python main.py --experiment_name lucas \
    --data_path data/lucas0_train/lucas0_train.csv \
    --dlp_step_size $dlp_step_size \
    --seed 0 --pvals_cache_dir cache --indep_test_name fisher_z --alpha 1e-5 --support_logits "[-2.0,0.0,2.0]" --s 3.0 --mtl_method pcgrad --n_epochs 1000 --alpha_init 0.01 --alpha_decay 0.0 --checkpoint 1 --top_k 10 --eval_before_fit --eval_pruned_dag
done
    

