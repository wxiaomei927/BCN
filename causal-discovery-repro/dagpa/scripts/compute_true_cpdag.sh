#!/bin/bash
set -e

# This script computes the true CPDAG of a given collection of datasets in batch.

# Data meta folder
# DATA_FOLDER="data/paper_1"
DATA_FOLDER="data/paper_1_SF"    # Scale-Free data

# Data config combinations
n_RANGE=(10 50)
r_RANGE=(2 4)
N_RANGE=(100 1000 10000 100000)
NUM_BATCHES=10

# Call python true_cpdag.py script for each combination of parameters
for n in "${n_RANGE[@]}"; do
    for r in "${r_RANGE[@]}"; do
        for N in "${N_RANGE[@]}"; do
            for ((i=0; i<NUM_BATCHES; i++)); do
                # Construct the output file name
                # DATA_DIR="n_10.N_10000.r_2.batch_1"
                DATA_DIR="n_${n}.r_${r}.N_${N}.batch_${i}"
                
                # Call the Python script with the parameters
                python true_cpdag.py --data_dir "${DATA_FOLDER}/${DATA_DIR}"
            done
        done
    done
done
