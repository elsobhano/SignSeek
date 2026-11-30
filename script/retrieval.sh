#!/bin/bash
# Retrieval evaluation on a dataset's test split (train split = dictionary).
#
# Usage:  bash script/retrieval.sh <dataset> [extra run_retrieval.py flags]
#         dataset: WLASL | ASL_Citizen | NMF_CSL
#
# Weights: $SIGNSEEK_CKPT if set, otherwise downloaded from the Hugging Face Hub.
set -euo pipefail

DATASET=${1:?usage: bash script/retrieval.sh <WLASL|ASL_Citizen|NMF_CSL> [flags]}
shift

python run_retrieval.py \
    --dataset "$DATASET" \
    --batch-size 1 \
    --num_workers 8 \
    --output_dir output/retrieval/ \
    "$@"
