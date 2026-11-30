#!/bin/bash
# Search a sign dictionary with query videos.
# Produces a CSV of the top-5 dictionary entries per query and one side-by-side
# .mp4 per query (query clip + top-5 matches + ground-truth entry).
#
# Usage: bash script/search_dictionary.sh [ROOT] [extra flags]
#
# ROOT (default: data/my_dictionary) must contain
#   queries/pose/*.h5       query clips, any name, e.g. query_001.h5
#   dictionary/pose/*.h5    one entry per gloss, e.g. LOOK.h5 (LOOK_2.h5 for a second)
#   queries/videos/, dictionary/videos/   optional RGB videos with the same
#                           stems; without them a skeleton PNG is saved instead.
#   queries/labels.csv      optional `query,gloss` ground truth, enables metrics
# Weights: $SIGNSEEK_CKPT if set, otherwise downloaded from the Hugging Face Hub.
set -euo pipefail

ROOT=${1:-data/my_dictionary}
shift || true

EXTRA=()
if [ -d "$ROOT/queries/videos" ] && [ -d "$ROOT/dictionary/videos" ]; then
    EXTRA=(--query_rgb_dir "$ROOT/queries/videos" --dictionary_rgb_dir "$ROOT/dictionary/videos")
fi
if [ -f "$ROOT/queries/labels.csv" ]; then
    EXTRA+=(--query_labels "$ROOT/queries/labels.csv")
fi

python search_dictionary.py \
    --query_dir      "$ROOT/queries/pose" \
    --dictionary_dir "$ROOT/dictionary/pose" \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --batch_size 1 \
    --num_workers 8 \
    --output_dir output/dictionary_search/ \
    --top_k 5 \
    "$@"
