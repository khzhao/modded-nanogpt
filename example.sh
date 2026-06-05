#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export WANDB_LOG="1"
export WANDB_PROJECT="modded-nanogpt"
export WANDB_RUN_NAME="blackwell-4gpu-$(date -u +%Y%m%d-%H%M%S)"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$WANDB_RUN_NAME}"
export DATA_PATH="."

data_dir="${DATA_PATH%/}/data/fineweb10B"

has_data() {
    [[ -f "$data_dir/fineweb_val_000000.bin" ]] || return 1
    for i in {1..9}; do
        printf -v shard "%06d" "$i"
        [[ -f "$data_dir/fineweb_train_${shard}.bin" ]] || return 1
    done
}

uv sync
if has_data; then
    echo "Found FineWeb10B validation shard and first 9 training shards."
    echo "Skipping download from $data_dir."
else
    uv run python data/cached_fineweb10B.py 9
fi
uv run torchrun --standalone --nproc_per_node=4 train_gpt.py
