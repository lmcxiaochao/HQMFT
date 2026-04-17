#!/bin/bash
# Run HQCS quantization on cloud GPU (A100)
set -e

CONFIG=${1:-"configs/experiments/cloud_hqcs_llama2.yaml"}

echo "=== HQMFT Cloud: HQCS Quantization ==="
echo "Config: $CONFIG"

python run.py --mode cloud --config "$CONFIG"

echo "=== Cloud quantization complete ==="
echo "Checkpoint saved to results/checkpoints/"
