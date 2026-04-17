#!/bin/bash
# Run ZO-KC fine-tuning on vehicle GPU (RTX 4090/4060/Jetson)
set -e

CONFIG=${1:-"configs/experiments/vehicle_zokc_rte.yaml"}

echo "=== HQMFT Vehicle: ZO-KC Fine-tuning ==="
echo "Config: $CONFIG"

python run.py --mode vehicle --config "$CONFIG"

echo "=== Vehicle fine-tuning complete ==="
echo "Fine-tuned model saved to results/checkpoints/"
