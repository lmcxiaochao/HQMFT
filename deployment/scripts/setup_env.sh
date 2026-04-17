#!/bin/bash
# HQMFT Environment Setup Script
set -e

echo "=== HQMFT Environment Setup ==="

# Create conda environment
conda create -n hqmft python=3.10 -y
conda activate hqmft

# Install PyTorch with CUDA 12.4
pip install torch>=2.1.0 --index-url https://download.pytorch.org/whl/cu124

# Install HQMFT dependencies
pip install -r requirements.txt

# Install HQMFT package
pip install -e .

# Create data and results directories
mkdir -p data cache results/checkpoints results/logs results/metrics results/figures

echo "=== Setup Complete ==="
echo "Activate environment: conda activate hqmft"
echo "Download datasets:    python -m hqmft_data.download --dataset all --output_dir ./data"
