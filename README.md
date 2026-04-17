# Hardware-Aware Mixed-Precision Quantization and Memory-Efficient Zeroth-Order Fine-Tuning for In-vehicle Deployment of LLM (HQMFT)

> An integrated framework combining vehicle hardware-aware mixed-precision model quantization with memory-efficient LLM fine-tuning, aiming to jointly reduce resource consumption and quantization error for in-vehicle LLM deployment.

---

## Overview

**HQMFT** implements a two-stage deployment pipeline:

- **Cloud-side HQCS**: Hardware-aware mixed-precision Quantization based on Channel Sensitivity
  - Channel sensitivity evaluation via Taylor expansion + Fisher matrix approximation
  - Key channel identification (top-k sensitive channels kept in FP16)
  - Greedy bit-width allocation under vehicle memory and latency constraints
  - GPTQ-based per-channel mixed-precision quantization

- **Vehicle-side ZO-KC**: Zeroth-Order Fine-Tuning with Key Channels
  - MeZO memory-efficient zeroth-order optimization (no backpropagation)
  - Only fine-tunes key channels identified by HQCS
  - Fine-tuning memory = inference memory
  - Achieves 1.75x convergence speedup and 30% memory reduction

Key features:
- HQCS generates indicator function **I** as input to ZO-KC
- Supports LLaMA-2-7B, LLaMA-3-8B, OPT-6.7B
- Hardware profiles for A100, RTX 4090, RTX 4060, Jetson Orin NX
- YAML-based experiment configuration
- Reproducible experiment and visualization scripts

---

## Project Structure

```
HQMFT/
├── core/
│   ├── cloud/                   # HQCS quantization (Algorithm 1)
│   │   ├── hqcs.py              # HQCSQuantizer: main orchestrator
│   │   └── sensitivity.py       # Channel sensitivity evaluation (Eq. 5)
│   ├── vehicle/                 # ZO-KC fine-tuning (Algorithm 2)
│   │   ├── zo_kc.py             # ZOKCFinetuner: fine-tuning loop
│   │   └── mezo_engine.py       # MeZO seed-based perturbation engine
│   ├── quantization/            # Quantization methods
│   │   ├── gptq_backend.py      # AutoGPTQ wrapper + GPTQ implementation
│   │   ├── mixed_precision.py   # Per-channel mixed-precision quantization
│   │   └── bit_allocation.py    # Greedy bit-width optimizer
│   ├── hardware/                # Hardware constraint modeling
│   │   ├── profiles.py          # Hardware spec registry
│   │   ├── constraints.py       # Memory/latency formulas (Eq. 13-21)
│   │   └── monitor.py           # Runtime GPU monitoring
│   ├── pipeline/                # End-to-end orchestration
│   │   ├── cloud_pipeline.py    # Full cloud HQCS workflow
│   │   ├── vehicle_pipeline.py  # Full vehicle ZO-KC workflow
│   │   └── end_to_end.py        # Combined pipeline
│   └── model_zoo/               # LLM wrappers
│       ├── loader.py            # HuggingFace model loading
│       ├── llama_wrapper.py     # LLaMA layer/channel accessors
│       └── opt_wrapper.py       # OPT layer/channel accessors
├── hqmft_data/                  # Dataset loaders (named to avoid HuggingFace 'datasets' conflict)
│   ├── download.py              # Dataset download CLI
│   ├── calibration.py           # WikiText-2/C4 calibration data
│   ├── evaluation.py            # PPL evaluation data
│   ├── zeroshot.py              # ARC/BoolQ zero-shot eval
│   └── superglue.py             # RTE/BoolQ/WiC/COPA/CB/WSC
├── utils/                       # Utilities
├── configs/                     # YAML experiment configs
│   ├── default.yaml             # Base defaults
│   └── experiments/
│       ├── cloud_hqcs_llama2.yaml
│       ├── cloud_hqcs_llama3.yaml
│       ├── cloud_hqcs_opt.yaml
│       ├── vehicle_zokc_rte.yaml
│       ├── vehicle_zokc_boolq.yaml
│       ├── vehicle_zokc_wic.yaml
│       ├── vehicle_zokc_copa.yaml
│       ├── e2e_llama2_rtx4090.yaml
│       ├── e2e_llama2_rtx4060.yaml
│       └── e2e_llama2_jetson.yaml
├── experiments/                 # Runnable experiment scripts
│   ├── run_cloud_hqcs.py        # Cloud HQCS quantization
│   ├── run_vehicle_zokc.py      # Vehicle ZO-KC fine-tuning
│   ├── run_e2e.py               # End-to-end pipeline
│   ├── run_ppl_eval.py          # PPL evaluation (Table V / Fig. 9)
│   ├── run_zeroshot_eval.py     # Zero-shot evaluation (Fig. 10)
│   ├── run_tps_benchmark.py     # TPS benchmark (Fig. 11)
│   ├── run_zokc_convergence.py  # ZO-KC vs ZO convergence (Fig. 12)
│   ├── run_zokc_multitask.py    # Multi-task SuperGLUE eval (Table VI)
│   ├── run_memory_profile.py    # Memory profiling (Table VII)
│   ├── run_scalability.py       # Cross-model/hardware scalability
│   └── run_ablation.py          # Ablation studies (Table IX / X)
├── deployment/                  # Docker and shell scripts
├── results/                     # Output directory
│   └── figs/                    # Paper figures (PDF)
├── run.py                       # Main entry point
├── setup.py
└── requirements.txt
```

---

## Environment Setup

### 1. Create Conda Environment

```bash
conda create -n hqmft python=3.10 -y
conda activate hqmft
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 3. Download Datasets

```bash
# Download all datasets
python -m hqmft_data.download --dataset all --output_dir ./data

# Or download individually
python -m hqmft_data.download --dataset wikitext2 --output_dir ./data
python -m hqmft_data.download --dataset c4 --output_dir ./data
python -m hqmft_data.download --dataset superglue --tasks rte boolq wic copa --output_dir ./data
python -m hqmft_data.download --dataset arc --output_dir ./data
```

---

## Usage

### 1. Cloud-side HQCS Quantization

```bash
python run.py --mode cloud --config configs/experiments/cloud_hqcs_llama2.yaml
```

### 2. Vehicle-side ZO-KC Fine-tuning

```bash
python run.py --mode vehicle --config configs/experiments/vehicle_zokc_rte.yaml
```

### 3. End-to-End Pipeline

```bash
python run.py --mode e2e --config configs/experiments/e2e_llama2_rtx4090.yaml
```

### 4. PPL and Zero-shot Evaluation

```bash
# PPL evaluation (Table V / Fig. 9)
python experiments/run_ppl_eval.py --checkpoint results/checkpoints/cloud_hqcs_llama2 \
    --datasets wikitext2 c4

# Zero-shot evaluation (Fig. 10)
python experiments/run_zeroshot_eval.py --checkpoint results/checkpoints/cloud_hqcs_llama2 \
    --tasks arc_easy arc_challenge boolq

# TPS benchmark (Fig. 11)
python experiments/run_tps_benchmark.py --model_name meta-llama/Llama-2-7b-hf \
    --checkpoint results/checkpoints/cloud_hqcs_llama2
```

### 5. ZO-KC Convergence Analysis (Fig. 12)

Compares convergence speed of ZO-KC (key-channel only) vs standard ZO (full model):

```bash
python experiments/run_zokc_convergence.py \
    --config configs/experiments/vehicle_zokc_rte.yaml \
    --tasks rte boolq
```

Output: `results/zokc_convergence.csv` -- per-step loss and periodic eval accuracy for both methods.

### 6. Multi-task SuperGLUE Evaluation (Table VI)

Evaluates ZO-KC fine-tuning across multiple SuperGLUE tasks:

```bash
python experiments/run_zokc_multitask.py \
    --config configs/experiments/vehicle_zokc_rte.yaml \
    --tasks rte boolq wic copa
```

Output: `results/zokc_multitask_accuracy.csv` -- per-model per-task accuracy matrix.

### 7. Memory Profiling (Table VII)

Compares GPU memory usage across methods (quantized inference, QLoRA, ZO-full, ZO-KC):

```bash
python experiments/run_memory_profile.py \
    --config configs/experiments/vehicle_zokc_rte.yaml \
    --methods quantized zo zo_kc qlora
```

Output: `results/memory_profile.csv` -- peak memory (GB) for each method.

### 8. Scalability Analysis

Cross-model and cross-hardware scalability experiments:

```bash
# Full scalability suite
python experiments/run_scalability.py \
    --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --analysis all

# Individual analyses
python experiments/run_scalability.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --analysis cross_model
python experiments/run_scalability.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --analysis cross_hardware
python experiments/run_scalability.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --analysis bit_sweep
python experiments/run_scalability.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --analysis ratio_sweep
```

Output:
- `results/scalability_cross_model.csv` -- PPL/accuracy per model
- `results/scalability_cross_hardware.csv` -- feasibility/latency/memory per hardware target
- `results/scalability_bit_sweep.csv` -- PPL vs average bit-width
- `results/scalability_ratio_sweep.csv` -- PPL vs key-channel ratio

### 9. Ablation Studies (Table IX / X)

```bash
# Module ablation (Table IX)
python experiments/run_ablation.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --ablation module

# Fine-tuning ablation (Table X)
python experiments/run_ablation.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --ablation finetune
```

### 10. Config Overrides

```bash
# Change model
python run.py --mode cloud --config configs/experiments/cloud_hqcs_llama2.yaml \
    --override model.name=facebook/opt-6.7b

# Change key channel ratio
python run.py --mode e2e --config configs/experiments/e2e_llama2_rtx4090.yaml \
    --override quantization.key_channel_ratio=0.10

# Change target hardware
python run.py --mode cloud --config configs/experiments/cloud_hqcs_llama2.yaml \
    --override hardware.vehicle_gpu=rtx4060
```

---

## Experiment Output

All experiment scripts produce CSV files in the `results/` directory. Example output formats:

| File | Content | Source |
|------|---------|--------|
| `results/ppl_comparison.csv` | PPL across models/methods/datasets | `run_ppl_eval.py` |
| `results/zeroshot_accuracy.csv` | Zero-shot accuracy on ARC/BoolQ | `run_zeroshot_eval.py` |
| `results/zokc_convergence.csv` | Per-step loss & eval accuracy (ZO-KC vs ZO) | `run_zokc_convergence.py` |
| `results/zokc_multitask_accuracy.csv` | Multi-task accuracy matrix | `run_zokc_multitask.py` |
| `results/memory_profile.csv` | Peak GPU memory per method | `run_memory_profile.py` |
| `results/scalability_cross_model.csv` | Cross-model PPL/accuracy | `run_scalability.py` |
| `results/scalability_cross_hardware.csv` | Cross-hardware feasibility matrix | `run_scalability.py` |
| `results/tps_benchmark.csv` | Tokens-per-second throughput | `run_tps_benchmark.py` |

---

## Docker Deployment

```bash
cd deployment/docker
docker-compose up -d
```

---

## Hardware Configurations (Table II)

| Role | CPU | GPU | Memory | CUDA Cores |
|------|-----|-----|--------|------------|
| Cloud | Intel Xeon Gold 6248R | A100 | 40 GB HBM2 | 6912 |
| Vehicle | Arm Cortex-A78AE | Jetson Orin NX | 8 GB LPDDR5 | 1024 |
| Vehicle | Intel Core i9-14900HX | RTX 4060 | 8 GB GDDR6 | 3072 |
| Vehicle | Intel Xeon Gold 6430 | RTX 4090 | 24 GB GDDR6X | 16384 |

---

## Supported Models (Table III)

| Model | Dimension | Heads | Layers | Model Size |
|-------|-----------|-------|--------|------------|
| LLaMA2-7B | 4096 | 32 | 32 | 13.5 GB |
| LLaMA3-8B | 4096 | 32 | 32 | 16.1 GB |
| OPT-6.7B | 4096 | 32 | 32 | 13.4 GB |

---

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{li2025hqmft,
  title={Hardware-Aware Mixed-Precision Quantization and Memory-Efficient Zeroth-Order Fine-Tuning for In-vehicle Deployment of LLM},
  author={Li, Chunlin and Lei, Mengchao and Zhang, Yong and Wan, Shaohua},
  year={2025}
}
```

---

## License

This project is released under the MIT License.
