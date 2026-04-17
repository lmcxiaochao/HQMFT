"""Scalability experiments: cross-model and cross-hardware analysis.

Evaluates HQMFT performance across:
1. Multiple models (LLaMA2-7B, LLaMA3-8B, OPT-6.7B)
2. Multiple hardware targets (RTX 4090, RTX 4060, Jetson Orin NX)
3. Different quantization bit-widths (2, 3, 4, 6, 8)
4. Different key channel ratios (1%, 3%, 5%, 10%, 15%)

Usage:
    python experiments/run_scalability.py \
        --config configs/experiments/e2e_llama2_rtx4090.yaml \
        --analysis cross_model cross_hardware bit_width key_ratio

    python experiments/run_scalability.py \
        --config configs/experiments/e2e_llama2_rtx4090.yaml \
        --analysis all
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from omegaconf import OmegaConf

from core.hardware.profiles import HARDWARE_PROFILES, get_profile
from core.hardware.constraints import (
    compute_total_memory,
    compute_total_flops,
    compute_inference_latency,
    check_feasibility,
)
from core.model_zoo.loader import load_model
from core.pipeline.cloud_pipeline import CloudPipeline
from core.pipeline.vehicle_pipeline import VehiclePipeline
from utils.seed import set_seed
from utils.logger import setup_logger


# ---------------------------------------------------------------
# Model registry for scalability analysis
# ---------------------------------------------------------------
MODEL_SPECS = {
    "meta-llama/Llama-2-7b-hf": {
        "short_name": "LLaMA2-7B",
        "num_layers": 32, "hidden_size": 4096,
        "intermediate_size": 11008, "num_heads": 32,
        "vocab_size": 32000,
    },
    "meta-llama/Meta-Llama-3-8B": {
        "short_name": "LLaMA3-8B",
        "num_layers": 32, "hidden_size": 4096,
        "intermediate_size": 14336, "num_heads": 32,
        "vocab_size": 128256,
    },
    "facebook/opt-6.7b": {
        "short_name": "OPT-6.7B",
        "num_layers": 32, "hidden_size": 4096,
        "intermediate_size": 16384, "num_heads": 32,
        "vocab_size": 50272,
    },
}

VEHICLE_GPUS = ["rtx4090", "rtx4060", "jetson_orin"]


def run_cross_model(cfg, logger, output_dir):
    """Analyze HQMFT across different models on a fixed hardware target."""
    logger.info("\n" + "=" * 60)
    logger.info("Scalability Analysis: Cross-Model")
    logger.info("=" * 60)

    vehicle_gpu = cfg.hardware.get("vehicle_gpu", "rtx4090")
    hw = get_profile(vehicle_gpu)
    default_bits = cfg.quantization.get("default_bits", 4)
    key_ratio = cfg.quantization.get("key_channel_ratio", 0.05)

    results = {}
    for model_id, spec in MODEL_SPECS.items():
        logger.info(f"\n--- {spec['short_name']} ---")

        # Compute theoretical memory and latency
        avg_bits = default_bits + key_ratio * (16 - default_bits)
        mem = compute_total_memory(
            spec["num_layers"], spec["hidden_size"], avg_bits)
        flops = compute_total_flops(
            spec["num_layers"], spec["hidden_size"], spec["vocab_size"])
        latency = compute_inference_latency(flops, hw)

        feasible, mem_total, lat_total = check_feasibility(
            num_layers=spec["num_layers"],
            hidden_size=spec["hidden_size"],
            vocab_size=spec["vocab_size"],
            avg_bits=avg_bits,
            hw_profile=hw,
            max_memory_gb=hw.memory_gb * 0.85,
            max_latency_ms=cfg.hardware.get("max_latency_ms", 200),
        )

        entry = {
            "model": spec["short_name"],
            "avg_bits": round(avg_bits, 2),
            "memory_gb": round(mem_total, 2),
            "latency_ms": round(lat_total, 1),
            "feasible": feasible,
            "hardware": vehicle_gpu,
        }
        results[model_id] = entry
        logger.info(f"  avg_bits={avg_bits:.2f}, mem={mem_total:.2f}GB, "
                     f"lat={lat_total:.1f}ms, feasible={feasible}")

    out_path = os.path.join(output_dir, "scalability_cross_model.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved: {out_path}")
    return results


def run_cross_hardware(cfg, logger, output_dir):
    """Analyze HQMFT on different hardware targets for a fixed model."""
    logger.info("\n" + "=" * 60)
    logger.info("Scalability Analysis: Cross-Hardware")
    logger.info("=" * 60)

    model_name = cfg.model.name
    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        logger.warning(f"Unknown model {model_name}; using default spec")
        spec = {"short_name": model_name, "num_layers": 32,
                "hidden_size": 4096, "vocab_size": 32000}

    default_bits = cfg.quantization.get("default_bits", 4)
    key_ratio = cfg.quantization.get("key_channel_ratio", 0.05)
    avg_bits = default_bits + key_ratio * (16 - default_bits)

    results = {}
    for gpu_key in VEHICLE_GPUS:
        hw = get_profile(gpu_key)
        logger.info(f"\n--- {hw.name} ({hw.memory_gb}GB) ---")

        feasible, mem_total, lat_total = check_feasibility(
            num_layers=spec["num_layers"],
            hidden_size=spec["hidden_size"],
            vocab_size=spec.get("vocab_size", 32000),
            avg_bits=avg_bits,
            hw_profile=hw,
            max_memory_gb=hw.memory_gb * 0.85,
            max_latency_ms=200,
        )

        entry = {
            "hardware": hw.name,
            "memory_gb": hw.memory_gb,
            "model_memory_gb": round(mem_total, 2),
            "latency_ms": round(lat_total, 1),
            "feasible": feasible,
            "tflops": hw.flops_tflops,
        }
        results[gpu_key] = entry
        logger.info(f"  model_mem={mem_total:.2f}GB/{hw.memory_gb}GB, "
                     f"lat={lat_total:.1f}ms, feasible={feasible}")

    out_path = os.path.join(output_dir, "scalability_cross_hardware.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved: {out_path}")
    return results


def run_bit_width_sweep(cfg, logger, output_dir):
    """Analyze effect of default bit-width on memory and feasibility."""
    logger.info("\n" + "=" * 60)
    logger.info("Scalability Analysis: Bit-Width Sweep")
    logger.info("=" * 60)

    model_name = cfg.model.name
    spec = MODEL_SPECS.get(model_name, {
        "num_layers": 32, "hidden_size": 4096, "vocab_size": 32000})

    vehicle_gpu = cfg.hardware.get("vehicle_gpu", "rtx4090")
    hw = get_profile(vehicle_gpu)
    key_ratio = cfg.quantization.get("key_channel_ratio", 0.05)

    bit_widths = [2, 3, 4, 6, 8, 16]
    results = {}
    for bits in bit_widths:
        avg_bits = bits + key_ratio * (16 - bits) if bits < 16 else 16
        feasible, mem_total, lat_total = check_feasibility(
            num_layers=spec["num_layers"],
            hidden_size=spec["hidden_size"],
            vocab_size=spec.get("vocab_size", 32000),
            avg_bits=avg_bits,
            hw_profile=hw,
            max_memory_gb=hw.memory_gb * 0.85,
            max_latency_ms=cfg.hardware.get("max_latency_ms", 200),
        )

        entry = {
            "default_bits": bits,
            "avg_bits": round(avg_bits, 2),
            "memory_gb": round(mem_total, 2),
            "latency_ms": round(lat_total, 1),
            "feasible": feasible,
        }
        results[str(bits)] = entry
        logger.info(f"  {bits}-bit: avg={avg_bits:.2f}, mem={mem_total:.2f}GB, "
                     f"lat={lat_total:.1f}ms, feasible={feasible}")

    out_path = os.path.join(output_dir, "scalability_bit_width.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved: {out_path}")
    return results


def run_key_ratio_sweep(cfg, logger, output_dir):
    """Analyze effect of key channel ratio on memory and model quality."""
    logger.info("\n" + "=" * 60)
    logger.info("Scalability Analysis: Key Channel Ratio Sweep")
    logger.info("=" * 60)

    model_name = cfg.model.name
    spec = MODEL_SPECS.get(model_name, {
        "num_layers": 32, "hidden_size": 4096, "vocab_size": 32000})

    vehicle_gpu = cfg.hardware.get("vehicle_gpu", "rtx4090")
    hw = get_profile(vehicle_gpu)
    default_bits = cfg.quantization.get("default_bits", 4)

    ratios = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20]
    results = {}
    for ratio in ratios:
        avg_bits = default_bits + ratio * (16 - default_bits)
        feasible, mem_total, lat_total = check_feasibility(
            num_layers=spec["num_layers"],
            hidden_size=spec["hidden_size"],
            vocab_size=spec.get("vocab_size", 32000),
            avg_bits=avg_bits,
            hw_profile=hw,
            max_memory_gb=hw.memory_gb * 0.85,
            max_latency_ms=cfg.hardware.get("max_latency_ms", 200),
        )

        # Estimate trainable parameters
        total_channels = spec["num_layers"] * 7 * spec["hidden_size"]
        key_channels = int(total_channels * ratio)

        entry = {
            "key_channel_ratio": ratio,
            "avg_bits": round(avg_bits, 2),
            "memory_gb": round(mem_total, 2),
            "latency_ms": round(lat_total, 1),
            "feasible": feasible,
            "key_channels": key_channels,
            "total_channels": total_channels,
        }
        results[f"{ratio:.2f}"] = entry
        logger.info(f"  ratio={ratio:.2f}: avg_bits={avg_bits:.2f}, "
                     f"mem={mem_total:.2f}GB, key_ch={key_channels:,}, "
                     f"feasible={feasible}")

    out_path = os.path.join(output_dir, "scalability_key_ratio.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved: {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="HQMFT Scalability Experiments")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--analysis", nargs="+",
        default=["all"],
        choices=["cross_model", "cross_hardware", "bit_width",
                 "key_ratio", "all"],
        help="Which scalability analyses to run",
    )
    parser.add_argument("--output_dir", type=str, default="./results/metrics")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("scalability", log_dir=cfg.logging.log_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    analyses = args.analysis
    if "all" in analyses:
        analyses = ["cross_model", "cross_hardware", "bit_width", "key_ratio"]

    all_results = {}

    if "cross_model" in analyses:
        all_results["cross_model"] = run_cross_model(
            cfg, logger, args.output_dir)

    if "cross_hardware" in analyses:
        all_results["cross_hardware"] = run_cross_hardware(
            cfg, logger, args.output_dir)

    if "bit_width" in analyses:
        all_results["bit_width"] = run_bit_width_sweep(
            cfg, logger, args.output_dir)

    if "key_ratio" in analyses:
        all_results["key_ratio"] = run_key_ratio_sweep(
            cfg, logger, args.output_dir)

    # Save combined results
    combined_path = os.path.join(args.output_dir, "scalability_all.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    logger.info(f"\nAll results saved to {combined_path}")


if __name__ == "__main__":
    main()
