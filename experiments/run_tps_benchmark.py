"""TPS (Tokens Per Second) benchmark on heterogeneous hardware.

Measures inference speed of quantized models on different devices.
Corresponds to RQ1 evaluation (Fig. 11) in the paper.

Usage:
    python experiments/run_tps_benchmark.py --model_name meta-llama/Llama-2-7b-hf \
        --checkpoint results/checkpoints/cloud_hqcs_llama2
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from core.model_zoo.loader import load_model
from core.hardware.monitor import GPUMonitor
from utils.checkpoint import load_checkpoint
from utils.seed import set_seed
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="TPS Benchmark")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to quantized model checkpoint")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--n_runs", type=int, default=5)
    parser.add_argument("--output", type=str, default="results/metrics/tps_benchmark.json")
    args = parser.parse_args()

    set_seed(42)
    logger = setup_logger("tps_benchmark")

    results = {}

    # Test FP16 model
    logger.info(f"Loading FP16 model: {args.model_name}")
    try:
        model_fp16, tokenizer = load_model(
            args.model_name, dtype=torch.float16, device_map="auto"
        )
        device = next(model_fp16.parameters()).device
        monitor = GPUMonitor(device)

        logger.info("Measuring FP16 TPS...")
        fp16_tps = monitor.measure_tokens_per_second(
            model_fp16, tokenizer,
            max_new_tokens=args.max_new_tokens,
            n_runs=args.n_runs,
        )
        fp16_mem = monitor.get_peak_memory_gb()
        results["fp16"] = {"tps": fp16_tps, "peak_memory_gb": fp16_mem}
        logger.info(f"FP16: TPS={fp16_tps:.1f}, Peak Memory={fp16_mem:.2f}GB")

        del model_fp16
        torch.cuda.empty_cache()
    except RuntimeError as e:
        logger.warning(f"FP16 OOM: {e}")
        results["fp16"] = {"tps": 0, "peak_memory_gb": 0, "status": "OOM"}

    # Test quantized model
    if args.checkpoint:
        logger.info(f"Loading quantized model from: {args.checkpoint}")
        model_q, tokenizer = load_model(
            args.model_name, dtype=torch.float16, device_map="auto"
        )
        device = next(model_q.parameters()).device
        model_q, indicator, bit_allocation = load_checkpoint(
            args.checkpoint, model_q, device
        )
        monitor = GPUMonitor(device)

        logger.info("Measuring quantized model TPS...")
        q_tps = monitor.measure_tokens_per_second(
            model_q, tokenizer,
            max_new_tokens=args.max_new_tokens,
            n_runs=args.n_runs,
        )
        q_mem = monitor.get_peak_memory_gb()
        results["quantized"] = {"tps": q_tps, "peak_memory_gb": q_mem}
        logger.info(f"Quantized: TPS={q_tps:.1f}, Peak Memory={q_mem:.2f}GB")

        if results.get("fp16", {}).get("tps", 0) > 0:
            speedup = q_tps / results["fp16"]["tps"]
            logger.info(f"Speedup: {speedup:.2f}x")
            results["speedup"] = speedup

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
