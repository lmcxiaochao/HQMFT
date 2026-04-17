"""Zero-shot evaluation on ARC and BoolQ.

Usage:
    python experiments/run_zeroshot_eval.py --checkpoint results/checkpoints/cloud_hqcs_llama2 \
        --tasks arc_easy arc_challenge boolq
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from core.model_zoo.loader import load_model
from hqmft_data.zeroshot import run_zeroshot_eval, run_simple_zeroshot
from utils.checkpoint import load_checkpoint
from utils.seed import set_seed
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Zero-shot Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument(
        "--tasks", nargs="+", default=["arc_easy", "arc_challenge", "boolq"]
    )
    parser.add_argument("--use_lm_eval", action="store_true", default=False)
    parser.add_argument("--cache_dir", type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    logger = setup_logger("zeroshot_eval")

    # Load model
    config_path = os.path.join(args.checkpoint, "config.json")
    if os.path.exists(config_path):
        import json
        with open(config_path) as f:
            saved_config = json.load(f)
        model_name = args.model_name or saved_config.get("model", {}).get("name")
    else:
        model_name = args.model_name

    if model_name is None:
        raise ValueError("Model name not found. Specify --model_name.")

    logger.info(f"Loading model: {model_name}")
    model, tokenizer = load_model(model_name, dtype=torch.float16, device_map="auto")
    device = next(model.parameters()).device

    # Load checkpoint
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    model, indicator, bit_allocation = load_checkpoint(args.checkpoint, model, device)

    # Run evaluation
    results = {}
    if args.use_lm_eval:
        logger.info("Using lm-eval harness for evaluation...")
        results = run_zeroshot_eval(
            model=model,
            tokenizer=tokenizer,
            tasks=args.tasks,
            device=str(device),
        )
    else:
        logger.info("Using simple evaluation...")
        for task in args.tasks:
            logger.info(f"Evaluating {task}...")
            acc = run_simple_zeroshot(
                model=model,
                tokenizer=tokenizer,
                dataset_name=task,
                cache_dir=args.cache_dir,
                device=str(device),
            )
            results[task] = acc
            logger.info(f"  {task}: {acc:.4f}")

    # Average accuracy
    if results:
        avg_acc = sum(results.values()) / len(results)
        results["average"] = avg_acc
        logger.info(f"\nAverage accuracy: {avg_acc:.4f}")

    logger.info(f"Results: {results}")


if __name__ == "__main__":
    main()
