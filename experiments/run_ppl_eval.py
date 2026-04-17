"""Evaluate perplexity of a quantized/fine-tuned model.

Usage:
    python experiments/run_ppl_eval.py --checkpoint results/checkpoints/cloud_hqcs_llama2 \
        --datasets wikitext2 c4
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from omegaconf import OmegaConf

from core.model_zoo.loader import load_model
from hqmft_data.evaluation import get_ppl_eval_loader
from utils.checkpoint import load_checkpoint
from utils.metrics import compute_perplexity
from utils.seed import set_seed
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="PPL Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--datasets", nargs="+", default=["wikitext2"])
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--cache_dir", type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    logger = setup_logger("ppl_eval")

    # Load config from checkpoint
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

    # Load model
    logger.info(f"Loading model: {model_name}")
    model, tokenizer = load_model(model_name, dtype=torch.float16, device_map="auto")
    device = next(model.parameters()).device

    # Load checkpoint weights
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    model, indicator, bit_allocation = load_checkpoint(args.checkpoint, model, device)

    # Evaluate PPL
    results = {}
    for dataset_name in args.datasets:
        logger.info(f"Evaluating PPL on {dataset_name}...")
        eval_loader = get_ppl_eval_loader(
            name=dataset_name,
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            cache_dir=args.cache_dir,
        )
        ppl = compute_perplexity(model, eval_loader, device, max_seq_len=args.seq_len)
        results[dataset_name] = ppl
        logger.info(f"  {dataset_name} PPL: {ppl:.2f}")

    logger.info(f"\nResults: {results}")


if __name__ == "__main__":
    main()
