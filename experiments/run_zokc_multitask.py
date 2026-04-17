"""ZO-KC multi-task evaluation on SuperGLUE benchmarks.

Reproduces Table VI from the paper: fine-tuning accuracy across
RTE, BoolQ, WiC, COPA tasks for all three models.

Usage:
    python experiments/run_zokc_multitask.py \
        --config configs/experiments/vehicle_zokc_rte.yaml \
        --tasks rte boolq wic copa \
        --models meta-llama/Llama-2-7b-hf
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from omegaconf import OmegaConf

from core.model_zoo.loader import load_model
from core.vehicle.zo_kc import ZOKCFinetuner
from hqmft_data.superglue import get_superglue_loader, get_task_eval_fn
from utils.checkpoint import load_checkpoint
from utils.seed import set_seed
from utils.logger import setup_logger
from utils.timer import Timer


def run_single_task(model, indicator, tokenizer, task, cfg_dict, logger, device):
    """Fine-tune on a single task and return final accuracy."""
    ft_cfg = cfg_dict.get("fine_tuning", {})
    batch_size = ft_cfg.get("batch_size", 8)

    train_loader = get_superglue_loader(
        task=task, tokenizer=tokenizer, split="train",
        batch_size=batch_size,
        cache_dir=cfg_dict.get("model", {}).get("cache_dir"),
    )
    eval_fn = get_task_eval_fn(
        task=task, tokenizer=tokenizer,
        cache_dir=cfg_dict.get("model", {}).get("cache_dir"),
        device=str(device),
    )

    finetuner = ZOKCFinetuner(
        model=model, indicator=indicator,
        config=cfg_dict, logger=logger,
    )

    with Timer(f"ZO-KC on {task}") as t:
        history = finetuner.fine_tune(
            train_loader=train_loader, eval_fn=eval_fn,
        )
    logger.info(f"  [{task}] Fine-tuning completed in {t}")

    # Final evaluation
    final_acc = eval_fn(model)
    return final_acc, history


def main():
    parser = argparse.ArgumentParser(
        description="ZO-KC Multi-Task Evaluation (Table VI)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--tasks", nargs="+",
                        default=["rte", "boolq", "wic", "copa"],
                        help="SuperGLUE tasks to evaluate")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Override model names (default: use config)")
    parser.add_argument("--output_dir", type=str, default="./results/metrics")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("zokc_multitask", log_dir=cfg.logging.log_dir)

    model_names = args.models or [cfg.model.name]
    all_results = {}

    for model_name in model_names:
        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model_name}")
        logger.info(f"{'='*60}")

        model_results = {}

        for task in args.tasks:
            logger.info(f"\n--- Task: {task} ---")

            # Reload model fresh for each task
            set_seed(42)
            model, tokenizer = load_model(
                model_name, dtype=torch.float16, device_map="auto",
                cache_dir=cfg.model.get("cache_dir"),
            )
            device = next(model.parameters()).device

            # Load HQCS checkpoint
            checkpoint_dir = cfg.get("checkpoint", {}).get("load_dir")
            if checkpoint_dir:
                model, indicator, _ = load_checkpoint(
                    checkpoint_dir, model, device)
                indicator = {k: v.to(device) for k, v in indicator.items()}
            else:
                logger.warning(f"No checkpoint; skipping task {task}")
                continue

            # Override task in config
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)
            cfg_dict["fine_tuning"]["task"] = task

            acc, history = run_single_task(
                model, indicator, tokenizer, task,
                cfg_dict, logger, device,
            )
            model_results[task] = {
                "accuracy": acc,
                "num_train_steps": len(history.get("train_loss", [])),
                "final_loss": (history["train_loss"][-1]
                               if history.get("train_loss") else None),
            }
            logger.info(f"  [{task}] Final accuracy: {acc:.4f}")

            # Release GPU memory
            del model
            torch.cuda.empty_cache()

        all_results[model_name] = model_results

    # Print summary table
    logger.info(f"\n{'='*60}")
    logger.info("Summary: Multi-Task Accuracy")
    logger.info(f"{'='*60}")
    header = f"{'Model':<40}" + "".join(f"{t:>10}" for t in args.tasks)
    logger.info(header)
    logger.info("-" * len(header))
    for mn, mr in all_results.items():
        row = f"{mn:<40}"
        for t in args.tasks:
            a = mr.get(t, {}).get("accuracy", 0)
            row += f"{a*100:>9.1f}%"
        logger.info(row)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "zokc_multitask.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    logger.info(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
