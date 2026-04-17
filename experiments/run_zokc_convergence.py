"""ZO-KC vs standard ZO convergence speed comparison.

Reproduces Fig. 12 from the paper: compares convergence curves of
ZO-KC (only fine-tuning key channels) vs standard ZO (full model).

Usage:
    python experiments/run_zokc_convergence.py \
        --config configs/experiments/vehicle_zokc_rte.yaml \
        --tasks rte boolq \
        --max_steps 20000
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from omegaconf import OmegaConf

from core.model_zoo.loader import load_model
from core.vehicle.mezo_engine import MeZOEngine
from core.vehicle.zo_kc import ZOKCFinetuner
from hqmft_data.superglue import get_superglue_loader, get_task_eval_fn
from utils.checkpoint import load_checkpoint
from utils.seed import set_seed
from utils.logger import setup_logger
from utils.timer import Timer


def _build_full_indicator(model):
    """Build an all-True indicator (mark every channel as 'key')."""
    indicator = {}
    for name, param in model.named_parameters():
        if not name.endswith(".weight"):
            continue
        base = name.replace(".weight", "")
        if param.dim() == 2:
            indicator[base] = torch.ones(param.size(0), dtype=torch.bool,
                                         device=param.device)
    return indicator


def run_single_convergence(
    model, indicator, tokenizer, task, cfg, logger, label, device
):
    """Run fine-tuning and record per-step loss & eval accuracy."""
    ft_cfg = cfg.get("fine_tuning", {})
    lr = ft_cfg.get("learning_rate", 1e-6)
    epsilon = ft_cfg.get("epsilon", 1e-3)
    eval_every = ft_cfg.get("eval_every", 100)
    max_steps = ft_cfg.get("max_steps") or 20000
    batch_size = ft_cfg.get("batch_size", 8)

    train_loader = get_superglue_loader(
        task=task, tokenizer=tokenizer, split="train",
        batch_size=batch_size, cache_dir=cfg.get("model", {}).get("cache_dir"),
    )
    eval_fn = get_task_eval_fn(
        task=task, tokenizer=tokenizer,
        cache_dir=cfg.get("model", {}).get("cache_dir"), device=str(device),
    )

    engine = MeZOEngine(model=model, indicator=indicator, epsilon=epsilon)

    for p in model.parameters():
        p.requires_grad_(False)

    history = {"step": [], "loss": [], "eval_acc": []}
    global_step = 0

    logger.info(f"--- [{label}] task={task}, max_steps={max_steps} ---")

    while global_step < max_steps:
        for batch in train_loader:
            batch_d = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                       for k, v in batch.items()}
            model_input = {}
            if "input_ids" in batch_d:
                model_input["input_ids"] = batch_d["input_ids"]
            if "attention_mask" in batch_d:
                model_input["attention_mask"] = batch_d["attention_mask"]
            if "labels" in batch_d:
                model_input["labels"] = batch_d["labels"]
            elif "input_ids" in batch_d:
                model_input["labels"] = batch_d["input_ids"]

            loss = engine.zo_step(model_input, lr)
            global_step += 1

            history["step"].append(global_step)
            history["loss"].append(loss)

            if global_step % eval_every == 0:
                acc = eval_fn(model)
                history["eval_acc"].append({"step": global_step, "acc": acc})
                logger.info(f"  [{label}] step={global_step}, loss={loss:.4f}, "
                            f"acc={acc:.4f}")

            if global_step >= max_steps:
                break

    final_acc = eval_fn(model)
    history["eval_acc"].append({"step": global_step, "acc": final_acc})
    logger.info(f"  [{label}] final_acc={final_acc:.4f}")
    return history


def main():
    parser = argparse.ArgumentParser(
        description="ZO-KC vs ZO Convergence Comparison (Fig. 12)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--tasks", nargs="+", default=["rte", "boolq"])
    parser.add_argument("--max_steps", type=int, default=20000)
    parser.add_argument("--output_dir", type=str, default="./results/metrics")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    cfg_dict.setdefault("fine_tuning", {})["max_steps"] = args.max_steps

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("zokc_convergence", log_dir=cfg.logging.log_dir)

    # Load model + HQCS checkpoint
    model_name = cfg.model.name
    logger.info(f"Loading model: {model_name}")
    model, tokenizer = load_model(model_name, dtype=torch.float16,
                                  device_map="auto",
                                  cache_dir=cfg.model.get("cache_dir"))
    device = next(model.parameters()).device

    checkpoint_dir = cfg.get("checkpoint", {}).get("load_dir")
    if checkpoint_dir:
        logger.info(f"Loading HQCS checkpoint from: {checkpoint_dir}")
        model, indicator_kc, bit_alloc = load_checkpoint(
            checkpoint_dir, model, device)
        indicator_kc = {k: v.to(device) for k, v in indicator_kc.items()}
    else:
        logger.warning("No checkpoint specified; using random indicator "
                       "with top-5% channels.")
        indicator_kc = {}
        for name, param in model.named_parameters():
            if name.endswith(".weight") and param.dim() == 2:
                base = name.replace(".weight", "")
                n_ch = param.size(0)
                k = max(1, int(n_ch * 0.05))
                mask = torch.zeros(n_ch, dtype=torch.bool, device=device)
                mask[:k] = True
                indicator_kc[base] = mask

    indicator_full = _build_full_indicator(model)

    all_results = {}
    for task in args.tasks:
        logger.info(f"\n{'='*60}\nTask: {task}\n{'='*60}")

        # --- ZO-KC (key channels only) ---
        set_seed(42)
        # Re-load weights to start fresh
        if checkpoint_dir:
            model, _, _ = load_checkpoint(checkpoint_dir, model, device)
        hist_kc = run_single_convergence(
            model, indicator_kc, tokenizer, task, cfg_dict,
            logger, "ZO-KC", device)

        # --- Standard ZO (all channels) ---
        set_seed(42)
        if checkpoint_dir:
            model, _, _ = load_checkpoint(checkpoint_dir, model, device)
        hist_zo = run_single_convergence(
            model, indicator_full, tokenizer, task, cfg_dict,
            logger, "ZO-Full", device)

        all_results[task] = {"zo_kc": hist_kc, "zo_full": hist_zo}

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "zokc_convergence.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    logger.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
