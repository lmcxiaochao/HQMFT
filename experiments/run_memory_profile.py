"""Memory profiling for different fine-tuning methods.

Reproduces Table VII from the paper: compares GPU memory usage of
Quantized-only, QLoRA, ZO (all channels), and ZO-KC across devices.

Usage:
    python experiments/run_memory_profile.py \
        --config configs/experiments/vehicle_zokc_rte.yaml \
        --methods quantized qlora zo zo_kc \
        --profile_steps 50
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
from hqmft_data.superglue import get_superglue_loader
from utils.checkpoint import load_checkpoint
from utils.seed import set_seed
from utils.logger import setup_logger


def get_gpu_memory_mb():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def reset_memory_stats():
    """Reset GPU memory tracking."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def profile_quantized_inference(model, tokenizer, device, logger):
    """Profile memory for quantized model inference (no fine-tuning)."""
    logger.info("  Profiling: Quantized inference only")
    reset_memory_stats()

    prompt = "The quick brown fox jumps over the lazy dog."
    inputs = tokenizer(prompt, return_tensors="pt",
                       truncation=True, max_length=256).to(device)
    with torch.no_grad():
        _ = model(**inputs, labels=inputs["input_ids"])

    peak_mb = get_gpu_memory_mb()
    return peak_mb


def profile_qlora(model, tokenizer, train_loader, device, logger, steps=50):
    """Profile memory for QLoRA fine-tuning (LoRA + backpropagation)."""
    logger.info("  Profiling: QLoRA (LoRA + backprop)")
    reset_memory_stats()

    try:
        from peft import LoraConfig, get_peft_model, TaskType

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        peft_model = get_peft_model(model, lora_config)
        peft_model.train()
        optimizer = torch.optim.AdamW(peft_model.parameters(), lr=1e-4)

        step = 0
        for batch in train_loader:
            batch_d = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                       for k, v in batch.items()}
            outputs = peft_model(
                input_ids=batch_d["input_ids"],
                attention_mask=batch_d.get("attention_mask"),
                labels=batch_d.get("labels", batch_d["input_ids"]),
            )
            outputs.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step >= steps:
                break

        peak_mb = get_gpu_memory_mb()
        del peft_model, optimizer
        torch.cuda.empty_cache()
        return peak_mb

    except ImportError:
        logger.warning("  peft not installed; QLoRA profiling skipped")
        return None


def profile_zo_full(model, indicator_full, train_loader, device,
                    logger, epsilon=1e-3, lr=1e-6, steps=50):
    """Profile memory for standard ZO fine-tuning (all channels)."""
    logger.info("  Profiling: ZO (all channels)")
    reset_memory_stats()

    engine = MeZOEngine(model=model, indicator=indicator_full, epsilon=epsilon)
    for p in model.parameters():
        p.requires_grad_(False)

    step = 0
    for batch in train_loader:
        batch_d = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}
        model_input = {}
        if "input_ids" in batch_d:
            model_input["input_ids"] = batch_d["input_ids"]
        if "attention_mask" in batch_d:
            model_input["attention_mask"] = batch_d["attention_mask"]
        model_input["labels"] = batch_d.get("labels", batch_d["input_ids"])

        engine.zo_step(model_input, lr)
        step += 1
        if step >= steps:
            break

    peak_mb = get_gpu_memory_mb()
    return peak_mb


def profile_zo_kc(model, indicator_kc, train_loader, device,
                  logger, epsilon=1e-3, lr=1e-6, steps=50):
    """Profile memory for ZO-KC fine-tuning (key channels only)."""
    logger.info("  Profiling: ZO-KC (key channels only)")
    reset_memory_stats()

    engine = MeZOEngine(model=model, indicator=indicator_kc, epsilon=epsilon)
    for p in model.parameters():
        p.requires_grad_(False)

    step = 0
    for batch in train_loader:
        batch_d = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}
        model_input = {}
        if "input_ids" in batch_d:
            model_input["input_ids"] = batch_d["input_ids"]
        if "attention_mask" in batch_d:
            model_input["attention_mask"] = batch_d["attention_mask"]
        model_input["labels"] = batch_d.get("labels", batch_d["input_ids"])

        engine.zo_step(model_input, lr)
        step += 1
        if step >= steps:
            break

    peak_mb = get_gpu_memory_mb()
    return peak_mb


def main():
    parser = argparse.ArgumentParser(
        description="Memory Profiling: Quantized vs QLoRA vs ZO vs ZO-KC "
                    "(Table VII)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--methods", nargs="+",
                        default=["quantized", "qlora", "zo", "zo_kc"],
                        choices=["quantized", "qlora", "zo", "zo_kc"])
    parser.add_argument("--profile_steps", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="./results/metrics")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("memory_profile", log_dir=cfg.logging.log_dir)

    model_name = cfg.model.name
    logger.info(f"Model: {model_name}")
    logger.info(f"Methods: {args.methods}")

    results = {"model": model_name, "methods": {}}

    # Load base model
    model, tokenizer = load_model(
        model_name, dtype=torch.float16, device_map="auto",
        cache_dir=cfg.model.get("cache_dir"),
    )
    device = next(model.parameters()).device

    # Load checkpoint if available
    checkpoint_dir = cfg.get("checkpoint", {}).get("load_dir")
    indicator_kc = {}
    if checkpoint_dir:
        model, indicator_kc, _ = load_checkpoint(checkpoint_dir, model, device)
        indicator_kc = {k: v.to(device) for k, v in indicator_kc.items()}

    # Build full indicator (all channels = True)
    indicator_full = {}
    for name, param in model.named_parameters():
        if name.endswith(".weight") and param.dim() == 2:
            base = name.replace(".weight", "")
            indicator_full[base] = torch.ones(
                param.size(0), dtype=torch.bool, device=device)

    # Prepare data loader
    task = cfg.fine_tuning.get("task", "rte")
    train_loader = get_superglue_loader(
        task=task, tokenizer=tokenizer, split="train",
        batch_size=cfg.fine_tuning.get("batch_size", 8),
        cache_dir=cfg.model.get("cache_dir"),
    )

    # Profile each method
    if "quantized" in args.methods:
        mem = profile_quantized_inference(model, tokenizer, device, logger)
        results["methods"]["quantized"] = {"peak_memory_mb": mem,
                                           "peak_memory_gb": mem / 1024}
        logger.info(f"  Quantized inference: {mem / 1024:.2f} GB")

    if "qlora" in args.methods:
        # Need a fresh model copy for QLoRA (modifies architecture)
        model_qlora, _ = load_model(
            model_name, dtype=torch.float16, device_map="auto",
            cache_dir=cfg.model.get("cache_dir"),
        )
        if checkpoint_dir:
            model_qlora, _, _ = load_checkpoint(
                checkpoint_dir, model_qlora, device)
        mem = profile_qlora(model_qlora, tokenizer, train_loader,
                            device, logger, steps=args.profile_steps)
        if mem is not None:
            results["methods"]["qlora"] = {"peak_memory_mb": mem,
                                           "peak_memory_gb": mem / 1024}
            logger.info(f"  QLoRA: {mem / 1024:.2f} GB")
        else:
            results["methods"]["qlora"] = {"status": "skipped",
                                           "reason": "peft not installed"}
        del model_qlora
        torch.cuda.empty_cache()

    if "zo" in args.methods:
        mem = profile_zo_full(model, indicator_full, train_loader,
                              device, logger, steps=args.profile_steps)
        results["methods"]["zo"] = {"peak_memory_mb": mem,
                                    "peak_memory_gb": mem / 1024}
        logger.info(f"  ZO (full): {mem / 1024:.2f} GB")

    if "zo_kc" in args.methods:
        mem = profile_zo_kc(model, indicator_kc, train_loader,
                            device, logger, steps=args.profile_steps)
        results["methods"]["zo_kc"] = {"peak_memory_mb": mem,
                                       "peak_memory_gb": mem / 1024}
        logger.info(f"  ZO-KC: {mem / 1024:.2f} GB")

    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("Memory Profile Summary")
    logger.info(f"{'='*50}")
    for method, info in results["methods"].items():
        if "peak_memory_gb" in info:
            logger.info(f"  {method:>12s}: {info['peak_memory_gb']:.2f} GB")
        else:
            logger.info(f"  {method:>12s}: {info.get('status', 'N/A')}")

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "memory_profile.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    logger.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
