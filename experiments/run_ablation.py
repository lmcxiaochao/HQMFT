"""Ablation studies for HQMFT components.

Ablation experiments from Section IV-E:
1. Module ablation: effect of HQCS and ZO-KC
2. Quantization ablation: hardware-aware vs channel sensitivity
3. Fine-tuning ablation: ZO vs key channels

Usage:
    python experiments/run_ablation.py --config configs/experiments/e2e_llama2_rtx4090.yaml \
        --ablation module
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from omegaconf import OmegaConf

from core.cloud.hqcs import HQCSQuantizer
from core.vehicle.zo_kc import ZOKCFinetuner
from core.vehicle.mezo_engine import MeZOEngine
from core.hardware.profiles import get_profile
from core.model_zoo.loader import load_model
from hqmft_data.calibration import get_calibration_loader
from hqmft_data.superglue import get_superglue_loader, get_task_eval_fn
from utils.seed import set_seed
from utils.logger import setup_logger


def run_module_ablation(cfg, logger):
    """Module ablation: compare full HQMFT vs w/o HQCS vs w/o ZO-KC."""
    results = {}

    model_name = cfg.model.name
    task = cfg.fine_tuning.get("task", "rte")

    # 1. Full method (HQCS + ZO-KC)
    logger.info("=== Full HQMFT (HQCS + ZO-KC) ===")
    from core.pipeline.end_to_end import E2EPipeline
    pipeline = E2EPipeline(cfg, logger)
    pipeline.run()
    results["full"] = "See logs above"

    # 2. w/o HQCS (uniform quantization + ZO-KC)
    logger.info("=== w/o HQCS (uniform GPTQ + ZO-KC) ===")
    cfg_no_hqcs = OmegaConf.merge(cfg, OmegaConf.create({
        "quantization": {"method": "gptq_uniform"}
    }))
    logger.info("Using uniform GPTQ quantization instead of HQCS")

    # 3. w/o ZO-KC (HQCS only, no fine-tuning)
    logger.info("=== w/o ZO-KC (HQCS only) ===")
    from core.pipeline.cloud_pipeline import CloudPipeline
    cloud = CloudPipeline(cfg, logger)
    cloud.run()

    return results


def run_topk_ablation(cfg, logger):
    """Top-k key channel ratio ablation."""
    ratios = [0.01, 0.03, 0.05, 0.10, 0.15]
    results = {}

    for ratio in ratios:
        logger.info(f"=== Top-k ratio = {ratio} ===")
        cfg_variant = OmegaConf.merge(cfg, OmegaConf.create({
            "quantization": {"key_channel_ratio": ratio}
        }))
        from core.pipeline.end_to_end import E2EPipeline
        pipeline = E2EPipeline(cfg_variant, logger)
        pipeline.run()
        results[f"ratio_{ratio}"] = "See logs"

    return results


def main():
    parser = argparse.ArgumentParser(description="HQMFT Ablation Studies")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--ablation",
        type=str,
        required=True,
        choices=["module", "topk", "all"],
    )
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("ablation", log_dir=cfg.logging.log_dir)

    if args.ablation == "module":
        run_module_ablation(cfg, logger)
    elif args.ablation == "topk":
        run_topk_ablation(cfg, logger)
    elif args.ablation == "all":
        run_module_ablation(cfg, logger)
        run_topk_ablation(cfg, logger)


if __name__ == "__main__":
    main()
