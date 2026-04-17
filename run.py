"""
HQMFT - Main CLI Entry Point.

Usage:
    python run.py --mode cloud  --config configs/experiments/cloud_hqcs_llama2.yaml
    python run.py --mode vehicle --config configs/experiments/vehicle_zokc_rte.yaml
    python run.py --mode e2e    --config configs/experiments/e2e_llama2_rtx4090.yaml
"""

import argparse
import os
import sys

from omegaconf import OmegaConf

from utils.seed import set_seed
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="HQMFT Framework")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["cloud", "vehicle", "e2e"],
        help="Execution mode: cloud (HQCS), vehicle (ZO-KC), e2e (both)",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML config file",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config overrides in dot notation, e.g. model.name=facebook/opt-6.7b",
    )
    return parser.parse_args()


def load_config(config_path: str, overrides: list) -> OmegaConf:
    """Load YAML config with defaults and CLI overrides."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(base_dir, "configs", "default.yaml")

    # Load default config
    if os.path.exists(default_path):
        default_cfg = OmegaConf.load(default_path)
    else:
        default_cfg = OmegaConf.create({})

    # Load experiment config
    exp_cfg = OmegaConf.load(config_path)

    # Merge: experiment overrides default
    cfg = OmegaConf.merge(default_cfg, exp_cfg)

    # Apply CLI overrides
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)

    return cfg


def main():
    args = parse_args()
    cfg = load_config(args.config, args.override)

    # Set seed
    set_seed(cfg.get("seed", 42))

    # Setup logger
    log_dir = cfg.get("logging", {}).get("log_dir", "./results/logs")
    logger = setup_logger("hqmft", log_dir=log_dir)
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    if args.mode == "cloud":
        from core.pipeline.cloud_pipeline import CloudPipeline
        pipeline = CloudPipeline(cfg, logger)
        pipeline.run()

    elif args.mode == "vehicle":
        from core.pipeline.vehicle_pipeline import VehiclePipeline
        pipeline = VehiclePipeline(cfg, logger)
        pipeline.run()

    elif args.mode == "e2e":
        from core.pipeline.end_to_end import E2EPipeline
        pipeline = E2EPipeline(cfg, logger)
        pipeline.run()

    logger.info("Done.")


if __name__ == "__main__":
    main()
