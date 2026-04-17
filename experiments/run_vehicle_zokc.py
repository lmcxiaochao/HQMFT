"""Run ZO-KC fine-tuning on vehicle GPU.

Usage:
    python experiments/run_vehicle_zokc.py --config configs/experiments/vehicle_zokc_rte.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import OmegaConf

from core.pipeline.vehicle_pipeline import VehiclePipeline
from utils.seed import set_seed
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="ZO-KC Vehicle Fine-tuning")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("vehicle_zokc", log_dir=cfg.logging.log_dir)

    pipeline = VehiclePipeline(cfg, logger)
    pipeline.run()


if __name__ == "__main__":
    main()
