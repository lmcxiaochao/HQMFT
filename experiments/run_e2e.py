"""End-to-end HQMFT pipeline: Cloud quantization -> Vehicle fine-tuning.

Usage:
    python experiments/run_e2e.py --config configs/experiments/e2e_llama2_rtx4090.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import OmegaConf

from core.pipeline.end_to_end import E2EPipeline
from utils.seed import set_seed
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="HQMFT End-to-End Pipeline")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("e2e", log_dir=cfg.logging.log_dir)

    pipeline = E2EPipeline(cfg, logger)
    pipeline.run()


if __name__ == "__main__":
    main()
