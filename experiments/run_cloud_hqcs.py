"""Run HQCS quantization on cloud GPU.

Usage:
    python experiments/run_cloud_hqcs.py --config configs/experiments/cloud_hqcs_llama2.yaml
    python experiments/run_cloud_hqcs.py --config configs/experiments/cloud_hqcs_llama2.yaml \
        --override model.name=facebook/opt-6.7b
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import OmegaConf

from core.pipeline.cloud_pipeline import CloudPipeline
from utils.seed import set_seed
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="HQCS Cloud Quantization")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    # Load config
    default_cfg = OmegaConf.load("configs/default.yaml")
    exp_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, exp_cfg)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    set_seed(cfg.get("seed", 42))
    logger = setup_logger("cloud_hqcs", log_dir=cfg.logging.log_dir)

    pipeline = CloudPipeline(cfg, logger)
    pipeline.run()


if __name__ == "__main__":
    main()
