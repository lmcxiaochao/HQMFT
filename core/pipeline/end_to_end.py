"""End-to-end pipeline: Cloud HQCS quantization -> Vehicle ZO-KC fine-tuning.

Combines both pipelines into a single workflow:
    1. Cloud: HQCS quantization -> checkpoint
    2. Vehicle: Load checkpoint -> ZO-KC fine-tuning
    3. Evaluation: PPL + zero-shot + task accuracy
"""

import logging

from core.pipeline.cloud_pipeline import CloudPipeline
from core.pipeline.vehicle_pipeline import VehiclePipeline


class E2EPipeline:
    """End-to-end HQMFT pipeline combining cloud and vehicle stages."""

    def __init__(self, config, logger: logging.Logger = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    def run(self) -> None:
        """Execute the full end-to-end pipeline."""
        self.logger.info("=" * 60)
        self.logger.info("HQMFT End-to-End Pipeline")
        self.logger.info("=" * 60)

        # Stage 1: Cloud-side HQCS quantization
        self.logger.info("\n>>> Stage 1: Cloud HQCS Quantization <<<")
        cloud = CloudPipeline(self.config, self.logger)
        checkpoint_dir = cloud.run()

        # Update config to point to the checkpoint
        from omegaconf import OmegaConf
        cfg_override = OmegaConf.create({
            "checkpoint": {"load_dir": checkpoint_dir}
        })
        vehicle_config = OmegaConf.merge(self.config, cfg_override)

        # Stage 2: Vehicle-side ZO-KC fine-tuning
        self.logger.info("\n>>> Stage 2: Vehicle ZO-KC Fine-tuning <<<")
        vehicle = VehiclePipeline(vehicle_config, self.logger)
        model_dir = vehicle.run()

        self.logger.info("\n" + "=" * 60)
        self.logger.info("End-to-end pipeline complete!")
        self.logger.info(f"  Checkpoint: {checkpoint_dir}")
        self.logger.info(f"  Fine-tuned model: {model_dir}")
        self.logger.info("=" * 60)
