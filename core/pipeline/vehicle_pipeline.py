"""Vehicle pipeline: Full ZO-KC fine-tuning workflow.

Orchestrates:
    1. Load HQCS checkpoint (quantized model + indicator I)
    2. Load task-specific fine-tuning dataset
    3. Run ZO-KC fine-tuning (Algorithm 2)
    4. Evaluate fine-tuned model
    5. Save fine-tuned model
"""

import logging
import os

import torch
from omegaconf import OmegaConf

from core.vehicle.zo_kc import ZOKCFinetuner
from core.model_zoo.loader import load_model
from hqmft_data.superglue import get_superglue_loader, get_task_eval_fn
from utils.checkpoint import load_checkpoint
from utils.timer import Timer


class VehiclePipeline:
    """Vehicle-side ZO-KC fine-tuning pipeline."""

    def __init__(self, config, logger: logging.Logger = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    def run(self) -> str:
        """Execute the full vehicle-side fine-tuning pipeline.

        Returns:
            Path to the saved fine-tuned model directory.
        """
        cfg = self.config

        self.logger.info("=" * 60)
        self.logger.info("HQMFT Vehicle Pipeline: ZO-KC Fine-tuning")
        self.logger.info("=" * 60)

        # 1. Load model
        model_name = cfg.model.name
        self.logger.info(f"Loading base model: {model_name}")
        model, tokenizer = load_model(
            model_name=model_name,
            dtype=torch.float16,
            device_map="auto",
            cache_dir=cfg.model.get("cache_dir"),
        )
        device = next(model.parameters()).device

        # 2. Load HQCS checkpoint (quantized weights + indicator)
        checkpoint_dir = cfg.get("checkpoint", {}).get("load_dir")
        if checkpoint_dir is None:
            # Default: look for the cloud pipeline output
            exp_name = cfg.get("experiment", {}).get("name", "hqcs_default")
            checkpoint_dir = os.path.join(
                cfg.logging.get("save_dir", "./results/checkpoints"),
                exp_name.replace("vehicle_", "cloud_").replace("zokc_", "hqcs_"),
            )

        self.logger.info(f"Loading HQCS checkpoint from: {checkpoint_dir}")
        model, indicator, bit_allocation = load_checkpoint(
            checkpoint_dir, model, device
        )

        # Move indicator to device
        indicator = {k: v.to(device) for k, v in indicator.items()}

        # 3. Load fine-tuning dataset
        ft_cfg = cfg.fine_tuning
        task = ft_cfg.get("task", "rte")
        batch_size = ft_cfg.get("batch_size", 8)
        self.logger.info(f"Loading fine-tuning dataset: {task}")

        train_loader = get_superglue_loader(
            task=task,
            tokenizer=tokenizer,
            split="train",
            batch_size=batch_size,
            cache_dir=cfg.model.get("cache_dir"),
        )

        # 4. Build evaluation function
        eval_fn = get_task_eval_fn(
            task=task,
            tokenizer=tokenizer,
            cache_dir=cfg.model.get("cache_dir"),
            device=str(device),
        )

        # 5. Run ZO-KC fine-tuning
        self.logger.info("Starting ZO-KC fine-tuning...")
        finetuner = ZOKCFinetuner(
            model=model,
            indicator=indicator,
            config=OmegaConf.to_container(cfg, resolve=True),
            logger=self.logger,
        )

        with Timer("ZO-KC fine-tuning") as t:
            history = finetuner.fine_tune(
                train_loader=train_loader,
                eval_fn=eval_fn,
            )
        self.logger.info(f"Fine-tuning completed in {t}")

        # 6. Save fine-tuned model
        exp_name = cfg.get("experiment", {}).get("name", "zokc_default")
        save_dir = os.path.join(
            cfg.logging.get("save_dir", "./results/checkpoints"),
            f"{exp_name}_finetuned",
        )
        finetuner.merge_and_save(save_dir)

        # Save training history
        import json
        history_path = os.path.join(save_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(
                {k: [float(v) for v in vals] for k, vals in history.items()},
                f,
                indent=2,
            )

        self.logger.info(f"Vehicle pipeline complete. Model saved: {save_dir}")
        return save_dir
