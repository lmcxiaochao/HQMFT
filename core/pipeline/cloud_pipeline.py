"""Cloud pipeline: Full HQCS quantization workflow.

Orchestrates:
    1. Load FP16 model from HuggingFace
    2. Load calibration data
    3. Run HQCS quantization (sensitivity -> key channels -> bit allocation -> quantize)
    4. Evaluate quantized model (PPL)
    5. Save checkpoint (model + indicator I + bit_map)
"""

import logging
import os

import torch
from omegaconf import OmegaConf

from core.cloud.hqcs import HQCSQuantizer
from core.hardware.profiles import get_profile
from core.model_zoo.loader import load_model
from hqmft_data.calibration import get_calibration_loader
from hqmft_data.evaluation import get_ppl_eval_loader
from utils.metrics import compute_perplexity
from utils.timer import Timer


class CloudPipeline:
    """Cloud-side HQCS quantization pipeline."""

    def __init__(self, config, logger: logging.Logger = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    def run(self) -> str:
        """Execute the full cloud-side quantization pipeline.

        Returns:
            Path to the saved checkpoint directory.
        """
        cfg = self.config

        # 1. Load model
        self.logger.info("=" * 60)
        self.logger.info("HQMFT Cloud Pipeline: HQCS Quantization")
        self.logger.info("=" * 60)

        model_name = cfg.model.name
        self.logger.info(f"Loading model: {model_name}")
        with Timer("Model loading") as t:
            model, tokenizer = load_model(
                model_name=model_name,
                dtype=torch.float16,
                device_map="auto",
                cache_dir=cfg.model.get("cache_dir"),
            )
        self.logger.info(f"Model loaded in {t}")

        # 2. Load calibration data
        q_cfg = cfg.quantization
        calib_cfg = q_cfg.calibration
        self.logger.info(
            f"Loading calibration data: {calib_cfg.dataset} "
            f"(n_samples={calib_cfg.n_samples}, seq_len={calib_cfg.seq_len})"
        )
        calib_loader = get_calibration_loader(
            name=calib_cfg.dataset,
            tokenizer=tokenizer,
            n_samples=calib_cfg.n_samples,
            seq_len=calib_cfg.seq_len,
            cache_dir=cfg.model.get("cache_dir"),
        )

        # 3. Load hardware profile
        vehicle_gpu = cfg.hardware.get("vehicle_gpu", "rtx4090")
        self.logger.info(f"Target vehicle hardware: {vehicle_gpu}")
        hw_profile = get_profile(vehicle_gpu)

        # 4. Run HQCS quantization
        self.logger.info("Starting HQCS quantization...")
        quantizer = HQCSQuantizer(
            model=model,
            tokenizer=tokenizer,
            calib_loader=calib_loader,
            hw_profile=hw_profile,
            config=OmegaConf.to_container(cfg, resolve=True),
            logger=self.logger,
        )

        with Timer("HQCS quantization") as t:
            quantized_model, indicator = quantizer.quantize()
        self.logger.info(f"Quantization completed in {t}")

        # 5. Evaluate PPL on quantized model
        device = next(quantized_model.parameters()).device
        for eval_dataset in cfg.evaluation.get("ppl_datasets", ["wikitext2"]):
            self.logger.info(f"Evaluating PPL on {eval_dataset}...")
            eval_loader = get_ppl_eval_loader(
                name=eval_dataset,
                tokenizer=tokenizer,
                seq_len=cfg.evaluation.get("ppl_seq_len", 2048),
                cache_dir=cfg.model.get("cache_dir"),
            )
            ppl = compute_perplexity(quantized_model, eval_loader, device)
            self.logger.info(f"  {eval_dataset} PPL: {ppl:.2f}")

        # 6. Save checkpoint
        exp_name = cfg.get("experiment", {}).get("name", "hqcs_default")
        save_dir = os.path.join(
            cfg.logging.get("save_dir", "./results/checkpoints"),
            exp_name,
        )
        quantizer.save(save_dir)

        self.logger.info(f"Cloud pipeline complete. Checkpoint: {save_dir}")
        return save_dir
