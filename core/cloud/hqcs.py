"""HQCS: Hardware-aware mixed-precision Quantization based on Channel Sensitivity.

Main orchestrator implementing Algorithm 1 from the paper.

Workflow:
    1. Compute per-channel sensitivity scores (Eq. 5)
    2. Identify top-k key channels -> indicator I (Eq. 6-7)
    3. Greedy bit-width allocation under hardware constraints
    4. GPTQ-based per-channel mixed-precision quantization
    5. Save checkpoint: quantized model M', indicator I, bit allocation

Output: (quantized_model, indicator_I) where indicator_I is passed to ZO-KC.
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from core.cloud.sensitivity import ChannelSensitivityEvaluator
from core.quantization.bit_allocation import GreedyBitAllocator
from core.quantization.mixed_precision import MixedPrecisionQuantizer
from core.hardware.profiles import HardwareProfile, get_profile
from core.hardware.constraints import check_feasibility
from core.model_zoo.loader import get_model_wrapper
from utils.checkpoint import save_checkpoint


class HQCSQuantizer:
    """Hardware-aware Channel Sensitivity Quantizer (Algorithm 1).

    Orchestrates the full cloud-side HQCS quantization pipeline:
    sensitivity analysis -> key channel identification -> bit allocation -> quantization.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        calib_loader: torch.utils.data.DataLoader,
        hw_profile: HardwareProfile,
        config: dict,
        logger: logging.Logger = None,
    ):
        """
        Args:
            model: Pre-trained FP16 causal LM.
            tokenizer: HuggingFace tokenizer.
            calib_loader: Calibration data loader.
            hw_profile: Target vehicle hardware profile.
            config: Experiment configuration dict.
            logger: Optional logger.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.calib_loader = calib_loader
        self.hw_profile = hw_profile
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

        self.device = next(model.parameters()).device
        self.wrapper = get_model_wrapper(model)
        self.model_config = self.wrapper.get_model_config()

        # Quantization parameters
        q_cfg = config.get("quantization", {})
        self.candidate_bits = q_cfg.get("candidate_bits", [2, 3, 4, 6, 8])
        self.key_channel_ratio = q_cfg.get("key_channel_ratio", 0.05)
        self.group_size = q_cfg.get("group_size", 128)

        # Hardware constraints
        hw_cfg = config.get("hardware", {})
        self.max_memory_gb = hw_cfg.get("max_memory_gb") or hw_profile.memory_gb * 0.85
        self.max_latency_ms = hw_cfg.get("max_latency_ms") or 200.0
        self.input_seq_len = hw_cfg.get("input_seq_len", 512)
        self.output_seq_len = hw_cfg.get("output_seq_len", 512)

        # Internal state
        self.sensitivity_scores = None
        self.indicator = None
        self.bit_allocation = None

    def compute_sensitivity(self) -> Dict[str, torch.Tensor]:
        """Step 1-2 of Algorithm 1: Compute channel sensitivity scores.

        Uses Taylor expansion + Fisher matrix approximation (Eq. 5).

        Returns:
            Dict mapping layer_name -> sensitivity scores per channel.
        """
        self.logger.info("Computing channel sensitivity scores...")
        evaluator = ChannelSensitivityEvaluator(
            model=self.model,
            wrapper=self.wrapper,
            calib_loader=self.calib_loader,
            candidate_bits=self.candidate_bits,
            group_size=self.group_size,
            device=self.device,
        )
        self.sensitivity_scores = evaluator.evaluate()

        # Log statistics
        for name, scores in self.sensitivity_scores.items():
            self.logger.info(
                f"  {name}: min={scores.min():.6f}, max={scores.max():.6f}, "
                f"mean={scores.mean():.6f}"
            )

        return self.sensitivity_scores

    def identify_key_channels(
        self,
        sensitivity_scores: Dict[str, torch.Tensor] = None,
        top_k_ratio: float = None,
    ) -> Dict[str, torch.Tensor]:
        """Step 3 of Algorithm 1: Identify key channels (Eq. 6-7).

        Selects top-k channels with highest sensitivity as key channels.
        Key channels are kept in FP16 format and not quantized.

        I(c_i) = 1 if rank(S_{c_i}) <= k, else 0

        Args:
            sensitivity_scores: Pre-computed scores (uses self.sensitivity_scores if None).
            top_k_ratio: Fraction of channels to keep as key (overrides config).

        Returns:
            Indicator dict: layer_name -> BoolTensor(out_features).
        """
        if sensitivity_scores is None:
            sensitivity_scores = self.sensitivity_scores
        if sensitivity_scores is None:
            raise RuntimeError("Call compute_sensitivity() first.")

        top_k_ratio = top_k_ratio or self.key_channel_ratio
        self.logger.info(f"Identifying key channels (top-k ratio={top_k_ratio})...")

        # Collect all (layer_name, channel_idx, score) tuples
        all_channels = []
        for name, scores in sensitivity_scores.items():
            for c in range(scores.shape[0]):
                all_channels.append((name, c, scores[c].item()))

        # Sort descending by sensitivity score
        all_channels.sort(key=lambda x: x[2], reverse=True)

        # Select top-k
        total_channels = len(all_channels)
        k = max(1, int(total_channels * top_k_ratio))
        key_set = set()
        for i in range(k):
            name, c_idx, _ = all_channels[i]
            key_set.add((name, c_idx))

        # Build indicator tensors
        self.indicator = {}
        for name, scores in sensitivity_scores.items():
            n_channels = scores.shape[0]
            ind = torch.zeros(n_channels, dtype=torch.bool, device=self.device)
            for c in range(n_channels):
                if (name, c) in key_set:
                    ind[c] = True
            self.indicator[name] = ind

        # Log statistics
        n_key = sum(ind.sum().item() for ind in self.indicator.values())
        self.logger.info(
            f"  Total channels: {total_channels}, Key channels: {n_key} "
            f"({n_key / total_channels * 100:.1f}%)"
        )

        return self.indicator

    def allocate_bits(
        self,
        indicator: Dict[str, torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Step 4 of Algorithm 1: Greedy bit-width allocation.

        Allocates quantization bit-widths to non-key channels under
        memory and latency constraints.

        Args:
            indicator: Key channel indicator (uses self.indicator if None).

        Returns:
            Dict mapping layer_name -> int Tensor of per-channel bit-widths.
        """
        if indicator is None:
            indicator = self.indicator
        if indicator is None:
            raise RuntimeError("Call identify_key_channels() first.")

        self.logger.info("Allocating bit-widths (greedy strategy)...")

        allocator = GreedyBitAllocator(
            candidate_bits=self.candidate_bits,
            group_size=self.group_size,
        )

        self.bit_allocation = allocator.allocate(
            sensitivity_scores=self.sensitivity_scores,
            indicator=indicator,
            model_config=self.model_config,
            hw_profile=self.hw_profile,
            max_memory_gb=self.max_memory_gb,
            max_latency_ms=self.max_latency_ms,
            input_seq_len=self.input_seq_len,
            output_seq_len=self.output_seq_len,
        )

        # Log allocation summary
        summary = allocator.get_allocation_summary(self.bit_allocation)
        self.logger.info(f"  Average bits: {summary['avg_bits']}")
        self.logger.info(f"  Bit distribution: {summary['bit_distribution']}")

        return self.bit_allocation

    def quantize(self) -> Tuple[nn.Module, Dict[str, torch.Tensor]]:
        """Run the full HQCS quantization pipeline (Algorithm 1).

        Executes all steps:
            1. Compute channel sensitivity
            2. Identify key channels -> indicator I
            3. Greedy bit-width allocation
            4. GPTQ mixed-precision quantization

        Returns:
            (quantized_model, indicator_I)
        """
        # Step 1-2: Sensitivity evaluation
        self.compute_sensitivity()

        # Step 3: Key channel identification
        self.identify_key_channels()

        # Step 4: Bit-width allocation
        self.allocate_bits()

        # Step 5: GPTQ mixed-precision quantization
        self.logger.info("Performing GPTQ mixed-precision quantization...")
        quantizer = MixedPrecisionQuantizer(
            group_size=self.group_size,
        )
        self.model = quantizer.quantize_model(
            model=self.model,
            wrapper=self.wrapper,
            bit_allocation=self.bit_allocation,
            indicator=self.indicator,
            calib_loader=self.calib_loader,
            device=self.device,
        )

        # Verify hardware feasibility
        avg_bits = sum(
            b.float().mean().item() for b in self.bit_allocation.values()
        ) / len(self.bit_allocation)
        feasible, mem_gb, lat_ms = check_feasibility(
            num_layers=self.model_config["num_layers"],
            hidden_size=self.model_config["hidden_size"],
            vocab_size=self.model_config["vocab_size"],
            avg_bits=avg_bits,
            hw_profile=self.hw_profile,
            max_memory_gb=self.max_memory_gb,
            max_latency_ms=self.max_latency_ms,
            input_seq_len=self.input_seq_len,
            output_seq_len=self.output_seq_len,
        )
        self.logger.info(
            f"Hardware feasibility: {'PASS' if feasible else 'FAIL'} "
            f"(memory={mem_gb:.2f}GB/{self.max_memory_gb}GB, "
            f"latency={lat_ms:.1f}ms/{self.max_latency_ms}ms)"
        )

        return self.model, self.indicator

    def save(self, output_dir: str) -> None:
        """Save HQCS checkpoint: quantized model + indicator + bit allocation."""
        self.logger.info(f"Saving HQCS checkpoint to {output_dir}...")

        config_dict = dict(self.config) if hasattr(self.config, "items") else {}

        save_checkpoint(
            output_dir=output_dir,
            model=self.model,
            indicator=self.indicator,
            bit_allocation={
                name: bits.tolist() for name, bits in self.bit_allocation.items()
            },
            config=config_dict,
        )
        self.logger.info("Checkpoint saved.")
