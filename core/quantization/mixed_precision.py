"""Per-channel mixed-precision quantization extending GPTQ.

Applies different bit-widths per output channel within a single linear layer:
- Key channels (I[c]=1): kept in FP16 (no quantization)
- Non-key channels: quantized at their allocated bit-width using GPTQ

After GPTQ quantization, key channels help compensate quantization error
for adjacent non-key channels.
"""

from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
from tqdm import tqdm

from core.quantization.gptq_backend import GPTQQuantizer, fake_quantize_rows


class MixedPrecisionQuantizer:
    """Per-channel mixed-precision quantization based on GPTQ.

    Extends GPTQ to handle heterogeneous bit-widths per output channel,
    as described in Algorithm 1 (Lines 28-29) and Figure 5 of the paper.
    """

    def __init__(
        self,
        group_size: int = 128,
        sym_threshold: int = 4,
    ):
        self.group_size = group_size
        self.sym_threshold = sym_threshold
        self.gptq = GPTQQuantizer(group_size=group_size)

    def quantize_layer(
        self,
        linear: nn.Linear,
        bit_allocation: torch.Tensor,
        indicator: torch.Tensor,
        input_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Quantize a single linear layer with mixed-precision per channel.

        Args:
            linear: Linear layer to quantize.
            bit_allocation: Per-channel bit-widths (out_features,).
            indicator: Per-channel key channel mask (out_features,).
            input_features: Input activations for Hessian computation.
                            If None, use RTN (round-to-nearest) fallback.

        Returns:
            Quantized weight tensor.
        """
        weight = linear.weight.data.clone()
        out_features, in_features = weight.shape

        if input_features is not None and input_features.numel() > 0:
            # Full GPTQ quantization with Hessian
            return self._gptq_mixed_quantize(
                weight, bit_allocation, indicator, input_features
            )
        else:
            # RTN fallback
            return self._rtn_mixed_quantize(weight, bit_allocation, indicator)

    def _gptq_mixed_quantize(
        self,
        weight: torch.Tensor,
        bit_allocation: torch.Tensor,
        indicator: torch.Tensor,
        input_features: torch.Tensor,
    ) -> torch.Tensor:
        """GPTQ-based mixed-precision quantization.

        Groups channels by bit-width, applies GPTQ per group,
        key channels stay FP16 and help compensate errors (Fig. 5).
        """
        out_features, in_features = weight.shape
        Q = weight.clone()

        # Compute Hessian from input features
        H = self.gptq.compute_hessian(input_features)

        # Compute H^{-1} for GPTQ
        try:
            H_inv = torch.linalg.inv(H)
        except RuntimeError:
            damp = 0.01 * torch.diag(H).mean()
            H_inv = torch.linalg.inv(H + damp * torch.eye(H.shape[0], device=H.device))

        # Group channels by bit-width
        unique_bits = bit_allocation.unique().tolist()
        unique_bits = sorted([int(b) for b in unique_bits])

        for bits in unique_bits:
            if bits >= 16:
                continue  # Key channels: no quantization

            channel_mask = (bit_allocation == bits) & (~indicator)
            if not channel_mask.any():
                continue

            channel_indices = channel_mask.nonzero(as_tuple=True)[0]

            # Extract sub-weight for these channels
            sub_weight = weight[channel_indices]

            # Create a temporary linear for GPTQ
            temp_linear = nn.Linear(
                in_features, len(channel_indices), bias=False
            )
            temp_linear.weight.data = sub_weight

            # Apply GPTQ quantization
            q_sub = self.gptq.quantize_linear_gptq(
                temp_linear, H_inv, bits=bits,
                group_size=self.group_size, blocksize=128,
            )

            Q[channel_indices] = q_sub

        return Q

    def _rtn_mixed_quantize(
        self,
        weight: torch.Tensor,
        bit_allocation: torch.Tensor,
        indicator: torch.Tensor,
    ) -> torch.Tensor:
        """RTN (Round-To-Nearest) mixed-precision quantization fallback."""
        return fake_quantize_rows(
            weight, bit_allocation, self.group_size, self.sym_threshold
        )

    def quantize_model(
        self,
        model: nn.Module,
        wrapper,
        bit_allocation: Dict[str, torch.Tensor],
        indicator: Dict[str, torch.Tensor],
        calib_loader: torch.utils.data.DataLoader = None,
        device: torch.device = None,
    ) -> nn.Module:
        """Quantize all linear layers in the model with mixed precision.

        Args:
            model: Pre-trained FP16 model.
            wrapper: Architecture wrapper.
            bit_allocation: Per-layer per-channel bit-widths.
            indicator: Per-layer key channel indicator.
            calib_loader: Calibration data loader for Hessian computation.
            device: Computation device.

        Returns:
            Model with quantized weights.
        """
        device = device or next(model.parameters()).device
        all_linears = wrapper.get_all_linear_layers()

        # Collect input features via hooks if calib_loader is provided
        input_cache = {}
        hooks = []

        if calib_loader is not None:
            def make_hook(name):
                def hook_fn(module, input, output):
                    if name not in input_cache:
                        input_cache[name] = []
                    # input[0]: (batch, seq_len, in_features)
                    input_cache[name].append(input[0].detach().cpu())
                return hook_fn

            for name, linear in all_linears.items():
                h = linear.register_forward_hook(make_hook(name))
                hooks.append(h)

            # Run calibration forward passes
            model.eval()
            with torch.no_grad():
                for batch in tqdm(calib_loader, desc="Collecting activations"):
                    input_ids = batch["input_ids"].to(device)
                    model(input_ids=input_ids)

            # Remove hooks
            for h in hooks:
                h.remove()

        # Quantize each linear layer
        for name, linear in tqdm(all_linears.items(), desc="Quantizing layers"):
            if name not in bit_allocation:
                continue

            bits = bit_allocation[name].to(device)
            ind = indicator.get(
                name, torch.zeros(linear.out_features, dtype=torch.bool)
            ).to(device)

            # Get cached input features
            inp_feat = None
            if name in input_cache and input_cache[name]:
                inp_feat = torch.cat(input_cache[name], dim=0).to(device)

            # Quantize
            q_weight = self.quantize_layer(linear, bits, ind, inp_feat)
            linear.weight.data.copy_(q_weight)

            # Free memory
            if name in input_cache:
                del input_cache[name]

        return model
