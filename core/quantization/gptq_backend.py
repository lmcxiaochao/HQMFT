"""AutoGPTQ backend wrapper for standard GPTQ quantization.

Provides a thin layer over AutoGPTQ for per-layer quantization
with configurable bit-widths and group sizes.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn


def fake_quantize_channel(
    weight: torch.Tensor,
    bits: int,
    group_size: int = 128,
    symmetric: bool = True,
) -> torch.Tensor:
    """Simulate quantization on a weight tensor (quantize then dequantize).

    Args:
        weight: Weight tensor of shape (out_features, in_features).
        bits: Quantization bit-width.
        group_size: Group size for grouped quantization.
        symmetric: Whether to use symmetric quantization.

    Returns:
        Fake-quantized weight tensor (same shape, same dtype).
    """
    if bits >= 16:
        return weight.clone()

    out_features, in_features = weight.shape
    n_groups = (in_features + group_size - 1) // group_size
    q_weight = weight.clone()

    for g in range(n_groups):
        start = g * group_size
        end = min(start + group_size, in_features)
        group_w = weight[:, start:end]

        if symmetric:
            max_val = group_w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            qmax = (1 << (bits - 1)) - 1
            scale = max_val / qmax
            q_int = (group_w / scale).round().clamp(-qmax, qmax)
            q_weight[:, start:end] = q_int * scale
        else:
            min_val = group_w.amin(dim=1, keepdim=True)
            max_val = group_w.amax(dim=1, keepdim=True)
            range_val = (max_val - min_val).clamp(min=1e-8)
            qmax = (1 << bits) - 1
            scale = range_val / qmax
            zero_point = (-min_val / scale).round()
            q_int = ((group_w - min_val) / scale).round().clamp(0, qmax)
            q_weight[:, start:end] = q_int * scale + min_val

    return q_weight


def fake_quantize_rows(
    weight: torch.Tensor,
    row_bits: torch.Tensor,
    group_size: int = 128,
    sym_threshold: int = 4,
) -> torch.Tensor:
    """Per-row (per-channel) fake quantization with different bit-widths.

    Args:
        weight: (out_features, in_features).
        row_bits: (out_features,) int tensor, bit-width per output channel.
        group_size: Group size for grouped quantization.
        sym_threshold: Bits >= this use symmetric; below use asymmetric.

    Returns:
        Fake-quantized weight tensor.
    """
    q_weight = weight.clone()
    unique_bits = row_bits.unique().tolist()

    for bits in unique_bits:
        bits = int(bits)
        if bits >= 16:
            continue
        mask = row_bits == bits
        rows = weight[mask]
        symmetric = bits >= sym_threshold
        q_rows = fake_quantize_channel(rows, bits, group_size, symmetric)
        q_weight[mask] = q_rows

    return q_weight


class GPTQQuantizer:
    """GPTQ-based quantizer using AutoGPTQ library.

    For full GPTQ with Hessian-based optimal rounding, this wraps
    AutoGPTQ. For simpler per-channel quantization scenarios, it
    falls back to RTN (round-to-nearest).
    """

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        symmetric: bool = True,
        use_autogptq: bool = True,
    ):
        self.bits = bits
        self.group_size = group_size
        self.symmetric = symmetric
        self.use_autogptq = use_autogptq

    def quantize_model_autogptq(
        self,
        model_name: str,
        calib_dataset: list,
        output_dir: str,
        bits: Optional[int] = None,
    ) -> None:
        """Quantize a full model using AutoGPTQ.

        Args:
            model_name: HuggingFace model name or local path.
            calib_dataset: List of calibration text strings.
            output_dir: Directory to save quantized model.
            bits: Override bit-width (default: self.bits).
        """
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

        bits = bits or self.bits

        quantize_config = BaseQuantizeConfig(
            bits=bits,
            group_size=self.group_size,
            desc_act=False,
            sym=self.symmetric,
        )

        model = AutoGPTQForCausalLM.from_pretrained(
            model_name,
            quantize_config=quantize_config,
        )

        model.quantize(calib_dataset)
        model.save_quantized(output_dir)

    def quantize_linear_gptq(
        self,
        linear: nn.Linear,
        hessian_inv: torch.Tensor,
        bits: int,
        group_size: int = 128,
        blocksize: int = 128,
    ) -> torch.Tensor:
        """GPTQ quantization for a single linear layer (Eq. 8-12).

        Implements the GPTQ algorithm with Cholesky decomposition
        and batch processing as described in the paper.

        Args:
            linear: Linear layer to quantize.
            hessian_inv: Inverse Hessian of the layer (in_features x in_features).
            bits: Target bit-width.
            group_size: Quantization group size.
            blocksize: Block size for batched GPTQ.

        Returns:
            Quantized weight tensor.
        """
        W = linear.weight.data.clone().float()
        n_rows, n_cols = W.shape

        # Cholesky decomposition of H^{-1} (Eq. 11)
        H_inv = hessian_inv.float()
        try:
            L = torch.linalg.cholesky(H_inv)
            T = L.t()  # Upper triangular
        except RuntimeError:
            # Fallback: add diagonal damping
            damp = 0.01 * torch.diag(H_inv).mean()
            H_inv_damped = H_inv + damp * torch.eye(
                H_inv.shape[0], device=H_inv.device
            )
            L = torch.linalg.cholesky(H_inv_damped)
            T = L.t()

        Q = torch.zeros_like(W)
        Err = torch.zeros_like(W)

        sym = bits >= 4

        # Process in blocks (GPTQ batch processing)
        for block_start in range(0, n_cols, blocksize):
            block_end = min(block_start + blocksize, n_cols)
            block_size = block_end - block_start

            W_block = W[:, block_start:block_end].clone()
            Q_block = torch.zeros_like(W_block)
            Err_block = torch.zeros_like(W_block)

            T_block = T[block_start:block_end, block_start:block_end]

            for j in range(block_size):
                col_idx = block_start + j
                w = W_block[:, j]
                d = T_block[j, j]

                # Quantize column (Eq. 12)
                if sym:
                    max_val = w.abs().max().clamp(min=1e-8)
                    qmax = (1 << (bits - 1)) - 1
                    scale = max_val / qmax
                    q = (w / scale).round().clamp(-qmax, qmax) * scale
                else:
                    min_val = w.min()
                    max_val = w.max()
                    range_val = (max_val - min_val).clamp(min=1e-8)
                    qmax = (1 << bits) - 1
                    scale = range_val / qmax
                    q = ((w - min_val) / scale).round().clamp(0, qmax) * scale + min_val

                Q_block[:, j] = q
                err = (w - q) / d

                # Update remaining columns in block
                if j + 1 < block_size:
                    W_block[:, j + 1:] -= err.unsqueeze(1) * T_block[j, j + 1:block_size].unsqueeze(0)

                Err_block[:, j] = err

            Q[:, block_start:block_end] = Q_block

            # Delayed batch update for columns outside current block (Eq. 10)
            if block_end < n_cols:
                W[:, block_end:] -= Err_block @ T[block_start:block_end, block_end:]

        return Q.to(linear.weight.dtype)

    def compute_hessian(
        self,
        input_features: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the Hessian matrix for GPTQ from input activations.

        H = 2 * X^T @ X / n_samples

        Args:
            input_features: Input activations of shape (n_samples, seq_len, in_features).

        Returns:
            Hessian matrix of shape (in_features, in_features).
        """
        # Reshape to 2D: (n_samples * seq_len, in_features)
        X = input_features.reshape(-1, input_features.shape[-1]).float()
        n = X.shape[0]

        H = (X.t() @ X) / n
        # Add damping for numerical stability
        damp = 0.01 * torch.diag(H).mean()
        H += damp * torch.eye(H.shape[0], device=H.device)

        return H
