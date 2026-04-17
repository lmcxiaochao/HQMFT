"""Channel sensitivity evaluation using Taylor expansion + Fisher matrix.

Implements Eq. 5 from the paper:
    S_c = (1/|D|) * sum_d |g_d^T(c_q - c_0) + 0.5 * (g_d^T(c_q - c_0))^2|

Where:
    - c_0 is the original channel weight
    - c_q is the quantized channel weight
    - g_d is the gradient of loss w.r.t. channel weights on sample d
    - The Fisher matrix approximates the Hessian (Eq. 4)
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from core.quantization.gptq_backend import fake_quantize_channel


class ChannelSensitivityEvaluator:
    """Evaluate channel sensitivity for HQCS quantization.

    For each linear layer, computes per-output-channel sensitivity scores
    that indicate how much quantization error each channel introduces.
    """

    def __init__(
        self,
        model: nn.Module,
        wrapper,
        calib_loader: torch.utils.data.DataLoader,
        candidate_bits: List[int] = None,
        group_size: int = 128,
        device: torch.device = None,
    ):
        """
        Args:
            model: Pre-trained FP16 model.
            wrapper: Architecture wrapper (LlamaWrapper or OPTWrapper).
            calib_loader: Calibration data loader.
            candidate_bits: Candidate bit-widths for sensitivity evaluation.
            group_size: Quantization group size.
            device: Computation device.
        """
        self.model = model
        self.wrapper = wrapper
        self.calib_loader = calib_loader
        self.candidate_bits = candidate_bits or [4]
        self.group_size = group_size
        self.device = device or next(model.parameters()).device

    def _collect_gradients(self) -> Dict[str, List[torch.Tensor]]:
        """Collect per-sample gradients for all linear layer weights.

        Returns:
            Dict mapping layer_name -> list of gradient tensors (one per sample).
        """
        all_linears = self.wrapper.get_all_linear_layers()
        grad_accum = {name: [] for name in all_linears}

        self.model.train()  # Enable gradient computation
        for param in self.model.parameters():
            param.requires_grad_(False)
        # Only enable gradients for linear layer weights
        for name, linear in all_linears.items():
            linear.weight.requires_grad_(True)

        for batch in tqdm(self.calib_loader, desc="Collecting gradients"):
            input_ids = batch["input_ids"].to(self.device)
            self.model.zero_grad()

            outputs = self.model(input_ids=input_ids, labels=input_ids)
            loss = outputs.loss
            loss.backward()

            for name, linear in all_linears.items():
                if linear.weight.grad is not None:
                    # Clone gradient and detach
                    grad_accum[name].append(linear.weight.grad.detach().clone())

            self.model.zero_grad()

        # Restore model state
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        return grad_accum

    def evaluate(self) -> Dict[str, torch.Tensor]:
        """Compute per-channel sensitivity scores for all linear layers.

        Implements Eq. 5:
            S_c = (1/|D|) * sum_d |g_d^T(c_q - c_0) + 0.5*(g_d^T(c_q - c_0))^2|

        For each candidate bit-width, computes sensitivity and returns the
        minimum sensitivity across bit-widths (as per Algorithm 1, Line 12).

        Returns:
            Dict mapping layer_name -> Tensor of shape (out_features,)
            with sensitivity scores per output channel.
        """
        all_linears = self.wrapper.get_all_linear_layers()

        # Collect gradients
        grad_accum = self._collect_gradients()
        n_samples = len(next(iter(grad_accum.values())))

        sensitivity_scores = {}

        for name, linear in tqdm(
            all_linears.items(), desc="Computing channel sensitivity"
        ):
            weight = linear.weight.data  # (out_features, in_features)
            out_features = weight.shape[0]
            grads = grad_accum[name]  # List of (out_features, in_features) tensors

            # Initialize: track minimum sensitivity across bit-widths
            min_sensitivity = torch.full(
                (out_features,), float("inf"), device=self.device
            )

            for bits in self.candidate_bits:
                # Compute quantized weight (fake quantize)
                symmetric = bits >= 4
                w_q = fake_quantize_channel(
                    weight, bits, self.group_size, symmetric
                )

                # Quantization error: delta_c = c_q - c_0
                delta = w_q - weight  # (out_features, in_features)

                # Accumulate sensitivity over calibration samples
                channel_sensitivity = torch.zeros(out_features, device=self.device)

                for g_d in grads:
                    # g_d: (out_features, in_features) - gradient per channel
                    # Per-channel dot product: g_d^T * delta_c
                    # = sum over in_features of g_d[c, :] * delta[c, :]
                    dot = (g_d * delta).sum(dim=1)  # (out_features,)

                    # First-order + second-order term (Eq. 5)
                    sensitivity = (dot + 0.5 * dot ** 2).abs()
                    channel_sensitivity += sensitivity

                # Average over samples
                channel_sensitivity /= max(n_samples, 1)

                # Track minimum across bit-widths (Algorithm 1, Line 12)
                min_sensitivity = torch.min(min_sensitivity, channel_sensitivity)

            sensitivity_scores[name] = min_sensitivity

        return sensitivity_scores

    def evaluate_for_bitwidth(
        self, bits: int
    ) -> Dict[str, torch.Tensor]:
        """Compute sensitivity scores for a specific bit-width.

        Useful for comparing sensitivity under different quantization levels.
        """
        all_linears = self.wrapper.get_all_linear_layers()
        grad_accum = self._collect_gradients()
        n_samples = len(next(iter(grad_accum.values())))

        sensitivity_scores = {}
        symmetric = bits >= 4

        for name, linear in all_linears.items():
            weight = linear.weight.data
            out_features = weight.shape[0]

            w_q = fake_quantize_channel(weight, bits, self.group_size, symmetric)
            delta = w_q - weight

            channel_sensitivity = torch.zeros(out_features, device=self.device)
            for g_d in grad_accum[name]:
                dot = (g_d * delta).sum(dim=1)
                sensitivity = (dot + 0.5 * dot ** 2).abs()
                channel_sensitivity += sensitivity

            channel_sensitivity /= max(n_samples, 1)
            sensitivity_scores[name] = channel_sensitivity

        return sensitivity_scores
