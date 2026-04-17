"""Greedy bit-width allocation under hardware constraints.

Implements the greedy algorithm from HQCS (Algorithm 1, Lines 18-33):
1. Key channels forced to FP16 (16-bit)
2. Non-key channels start at lowest bit-width
3. Greedily upgrade channels with highest sensitivity
4. Check memory + latency constraints after each upgrade
"""

from typing import Dict, List, Optional, Tuple

import torch

from core.hardware.constraints import compute_total_memory, check_feasibility
from core.hardware.profiles import HardwareProfile


class GreedyBitAllocator:
    """Greedy bit-width allocation optimizing quantization error under constraints."""

    def __init__(
        self,
        candidate_bits: List[int] = None,
        group_size: int = 128,
    ):
        """
        Args:
            candidate_bits: Sorted list of candidate bit-widths (ascending).
            group_size: GPTQ group size.
        """
        self.candidate_bits = sorted(candidate_bits or [2, 3, 4, 6, 8])
        self.group_size = group_size

    def allocate(
        self,
        sensitivity_scores: Dict[str, torch.Tensor],
        indicator: Dict[str, torch.Tensor],
        model_config: Dict,
        hw_profile: HardwareProfile,
        max_memory_gb: float,
        max_latency_ms: float,
        input_seq_len: int = 512,
        output_seq_len: int = 512,
    ) -> Dict[str, torch.Tensor]:
        """Greedy bit-width allocation (Algorithm 1, Lines 18-33).

        Args:
            sensitivity_scores: Per-layer per-channel sensitivity S_c.
            indicator: Per-layer boolean mask for key channels (I[c]=True).
            model_config: Model configuration (num_layers, hidden_size, vocab_size).
            hw_profile: Target vehicle hardware profile.
            max_memory_gb: Maximum memory budget.
            max_latency_ms: Maximum latency budget.
            input_seq_len: Input sequence length.
            output_seq_len: Output sequence length.

        Returns:
            Dict mapping layer_name -> int Tensor of per-channel bit-widths.
        """
        num_layers = model_config["num_layers"]
        hidden_size = model_config["hidden_size"]
        vocab_size = model_config["vocab_size"]

        min_bits = self.candidate_bits[0]

        # Initialize all channels to minimum bit-width
        bit_allocation = {}
        for name, scores in sensitivity_scores.items():
            n_channels = scores.shape[0]
            bits = torch.full((n_channels,), min_bits, dtype=torch.int32)
            # Key channels forced to FP16
            if name in indicator:
                key_mask = indicator[name]
                bits[key_mask] = 16
            bit_allocation[name] = bits

        # Collect all non-key (channel_name, channel_idx, sensitivity) tuples
        channel_list = []
        for name, scores in sensitivity_scores.items():
            key_mask = indicator.get(name, torch.zeros(scores.shape[0], dtype=torch.bool))
            for c in range(scores.shape[0]):
                if not key_mask[c]:  # Non-key channel
                    channel_list.append((name, c, scores[c].item()))

        # Sort by sensitivity (descending) - higher sensitivity gets priority
        channel_list.sort(key=lambda x: x[2], reverse=True)

        # Greedy upgrade
        for name, c_idx, _ in channel_list:
            current_bits = bit_allocation[name][c_idx].item()
            # Find next higher bit-width
            current_idx = self.candidate_bits.index(current_bits)
            if current_idx >= len(self.candidate_bits) - 1:
                continue  # Already at max candidate bit

            for try_idx in range(current_idx + 1, len(self.candidate_bits)):
                new_bits = self.candidate_bits[try_idx]
                # Temporarily upgrade
                bit_allocation[name][c_idx] = new_bits

                # Compute new average bit-width
                avg_bits = self._compute_avg_bits(bit_allocation)

                # Check constraints
                feasible, _, _ = check_feasibility(
                    num_layers=num_layers,
                    hidden_size=hidden_size,
                    vocab_size=vocab_size,
                    avg_bits=avg_bits,
                    hw_profile=hw_profile,
                    max_memory_gb=max_memory_gb,
                    max_latency_ms=max_latency_ms,
                    input_seq_len=input_seq_len,
                    output_seq_len=output_seq_len,
                )

                if feasible:
                    # Keep upgrade, try next higher
                    continue
                else:
                    # Revert to previous bit-width
                    if try_idx == current_idx + 1:
                        bit_allocation[name][c_idx] = current_bits
                    else:
                        bit_allocation[name][c_idx] = self.candidate_bits[try_idx - 1]
                    break

        return bit_allocation

    def _compute_avg_bits(self, bit_allocation: Dict[str, torch.Tensor]) -> float:
        """Compute the average bit-width across all channels."""
        total_bits = 0
        total_channels = 0
        for name, bits in bit_allocation.items():
            total_bits += bits.sum().item()
            total_channels += bits.shape[0]
        return total_bits / max(total_channels, 1)

    def get_allocation_summary(
        self, bit_allocation: Dict[str, torch.Tensor]
    ) -> Dict:
        """Get a summary of the bit-width allocation."""
        total_channels = 0
        bit_counts = {}

        for name, bits in bit_allocation.items():
            for b in bits.tolist():
                bit_counts[b] = bit_counts.get(b, 0) + 1
                total_channels += 1

        avg_bits = self._compute_avg_bits(bit_allocation)

        return {
            "avg_bits": round(avg_bits, 2),
            "total_channels": total_channels,
            "bit_distribution": {
                k: {"count": v, "ratio": round(v / total_channels, 4)}
                for k, v in sorted(bit_counts.items())
            },
        }
