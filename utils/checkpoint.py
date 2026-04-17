"""Checkpoint save/load for quantized models, indicator I, and metadata."""

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file


def save_checkpoint(
    output_dir: str,
    model: torch.nn.Module,
    indicator: Dict[str, torch.Tensor],
    bit_allocation: Dict[str, Any],
    config: Optional[dict] = None,
    metrics: Optional[dict] = None,
) -> None:
    """Save a full HQMFT checkpoint.

    Saves:
        - model weights (safetensors)
        - indicator I (torch dict)
        - bit allocation map (JSON)
        - experiment config (JSON)
        - evaluation metrics (JSON)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save model weights
    state_dict = model.state_dict()
    # Convert all tensors to CPU for saving
    cpu_state = {k: v.cpu().contiguous() for k, v in state_dict.items()}
    save_file(cpu_state, os.path.join(output_dir, "model.safetensors"))

    # Save indicator I
    indicator_cpu = {k: v.cpu() for k, v in indicator.items()}
    torch.save(indicator_cpu, os.path.join(output_dir, "indicator.pt"))

    # Save bit allocation
    # Convert tensor values to plain lists for JSON serialization
    serializable_bits = {}
    for k, v in bit_allocation.items():
        if isinstance(v, torch.Tensor):
            serializable_bits[k] = v.tolist()
        elif isinstance(v, list):
            serializable_bits[k] = v
        else:
            serializable_bits[k] = v
    with open(os.path.join(output_dir, "bit_allocation.json"), "w") as f:
        json.dump(serializable_bits, f, indent=2)

    # Save config
    if config is not None:
        with open(os.path.join(output_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2, default=str)

    # Save metrics
    if metrics is not None:
        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)


def load_checkpoint(
    checkpoint_dir: str,
    model: torch.nn.Module,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.nn.Module, Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load a full HQMFT checkpoint.

    Returns:
        (model, indicator, bit_allocation)
    """
    # Load model weights
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.exists(weight_path):
        state_dict = load_file(weight_path, device=str(device))
        model.load_state_dict(state_dict, strict=False)
    else:
        # Fallback: try pytorch format
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        if os.path.exists(pt_path):
            state_dict = torch.load(pt_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict, strict=False)

    # Load indicator
    indicator_path = os.path.join(checkpoint_dir, "indicator.pt")
    indicator = torch.load(indicator_path, map_location=device, weights_only=True)

    # Load bit allocation
    with open(os.path.join(checkpoint_dir, "bit_allocation.json"), "r") as f:
        bit_allocation = json.load(f)

    return model, indicator, bit_allocation
