"""LLaMA model wrapper for architecture-agnostic layer/channel access.

Supports LLaMA-2-7B, LLaMA-3-8B and compatible variants.
"""

from typing import Dict, List

import torch
import torch.nn as nn


class LlamaWrapper:
    """Wrapper providing uniform access to LLaMA internal layers."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.config = model.config

    def get_decoder_layers(self) -> nn.ModuleList:
        """Return the list of transformer decoder blocks."""
        return self.model.model.layers

    def get_embed_tokens(self) -> nn.Module:
        """Return the token embedding layer."""
        return self.model.model.embed_tokens

    def get_lm_head(self) -> nn.Module:
        """Return the language modeling head."""
        return self.model.lm_head

    def get_norm(self) -> nn.Module:
        """Return the final layer norm."""
        return self.model.model.norm

    def get_linear_layers(self, layer: nn.Module) -> Dict[str, nn.Linear]:
        """Return all linear layers within a single decoder block.

        For LLaMA, these are:
        - Self-attention: q_proj, k_proj, v_proj, o_proj
        - MLP (SwiGLU): gate_proj, up_proj, down_proj
        """
        linears = {}
        # Attention projections
        attn = layer.self_attn
        linears["self_attn.q_proj"] = attn.q_proj
        linears["self_attn.k_proj"] = attn.k_proj
        linears["self_attn.v_proj"] = attn.v_proj
        linears["self_attn.o_proj"] = attn.o_proj
        # MLP projections
        mlp = layer.mlp
        linears["mlp.gate_proj"] = mlp.gate_proj
        linears["mlp.up_proj"] = mlp.up_proj
        linears["mlp.down_proj"] = mlp.down_proj
        return linears

    def get_all_linear_layers(self) -> Dict[str, nn.Linear]:
        """Return all linear layers across all decoder blocks with full names."""
        all_linears = {}
        for idx, layer in enumerate(self.get_decoder_layers()):
            layer_linears = self.get_linear_layers(layer)
            for name, module in layer_linears.items():
                full_name = f"model.layers.{idx}.{name}"
                all_linears[full_name] = module
        return all_linears

    def get_model_config(self) -> Dict:
        """Return key model configuration parameters."""
        cfg = self.config
        return {
            "num_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_heads": cfg.num_attention_heads,
            "vocab_size": cfg.vocab_size,
            "max_position_embeddings": cfg.max_position_embeddings,
        }

    def get_layer_param_name_prefix(self, layer_idx: int) -> str:
        """Return parameter name prefix for a given layer index."""
        return f"model.layers.{layer_idx}"

    def get_num_output_channels(self, linear: nn.Linear) -> int:
        """Return the number of output channels (rows) of a linear layer."""
        return linear.out_features
