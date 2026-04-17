"""Unified model loading via HuggingFace transformers."""

from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Supported models and default architecture mapping
SUPPORTED_MODELS = {
    "meta-llama/Llama-2-7b-hf": "llama",
    "meta-llama/Meta-Llama-3-8B": "llama",
    "facebook/opt-6.7b": "opt",
}


def detect_architecture(model_name: str) -> str:
    """Detect model architecture from model name."""
    if model_name in SUPPORTED_MODELS:
        return SUPPORTED_MODELS[model_name]
    name_lower = model_name.lower()
    if "llama" in name_lower:
        return "llama"
    elif "opt" in name_lower:
        return "opt"
    else:
        raise ValueError(
            f"Cannot detect architecture for '{model_name}'. "
            f"Supported: {list(SUPPORTED_MODELS.keys())}"
        )


def load_model(
    model_name: str,
    dtype: torch.dtype = torch.float16,
    device_map: str = "auto",
    cache_dir: str = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a pre-trained causal LM and tokenizer from HuggingFace.

    Args:
        model_name: HuggingFace model identifier or local path.
        dtype: Model dtype (default: float16).
        device_map: Device placement strategy.
        cache_dir: Cache directory for model weights.

    Returns:
        (model, tokenizer) tuple.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    return model, tokenizer


def get_model_wrapper(model):
    """Get the appropriate architecture wrapper for a model."""
    model_type = model.config.model_type
    if model_type in ("llama",):
        from core.model_zoo.llama_wrapper import LlamaWrapper
        return LlamaWrapper(model)
    elif model_type in ("opt",):
        from core.model_zoo.opt_wrapper import OPTWrapper
        return OPTWrapper(model)
    else:
        raise ValueError(f"No wrapper for model_type='{model_type}'")
