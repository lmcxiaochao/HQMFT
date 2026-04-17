"""Calibration data loaders for GPTQ quantization.

Provides WikiText-2 and C4 calibration data as tokenized fixed-length sequences.
Paper settings: 128 samples, seq_len=512.
"""

from typing import Optional

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from hqmft_data.data_utils import TextDataset, tokenize_and_chunk, build_dataloader


def get_wikitext2_calibration(
    tokenizer,
    n_samples: int = 128,
    seq_len: int = 512,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Load WikiText-2 training split as calibration data."""
    ds = load_dataset(
        "wikitext", "wikitext-2-raw-v1", split="train", cache_dir=cache_dir
    )
    texts = [t for t in ds["text"] if len(t.strip()) > 0]
    chunks = tokenize_and_chunk(texts, tokenizer, seq_len, n_samples)
    dataset = TextDataset(chunks)
    return build_dataloader(dataset, batch_size=1, shuffle=False)


def get_c4_calibration(
    tokenizer,
    n_samples: int = 128,
    seq_len: int = 512,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Load C4 validation split as calibration data."""
    ds = load_dataset(
        "allenai/c4",
        "en",
        split="validation",
        streaming=False,
        cache_dir=cache_dir,
    )
    # Take a subset of texts
    texts = [ds[i]["text"] for i in range(min(len(ds), n_samples * 10))]
    texts = [t for t in texts if len(t.strip()) > 0]
    chunks = tokenize_and_chunk(texts, tokenizer, seq_len, n_samples)
    dataset = TextDataset(chunks)
    return build_dataloader(dataset, batch_size=1, shuffle=False)


def get_calibration_loader(
    name: str,
    tokenizer,
    n_samples: int = 128,
    seq_len: int = 512,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Get calibration data loader by name.

    Args:
        name: Dataset name, one of 'wikitext2', 'c4'.
        tokenizer: HuggingFace tokenizer.
        n_samples: Number of calibration samples.
        seq_len: Sequence length per sample.
        cache_dir: Optional cache directory for downloaded data.

    Returns:
        DataLoader yielding dicts with 'input_ids' tensors.
    """
    if name == "wikitext2":
        return get_wikitext2_calibration(tokenizer, n_samples, seq_len, cache_dir)
    elif name == "c4":
        return get_c4_calibration(tokenizer, n_samples, seq_len, cache_dir)
    else:
        raise ValueError(f"Unknown calibration dataset: {name}. Use 'wikitext2' or 'c4'.")
