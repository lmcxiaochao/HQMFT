"""Common data utilities: sampling, collation, sequence packing."""

from typing import List, Optional

import torch
from torch.utils.data import DataLoader, Dataset


class TextDataset(Dataset):
    """Generic dataset wrapping tokenized input_ids."""

    def __init__(self, encodings: torch.Tensor):
        """
        Args:
            encodings: Tensor of shape (n_samples, seq_len).
        """
        self.encodings = encodings

    def __len__(self):
        return self.encodings.size(0)

    def __getitem__(self, idx):
        return {"input_ids": self.encodings[idx]}


def tokenize_and_chunk(
    texts: List[str],
    tokenizer,
    seq_len: int,
    n_samples: Optional[int] = None,
) -> torch.Tensor:
    """Tokenize texts and chunk into fixed-length sequences.

    Args:
        texts: List of raw text strings.
        tokenizer: HuggingFace tokenizer.
        seq_len: Target sequence length.
        n_samples: Maximum number of samples to return.

    Returns:
        Tensor of shape (n_samples, seq_len).
    """
    # Concatenate all texts
    full_text = "\n\n".join(texts)
    tokens = tokenizer.encode(full_text, add_special_tokens=False)
    tokens = torch.tensor(tokens, dtype=torch.long)

    # Chunk into seq_len pieces
    n_chunks = tokens.size(0) // seq_len
    if n_chunks == 0:
        # Pad if text is shorter than seq_len
        padded = torch.zeros(seq_len, dtype=torch.long)
        padded[: tokens.size(0)] = tokens
        return padded.unsqueeze(0)

    tokens = tokens[: n_chunks * seq_len]
    chunks = tokens.view(n_chunks, seq_len)

    if n_samples is not None and n_samples < chunks.size(0):
        indices = torch.randperm(chunks.size(0))[:n_samples]
        chunks = chunks[indices]

    return chunks


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Build a DataLoader with standard settings."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
