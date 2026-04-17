"""PPL evaluation data loaders.

Provides WikiText-2 and C4 test data for perplexity evaluation.
"""

from typing import Optional

from datasets import load_dataset
from torch.utils.data import DataLoader

from hqmft_data.data_utils import TextDataset, tokenize_and_chunk, build_dataloader


def get_wikitext2_eval(
    tokenizer,
    seq_len: int = 2048,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Load WikiText-2 test split for PPL evaluation."""
    ds = load_dataset(
        "wikitext", "wikitext-2-raw-v1", split="test", cache_dir=cache_dir
    )
    texts = [t for t in ds["text"] if len(t.strip()) > 0]
    chunks = tokenize_and_chunk(texts, tokenizer, seq_len)
    dataset = TextDataset(chunks)
    return build_dataloader(dataset, batch_size=1, shuffle=False)


def get_c4_eval(
    tokenizer,
    seq_len: int = 2048,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Load C4 validation split for PPL evaluation."""
    ds = load_dataset(
        "allenai/c4",
        "en",
        split="validation",
        streaming=False,
        cache_dir=cache_dir,
    )
    texts = [ds[i]["text"] for i in range(min(len(ds), 5000))]
    texts = [t for t in texts if len(t.strip()) > 0]
    chunks = tokenize_and_chunk(texts, tokenizer, seq_len)
    dataset = TextDataset(chunks)
    return build_dataloader(dataset, batch_size=1, shuffle=False)


def get_ppl_eval_loader(
    name: str,
    tokenizer,
    seq_len: int = 2048,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Get PPL evaluation data loader by name."""
    if name == "wikitext2":
        return get_wikitext2_eval(tokenizer, seq_len, cache_dir)
    elif name == "c4":
        return get_c4_eval(tokenizer, seq_len, cache_dir)
    else:
        raise ValueError(f"Unknown PPL eval dataset: {name}")
