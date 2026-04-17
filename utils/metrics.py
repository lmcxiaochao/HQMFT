"""Metrics computation: perplexity, accuracy, F1."""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def compute_perplexity(
    model: torch.nn.Module,
    eval_loader: DataLoader,
    device: torch.device,
    max_seq_len: int = 2048,
) -> float:
    """Compute perplexity on an evaluation dataset.

    Args:
        model: Language model with a causal LM head.
        eval_loader: DataLoader yielding dicts with ``input_ids``.
        device: Device to run evaluation on.
        max_seq_len: Maximum sequence length for sliding window.

    Returns:
        Perplexity (float).
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in tqdm(eval_loader, desc="Computing PPL"):
        input_ids = batch["input_ids"].to(device)
        # Sliding window for long sequences
        seq_len = input_ids.size(1)
        if seq_len <= max_seq_len:
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss = outputs.loss
            n_tokens = (input_ids[:, 1:] != -100).sum().item()
            if n_tokens == 0:
                n_tokens = input_ids[:, 1:].numel()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
        else:
            # Sliding window evaluation
            prev_end = 0
            for start in range(0, seq_len, max_seq_len):
                end = min(start + max_seq_len, seq_len)
                chunk = input_ids[:, start:end]
                target = chunk.clone()
                # Avoid double-counting overlapping tokens
                if start > 0:
                    overlap = prev_end - start
                    if overlap > 0:
                        target[:, :overlap] = -100
                outputs = model(input_ids=chunk, labels=target)
                n_tokens = (target[:, 1:] != -100).sum().item()
                if n_tokens > 0:
                    total_loss += outputs.loss.item() * n_tokens
                    total_tokens += n_tokens
                prev_end = end

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    return perplexity


def compute_accuracy(predictions: list, labels: list) -> float:
    """Compute classification accuracy."""
    if len(predictions) == 0:
        return 0.0
    correct = sum(p == l for p, l in zip(predictions, labels))
    return correct / len(predictions)


def compute_f1(predictions: list, labels: list) -> float:
    """Compute binary F1 score."""
    tp = sum(p == 1 and l == 1 for p, l in zip(predictions, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(predictions, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(predictions, labels))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
