"""Zero-shot evaluation using lm-eval harness.

Evaluates quantized/fine-tuned models on ARC-e, ARC-c, BoolQ.
"""

from typing import Dict, List, Optional

import torch


def run_zeroshot_eval(
    model: torch.nn.Module,
    tokenizer,
    tasks: List[str] = None,
    batch_size: int = 1,
    device: str = "cuda",
) -> Dict[str, float]:
    """Run zero-shot evaluation using lm-eval harness.

    Args:
        model: Causal LM model.
        tokenizer: HuggingFace tokenizer.
        tasks: List of task names. Defaults to ['arc_easy', 'arc_challenge', 'boolq'].
        batch_size: Evaluation batch size.
        device: Device string.

    Returns:
        Dictionary mapping task names to accuracy values.
    """
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    if tasks is None:
        tasks = ["arc_easy", "arc_challenge", "boolq"]

    # Wrap model for lm-eval
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
    )

    # Run evaluation
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        batch_size=batch_size,
    )

    # Extract accuracy metrics
    metrics = {}
    for task_name in tasks:
        task_results = results["results"].get(task_name, {})
        # lm-eval stores accuracy as 'acc' or 'acc,none'
        acc = task_results.get("acc,none", task_results.get("acc", 0.0))
        metrics[task_name] = acc

    return metrics


def run_simple_zeroshot(
    model: torch.nn.Module,
    tokenizer,
    dataset_name: str,
    cache_dir: Optional[str] = None,
    device: str = "cuda",
) -> float:
    """Simple zero-shot evaluation without lm-eval (fallback).

    Uses a direct log-likelihood approach for multiple-choice tasks.
    """
    from datasets import load_dataset

    model.eval()
    correct = 0
    total = 0

    if dataset_name in ("arc_easy", "arc_challenge"):
        subset = "ARC-Easy" if dataset_name == "arc_easy" else "ARC-Challenge"
        ds = load_dataset(
            "allenai/ai2_arc", subset, split="test", cache_dir=cache_dir
        )

        for example in ds:
            question = example["question"]
            choices = example["choices"]["text"]
            answer_key = example["answerKey"]
            label_idx = ord(answer_key) - ord("A")

            log_likelihoods = []
            for choice in choices:
                prompt = f"Question: {question}\nAnswer: {choice}"
                inputs = tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=512
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs, labels=inputs["input_ids"])
                log_likelihoods.append(-outputs.loss.item())

            pred = max(range(len(log_likelihoods)), key=lambda i: log_likelihoods[i])
            if pred == label_idx:
                correct += 1
            total += 1

    elif dataset_name == "boolq":
        ds = load_dataset(
            "super_glue", "boolq", split="validation", cache_dir=cache_dir
        )

        for example in ds:
            passage = example["passage"]
            question_text = example["question"]
            label = example["label"]

            scores = []
            for answer in ["No", "Yes"]:
                prompt = f"{passage}\nQuestion: {question_text}\nAnswer: {answer}"
                inputs = tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=512
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs, labels=inputs["input_ids"])
                scores.append(-outputs.loss.item())

            pred = max(range(len(scores)), key=lambda i: scores[i])
            if pred == label:
                correct += 1
            total += 1

    return correct / max(total, 1)
