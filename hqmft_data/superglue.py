"""SuperGLUE task loaders for ZO-KC fine-tuning.

Supports: RTE, BoolQ, WiC, COPA, CB, WSC.
Each task is formatted into a text-to-label classification format.
"""

from typing import Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset


# Task-specific templates
TASK_TEMPLATES = {
    "rte": {
        "format": "{premise}\nQuestion: {hypothesis} True or False?\nAnswer:",
        "labels": ["True", "False"],  # entailment=0, not_entailment=1
        "label_key": "label",
        "num_labels": 2,
    },
    "boolq": {
        "format": "{passage}\nQuestion: {question}?\nAnswer:",
        "labels": ["No", "Yes"],  # False=0, True=1
        "label_key": "label",
        "num_labels": 2,
    },
    "wic": {
        "format": "Sentence 1: {sentence1}\nSentence 2: {sentence2}\n"
        'Question: Is the word "{word}" used in the same way in both sentences?\nAnswer:',
        "labels": ["No", "Yes"],
        "label_key": "label",
        "num_labels": 2,
    },
    "copa": {
        "format": "Premise: {premise}\nQuestion: What is the {question}?\n"
        "Choice 1: {choice1}\nChoice 2: {choice2}\nAnswer:",
        "labels": ["1", "2"],
        "label_key": "label",
        "num_labels": 2,
    },
    "cb": {
        "format": "{premise}\nQuestion: {hypothesis} True, False, or Neither?\nAnswer:",
        "labels": ["True", "False", "Neither"],
        "label_key": "label",
        "num_labels": 3,
    },
    "wsc": {
        "format": "{text}\nQuestion: Does '{span1_text}' refer to '{span2_text}'?\nAnswer:",
        "labels": ["No", "Yes"],
        "label_key": "label",
        "num_labels": 2,
    },
}


class SuperGLUEDataset(Dataset):
    """SuperGLUE task dataset formatted for causal LM fine-tuning."""

    def __init__(
        self,
        task: str,
        split: str = "train",
        tokenizer=None,
        max_length: int = 256,
        cache_dir: Optional[str] = None,
    ):
        self.task = task
        self.template = TASK_TEMPLATES[task]
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load raw dataset
        self.raw_data = load_dataset(
            "super_glue", task, split=split, cache_dir=cache_dir
        )

    def __len__(self):
        return len(self.raw_data)

    def _format_example(self, example: dict) -> Tuple[str, int]:
        """Format a raw example into (text_input, label)."""
        task = self.task

        if task == "rte":
            text = self.template["format"].format(
                premise=example["premise"],
                hypothesis=example["hypothesis"],
            )
        elif task == "boolq":
            text = self.template["format"].format(
                passage=example["passage"],
                question=example["question"],
            )
        elif task == "wic":
            text = self.template["format"].format(
                sentence1=example["sentence1"],
                sentence2=example["sentence2"],
                word=example["word"],
            )
        elif task == "copa":
            text = self.template["format"].format(
                premise=example["premise"],
                question=example["question"],
                choice1=example["choice1"],
                choice2=example["choice2"],
            )
        elif task == "cb":
            text = self.template["format"].format(
                premise=example["premise"],
                hypothesis=example["hypothesis"],
            )
        elif task == "wsc":
            text = self.template["format"].format(
                text=example["text"],
                span1_text=example["span1_text"],
                span2_text=example["span2_text"],
            )
        else:
            raise ValueError(f"Unknown task: {task}")

        label = example[self.template["label_key"]]
        return text, label

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        example = self.raw_data[idx]
        text, label = self._format_example(example)

        # Append the label text to form the full training sequence
        label_text = self.template["labels"][label]
        full_text = text + " " + label_text

        encoding = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # Create labels: mask the prompt part, only compute loss on the answer
        prompt_encoding = self.tokenizer(
            text, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        prompt_len = prompt_encoding["input_ids"].size(1)

        labels = input_ids.clone()
        labels[:prompt_len] = -100  # Mask prompt tokens
        labels[attention_mask == 0] = -100  # Mask padding tokens

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "label": torch.tensor(label, dtype=torch.long),
        }


def get_superglue_loader(
    task: str,
    tokenizer,
    split: str = "train",
    batch_size: int = 8,
    max_length: int = 256,
    cache_dir: Optional[str] = None,
) -> DataLoader:
    """Get a SuperGLUE task DataLoader.

    Args:
        task: Task name (rte, boolq, wic, copa, cb, wsc).
        tokenizer: HuggingFace tokenizer.
        split: Dataset split (train, validation, test).
        batch_size: Batch size.
        max_length: Max sequence length.
        cache_dir: Cache directory.

    Returns:
        DataLoader for the task.
    """
    dataset = SuperGLUEDataset(
        task=task,
        split=split,
        tokenizer=tokenizer,
        max_length=max_length,
        cache_dir=cache_dir,
    )
    shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )


def get_task_eval_fn(
    task: str,
    tokenizer,
    cache_dir: Optional[str] = None,
    device: str = "cuda",
):
    """Return an evaluation function for a SuperGLUE task.

    The returned function takes a model and returns accuracy.
    """
    template = TASK_TEMPLATES[task]

    def eval_fn(model: torch.nn.Module) -> float:
        model.eval()
        val_split = "validation"
        raw_data = load_dataset(
            "super_glue", task, split=val_split, cache_dir=cache_dir
        )

        correct = 0
        total = 0

        for example in raw_data:
            # Format prompt
            dataset_obj = SuperGLUEDataset.__new__(SuperGLUEDataset)
            dataset_obj.task = task
            dataset_obj.template = template
            text, true_label = dataset_obj._format_example(example)

            # Score each candidate label
            scores = []
            for label_text in template["labels"]:
                full_text = text + " " + label_text
                inputs = tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256,
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs, labels=inputs["input_ids"])
                scores.append(-outputs.loss.item())

            pred = max(range(len(scores)), key=lambda i: scores[i])
            if pred == true_label:
                correct += 1
            total += 1

        return correct / max(total, 1)

    return eval_fn
