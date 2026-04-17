"""Dataset download CLI.

Usage:
    python -m hqmft_data.download --dataset wikitext2 --output_dir ./data
    python -m hqmft_data.download --dataset c4 --output_dir ./data
    python -m hqmft_data.download --dataset superglue --tasks rte boolq --output_dir ./data
    python -m hqmft_data.download --dataset arc --output_dir ./data
    python -m hqmft_data.download --dataset all --output_dir ./data
"""

import argparse
import os


def download_wikitext2(output_dir: str) -> None:
    """Download WikiText-2 dataset via HuggingFace datasets."""
    from datasets import load_dataset

    print("Downloading WikiText-2...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", cache_dir=output_dir)
    print(f"  WikiText-2 downloaded. Splits: {list(ds.keys())}")
    print(f"  Train size: {len(ds['train'])}, Test size: {len(ds['test'])}")


def download_c4(output_dir: str) -> None:
    """Download C4 dataset (validation split only for calibration)."""
    from datasets import load_dataset

    print("Downloading C4 (validation split)...")
    ds = load_dataset(
        "allenai/c4",
        "en",
        split="validation",
        streaming=False,
        cache_dir=output_dir,
    )
    print(f"  C4 validation downloaded. Size: {len(ds)}")


def download_superglue(output_dir: str, tasks: list = None) -> None:
    """Download SuperGLUE tasks."""
    from datasets import load_dataset

    all_tasks = ["rte", "boolq", "wic", "copa", "cb", "wsc"]
    if tasks is None:
        tasks = all_tasks

    for task in tasks:
        print(f"Downloading SuperGLUE/{task}...")
        ds = load_dataset("super_glue", task, cache_dir=output_dir)
        print(f"  {task} downloaded. Splits: {list(ds.keys())}")
        for split_name, split_ds in ds.items():
            print(f"    {split_name}: {len(split_ds)} examples")


def download_arc(output_dir: str) -> None:
    """Download ARC (AI2 Reasoning Challenge) dataset."""
    from datasets import load_dataset

    for subset in ["ARC-Easy", "ARC-Challenge"]:
        print(f"Downloading ARC/{subset}...")
        ds = load_dataset("allenai/ai2_arc", subset, cache_dir=output_dir)
        print(f"  {subset} downloaded. Splits: {list(ds.keys())}")


def download_all(output_dir: str) -> None:
    """Download all datasets used in HQMFT experiments."""
    download_wikitext2(output_dir)
    download_c4(output_dir)
    download_superglue(output_dir)
    download_arc(output_dir)
    print("\nAll datasets downloaded successfully.")


def main():
    parser = argparse.ArgumentParser(description="Download HQMFT datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["wikitext2", "c4", "superglue", "arc", "all"],
        help="Dataset to download",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data",
        help="Directory to save datasets",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="SuperGLUE tasks to download (default: all)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset == "wikitext2":
        download_wikitext2(args.output_dir)
    elif args.dataset == "c4":
        download_c4(args.output_dir)
    elif args.dataset == "superglue":
        download_superglue(args.output_dir, args.tasks)
    elif args.dataset == "arc":
        download_arc(args.output_dir)
    elif args.dataset == "all":
        download_all(args.output_dir)


if __name__ == "__main__":
    main()
