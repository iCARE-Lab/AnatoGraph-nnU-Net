#!/usr/bin/env python3
"""Install a locked splits_final.json into an nnU-Net preprocessed dataset."""

import argparse
import json
import os
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument(
        "--preprocessed-root",
        type=Path,
        default=Path(os.environ.get("nnUNet_preprocessed", "datasets/nnUNet_preprocessed")),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    if not isinstance(splits, list) or not all(set(item) == {"train", "val"} for item in splits):
        raise ValueError("Split file must be a list of objects with exactly train and val keys")
    destination = args.preprocessed_root / args.dataset_name / "splits_final.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"Split file already exists: {destination}")
    shutil.copy2(args.splits, destination)
    print(f"Installed {len(splits)} folds at {destination}")


if __name__ == "__main__":
    main()
