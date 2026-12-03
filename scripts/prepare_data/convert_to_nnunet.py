#!/usr/bin/env python3
"""Convert one single-channel CT/CTA dataset to nnU-Net v2 format."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from anatograph_nnunet.utils.datasets import dataset_spec, sanitize_case_id


def strip_nii(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("aortaseg24", "avt", "imagetbad", "btcv"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--test-images", type=Path)
    parser.add_argument("--test-labels", type=Path, help="Optional held-out labels copied to labelsTs")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("copy", "symlink"), default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def transfer(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if mode == "copy":
        shutil.copy2(source, destination)
    else:
        os.symlink(source.resolve(), destination)


def find_label(labels: Path, case_id: str) -> Path:
    candidates = [labels / f"{case_id}.nii.gz", labels / f"{case_id}.nii"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No label found for {case_id} in {labels}")


def image_files(folder: Path):
    return sorted(path for path in folder.glob("*.nii*") if path.is_file())


def main() -> None:
    args = parse_args()
    spec = dataset_spec(args.dataset)
    output_root = args.output_root or Path(os.environ.get("nnUNet_raw", "datasets/nnUNet_raw"))
    target = output_root / spec["name"]
    if args.test_labels and not args.test_images:
        raise ValueError("--test-labels requires --test-images")
    if target.exists() and any(target.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Target is not empty: {target}; pass --overwrite to rebuild")
    if target.exists() and args.overwrite:
        shutil.rmtree(target)
    for directory in (target / "imagesTr", target / "labelsTr", target / "imagesTs", target / "labelsTs"):
        directory.mkdir(parents=True, exist_ok=True)

    training = image_files(args.images)
    converted = 0
    seen_training_ids = set()
    for image in training:
        original_id = strip_nii(image)
        case_id = sanitize_case_id(original_id)
        if case_id in seen_training_ids:
            raise ValueError(f"Two training images map to the same sanitized case ID: {case_id}")
        seen_training_ids.add(case_id)
        label_id = original_id[:-5] if original_id.endswith("_0000") else original_id
        label = find_label(args.labels, label_id)
        transfer(image, target / "imagesTr" / f"{case_id}_0000.nii.gz", args.mode)
        transfer(label, target / "labelsTr" / f"{case_id}.nii.gz", args.mode)
        converted += 1

    tests = image_files(args.test_images) if args.test_images else []
    seen_test_ids = set()
    converted_test_labels = 0
    for image in tests:
        original_id = strip_nii(image)
        case_id = sanitize_case_id(original_id)
        if case_id in seen_test_ids:
            raise ValueError(f"Two test images map to the same sanitized case ID: {case_id}")
        seen_test_ids.add(case_id)
        transfer(image, target / "imagesTs" / f"{case_id}_0000.nii.gz", args.mode)
        if args.test_labels:
            label_id = original_id[:-5] if original_id.endswith("_0000") else original_id
            label = find_label(args.test_labels, label_id)
            transfer(label, target / "labelsTs" / f"{case_id}.nii.gz", args.mode)
            converted_test_labels += 1

    dataset_json = {
        "channel_names": {"0": spec["channel"]},
        "labels": dict(spec["labels"]),
        "numTraining": converted,
        "file_ending": ".nii.gz",
    }
    (target / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
    print(
        f"Created {target} with {converted} training cases, {len(tests)} test images, "
        f"and {converted_test_labels} test labels"
    )


if __name__ == "__main__":
    main()
