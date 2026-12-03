#!/usr/bin/env python3
"""Build Dataset505 with disjoint observed labels for heterogeneous pretraining."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from anatograph_nnunet.utils.datasets import DATASET_SPECS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nnunet-raw", type=Path, default=Path(os.environ.get("nnUNet_raw", "datasets/nnUNet_raw")))
    parser.add_argument("--output-name", default="Dataset505_AnatoGraphJoint")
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


def main() -> None:
    args = parse_args()
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("nibabel and numpy are required. Run scripts/setup_env.sh first.") from exc

    output = args.nnunet_raw / args.output_name
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Joint dataset exists: {output}; pass --overwrite to rebuild")
    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    images_target = output / "imagesTr"
    labels_target = output / "labelsTr"
    images_target.mkdir(parents=True, exist_ok=True)
    labels_target.mkdir(parents=True, exist_ok=True)

    joint_labels = {"background": 0}
    offset = 0
    mapping_manifest = {}
    count = 0
    for dataset_key, spec in DATASET_SPECS.items():
        source = args.nnunet_raw / spec["name"]
        dataset_json_path = source / "dataset.json"
        if not dataset_json_path.is_file():
            raise FileNotFoundError(f"Missing converted source dataset: {dataset_json_path}")
        dataset_json = json.loads(dataset_json_path.read_text(encoding="utf-8"))
        foreground = sorted((int(value), name) for name, value in dataset_json["labels"].items() if int(value) != 0)
        value_map = {0: 0}
        for old_value, name in foreground:
            offset += 1
            value_map[old_value] = offset
            joint_labels[f"{dataset_key}__{name}"] = offset
        mapping_manifest[dataset_key] = value_map

        for image in sorted((source / "imagesTr").glob("*_0000.nii.gz")):
            case_id = image.name[:-12]
            joint_id = f"{dataset_key}_{case_id}"
            label = source / "labelsTr" / f"{case_id}.nii.gz"
            if not label.is_file():
                raise FileNotFoundError(label)
            transfer(image, images_target / f"{joint_id}_0000.nii.gz", args.mode)
            label_image = nib.load(str(label))
            original = np.asanyarray(label_image.dataobj)
            remapped = np.zeros(original.shape, dtype=np.uint8)
            for old_value, new_value in value_map.items():
                remapped[original == old_value] = new_value
            unknown = set(int(v) for v in np.unique(original)) - set(value_map)
            if unknown:
                raise ValueError(f"Unexpected labels {sorted(unknown)} in {label}")
            header = label_image.header.copy()
            header.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(remapped, label_image.affine, header), labels_target / f"{joint_id}.nii.gz")
            count += 1

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": joint_labels,
        "numTraining": count,
        "file_ending": ".nii.gz",
    }
    (output / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
    (output / "joint_label_mapping.json").write_text(
        json.dumps(mapping_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Created {output} with {count} cases and {offset} disjoint foreground labels")


if __name__ == "__main__":
    main()
