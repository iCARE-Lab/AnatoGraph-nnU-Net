#!/usr/bin/env python3
"""Audit NIfTI image/mask pairs and write case-level provenance and QC."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from anatograph_nnunet.utils.datasets import sanitize_case_id


def strip_nii(path: Path) -> str:
    name = path.name
    return name[:-7] if name.endswith(".nii.gz") else path.stem


def case_id_from_image(path: Path) -> str:
    return sanitize_case_id(strip_nii(path))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-glob", default="*.nii*")
    parser.add_argument("--label-glob", default="*.nii*")
    parser.add_argument("--expected-labels", default=None, help="Comma-separated integer labels")
    parser.add_argument("--metadata-csv", type=Path, help="Optional case-level CSV (for example AVT source/pathology)")
    parser.add_argument("--metadata-case-column", default="case_id")
    parser.add_argument("--allow-errors", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("nibabel and numpy are required. Run scripts/setup_env.sh first.") from exc

    args.output.mkdir(parents=True, exist_ok=True)
    image_files = sorted(args.images.glob(args.image_glob))
    label_files = {}
    label_id_collisions = set()
    for path in args.labels.glob(args.label_glob):
        key = sanitize_case_id(strip_nii(path))
        if key in label_files:
            label_id_collisions.add(key)
        label_files[key] = path
    expected = {int(value) for value in args.expected_labels.split(",")} if args.expected_labels else None
    metadata = {}
    if args.metadata_csv:
        with args.metadata_csv.open("r", newline="", encoding="utf-8") as handle:
            for metadata_row in csv.DictReader(handle):
                key = sanitize_case_id(metadata_row[args.metadata_case_column])
                metadata[key] = {
                    name: value for name, value in metadata_row.items() if name != args.metadata_case_column
                }

    rows = []
    errors = []
    seen_hashes = {}
    seen_case_ids = set()
    for image_path in image_files:
        case_id = case_id_from_image(image_path)
        label_path = label_files.get(case_id)
        row = {"case_id": case_id, "image": str(image_path), "label": str(label_path or ""), "status": "ok"}
        row.update(metadata.get(case_id, {}))
        case_errors = []
        if case_id in seen_case_ids:
            case_errors.append("duplicate_sanitized_case_id")
        seen_case_ids.add(case_id)
        if case_id in label_id_collisions:
            case_errors.append("duplicate_sanitized_label_id")
        if label_path is None:
            case_errors.append("missing_label")
        try:
            image = nib.load(str(image_path))
            row["image_shape"] = "x".join(str(v) for v in image.shape)
            row["spacing_mm"] = "x".join(f"{v:.6g}" for v in image.header.get_zooms()[:3])
            row["orientation"] = "".join(nib.aff2axcodes(image.affine))
            row["image_sha256"] = sha256(image_path)
            if row["image_sha256"] in seen_hashes:
                case_errors.append(f"duplicate_image_of:{seen_hashes[row['image_sha256']]}")
            else:
                seen_hashes[row["image_sha256"]] = case_id
            if label_path:
                label = nib.load(str(label_path))
                values = sorted(int(value) for value in np.unique(np.asanyarray(label.dataobj)))
                row["label_values"] = ";".join(str(v) for v in values)
                row["label_sha256"] = sha256(label_path)
                if image.shape != label.shape:
                    case_errors.append("shape_mismatch")
                if not np.allclose(image.affine, label.affine, atol=1e-4):
                    case_errors.append("affine_mismatch")
                if expected is not None and not set(values).issubset(expected):
                    case_errors.append(f"unexpected_labels:{sorted(set(values) - expected)}")
                label_array = np.asanyarray(label.dataobj)
                row["foreground_voxels"] = int((label_array > 0).sum())
                if row["foreground_voxels"] == 0:
                    case_errors.append("empty_foreground")
        except Exception as exc:  # audit must record corrupt files rather than disappear
            case_errors.append(f"read_error:{type(exc).__name__}:{exc}")
        if case_errors:
            row["status"] = "error"
            errors.append({"case_id": case_id, "errors": case_errors})
        row["errors"] = "|".join(case_errors)
        rows.append(row)

    unused_labels = sorted(set(label_files) - seen_case_ids)
    for case_id in unused_labels:
        errors.append({"case_id": case_id, "errors": ["label_without_image"]})

    fieldnames = sorted({key for row in rows for key in row}) if rows else ["case_id", "status", "errors"]
    with (args.output / "case_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    if not image_files:
        errors.append({"case_id": None, "errors": ["no_images_found"]})
    summary = {
        "images_found": len(image_files),
        "labels_found": len(label_files),
        "unmatched_labels": len(unused_labels),
        "cases_with_errors": len(errors),
        "errors": errors,
    }
    (args.output / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not errors or args.allow_errors else 2


def main() -> None:
    raise SystemExit(run(parse_args()))


if __name__ == "__main__":
    main()
