#!/usr/bin/env python3
"""Normalize prediction headers after proving arrays are aligned in voxel index space."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def strip_nii(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-direct-dice", type=float, default=0.05)
    parser.add_argument("--minimum-flip-margin", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("nibabel and numpy are required; activate the project environment") from exc
    from anatograph_nnunet.evaluation.postprocessing import primary_dice

    metadata = json.loads(args.dataset_json.read_text(encoding="utf-8"))
    labels = sorted(int(value) for value in metadata["labels"].values() if int(value) != 0)
    predictions = {strip_nii(path): path for path in args.predictions.glob("*.nii*")}
    references = {strip_nii(path): path for path in args.references.glob("*.nii*")}
    if set(predictions) != set(references):
        missing_predictions = sorted(set(references) - set(predictions))
        missing_references = sorted(set(predictions) - set(references))
        raise RuntimeError(
            f"Prediction/reference case mismatch: missing predictions={missing_predictions}, "
            f"missing references={missing_references}"
        )
    if not predictions:
        raise RuntimeError("No prediction/reference files were found")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)

    records = []
    for case_id in sorted(predictions):
        prediction_image = nib.load(str(predictions[case_id]))
        reference_image = nib.load(str(references[case_id]))
        prediction = np.asanyarray(prediction_image.dataobj)
        reference = np.asanyarray(reference_image.dataobj)
        if prediction.shape != reference.shape:
            raise RuntimeError(f"Shape mismatch for {case_id}: {prediction.shape} != {reference.shape}")
        prediction_spacing = prediction_image.header.get_zooms()[: prediction.ndim]
        reference_spacing = reference_image.header.get_zooms()[: reference.ndim]
        if not np.allclose(prediction_spacing, reference_spacing, rtol=1e-5, atol=1e-5):
            raise RuntimeError(f"Voxel-spacing mismatch for {case_id}: {prediction_spacing} != {reference_spacing}")

        affine_matches = bool(np.allclose(prediction_image.affine, reference_image.affine, atol=1e-4))
        direct_score = primary_dice(prediction, reference, labels)
        flip_scores = [primary_dice(np.flip(prediction, axis=axis), reference, labels) for axis in range(prediction.ndim)]
        best_flip_score = max(flip_scores)
        if not affine_matches and (
            direct_score < args.minimum_direct_dice or direct_score < best_flip_score + args.minimum_flip_margin
        ):
            raise RuntimeError(
                f"Unsafe affine repair for {case_id}: direct Dice={direct_score:.6f}, "
                f"best single-axis flip Dice={best_flip_score:.6f}"
            )

        header = reference_image.header.copy()
        header.set_data_dtype(prediction.dtype)
        normalized = nib.Nifti1Image(prediction, reference_image.affine, header)
        normalized.set_qform(
            reference_image.get_qform(),
            code=int(reference_image.header["qform_code"]),
        )
        normalized.set_sform(
            reference_image.get_sform(),
            code=int(reference_image.header["sform_code"]),
        )
        nib.save(normalized, str(args.output / predictions[case_id].name))
        records.append(
            {
                "case_id": case_id,
                "affine_repaired": not affine_matches,
                "direct_dice": direct_score,
                "single_axis_flip_dice": flip_scores,
                "source_prediction": str(predictions[case_id]),
                "reference": str(references[case_id]),
            }
        )

    manifest = args.predictions / "oof_manifest.json"
    if manifest.is_file():
        shutil.copy2(manifest, args.output / manifest.name)
    report = {
        "cases": len(records),
        "affines_repaired": sum(record["affine_repaired"] for record in records),
        "minimum_direct_dice": args.minimum_direct_dice,
        "minimum_flip_margin": args.minimum_flip_margin,
        "records": records,
    }
    (args.output / "geometry_normalization.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Normalized {len(records)} predictions in {args.output}; "
        f"repaired {report['affines_repaired']} affine headers"
    )


if __name__ == "__main__":
    main()
