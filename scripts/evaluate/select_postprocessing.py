#!/usr/bin/env python3
"""Cross-fit conservative post-processing on out-of-fold predictions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def strip_nii(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--oof-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-mean-gain", type=float, default=0.0005)
    parser.add_argument("--maximum-case-drop", type=float, default=0.02)
    parser.add_argument("--maximum-drop-fraction", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("nibabel and numpy are required; activate the project environment") from exc
    from anatograph_nnunet.evaluation.postprocessing import (
        default_candidates,
        postprocess_segmentation,
        primary_dice,
        select_candidate,
    )

    metadata = json.loads(args.dataset_json.read_text(encoding="utf-8"))
    labels = sorted(int(value) for value in metadata["labels"].values() if int(value) != 0)
    candidates = default_candidates(len(labels))
    predictions = {strip_nii(path): path for path in args.predictions.glob("*.nii*")}
    references = {strip_nii(path): path for path in args.references.glob("*.nii*")}
    manifest = json.loads(args.oof_manifest.read_text(encoding="utf-8"))
    folds = {strip_nii(Path(record["file"])): int(record["fold"]) for record in manifest}
    case_ids = sorted(set(predictions) & set(references) & set(folds))
    if not case_ids:
        raise RuntimeError("No cases are shared by predictions, references, and the OOF manifest")
    missing = (set(folds) - set(predictions)) | (set(folds) - set(references))
    if missing:
        raise RuntimeError(f"Missing prediction/reference files for {len(missing)} manifest cases")

    scores = {candidate.name: {} for candidate in candidates}
    for index, case_id in enumerate(case_ids, start=1):
        prediction_image = nib.load(str(predictions[case_id]))
        reference_image = nib.load(str(references[case_id]))
        prediction = np.asanyarray(prediction_image.dataobj)
        reference = np.asanyarray(reference_image.dataobj)
        if prediction.shape != reference.shape:
            raise RuntimeError(f"Shape mismatch for {case_id}: {prediction.shape} != {reference.shape}")
        if not np.allclose(prediction_image.affine, reference_image.affine, atol=1e-4):
            raise RuntimeError(f"Affine mismatch for {case_id}")
        spacing = reference_image.header.get_zooms()[: prediction.ndim]
        for candidate in candidates:
            processed = postprocess_segmentation(prediction, spacing, labels, candidate)
            scores[candidate.name][case_id] = primary_dice(processed, reference, labels)
        print(f"Scored {index}/{len(case_ids)}: {case_id}")

    selection_options = {
        "minimum_mean_gain": args.minimum_mean_gain,
        "maximum_case_drop": args.maximum_case_drop,
        "maximum_drop_fraction": args.maximum_drop_fraction,
    }
    selected_by_fold = {}
    for fold in sorted(set(folds.values())):
        training_cases = [case_id for case_id in case_ids if folds[case_id] != fold]
        selected_by_fold[fold] = select_candidate(scores, training_cases, **selection_options)

    final_candidate_name = select_candidate(scores, case_ids, **selection_options)
    candidates_by_name = {candidate.name: candidate for candidate in candidates}
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_output = args.output / "predictions_crossfit"
    prediction_output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_id in case_ids:
        prediction_image = nib.load(str(predictions[case_id]))
        prediction = np.asanyarray(prediction_image.dataobj)
        spacing = prediction_image.header.get_zooms()[: prediction.ndim]
        selected_name = selected_by_fold[folds[case_id]]
        processed = postprocess_segmentation(prediction, spacing, labels, candidates_by_name[selected_name])
        nib.save(
            nib.Nifti1Image(processed.astype(prediction.dtype), prediction_image.affine, prediction_image.header),
            str(prediction_output / predictions[case_id].name),
        )
        rows.append(
            {
                "case_id": case_id,
                "fold": folds[case_id],
                "selected_candidate": selected_name,
                "baseline_dice": scores["none"][case_id],
                "crossfit_dice": scores[selected_name][case_id],
                "delta": scores[selected_name][case_id] - scores["none"][case_id],
            }
        )

    with (args.output / "casewise_selection.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "candidate_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "fold", *scores])
        for case_id in case_ids:
            writer.writerow([case_id, folds[case_id], *(scores[name][case_id] for name in scores)])

    baseline_mean = float(np.mean([row["baseline_dice"] for row in rows]))
    crossfit_mean = float(np.mean([row["crossfit_dice"] for row in rows]))
    report = {
        "selection_protocol": "leave-one-fold-out cross-fitting",
        "cases": len(case_ids),
        "labels": labels,
        "selection_options": selection_options,
        "selected_by_outer_fold": {str(key): value for key, value in selected_by_fold.items()},
        "baseline_primary_dice_mean": baseline_mean,
        "crossfit_primary_dice_mean": crossfit_mean,
        "crossfit_delta": crossfit_mean - baseline_mean,
        "final_development_selection": candidates_by_name[final_candidate_name].to_dict(),
        "candidate_definitions": [candidate.to_dict() for candidate in candidates],
        "warning": "Use final_development_selection only after this development analysis is frozen.",
    }
    (args.output / "selection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / "selected_postprocessing.json").write_text(
        json.dumps(candidates_by_name[final_candidate_name].to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
