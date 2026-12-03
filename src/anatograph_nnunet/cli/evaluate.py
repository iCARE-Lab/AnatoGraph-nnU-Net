"""Evaluate prediction NIfTI files against reference masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def strip_nii(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surface-tolerance-mm", type=float, default=1.0)
    parser.add_argument("--skip-cldice", action="store_true")
    parser.add_argument("--failure-policy", choices=("error", "record"), default="error")
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    try:
        import nibabel as nib
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Evaluation dependencies are missing. Run scripts/setup_env.sh first.") from exc
    from anatograph_nnunet.evaluation.metrics import evaluate_case

    metadata = json.loads(args.dataset_json.read_text(encoding="utf-8"))
    labels = sorted(int(value) for value in metadata["labels"].values() if int(value) != 0)
    prediction_files = {strip_nii(path): path for path in args.predictions.glob("*.nii*")}
    reference_files = {strip_nii(path): path for path in args.references.glob("*.nii*")}
    rows = []
    failures = []
    for case_id in sorted(set(reference_files) | set(prediction_files)):
        prediction_path = prediction_files.get(case_id)
        reference_path = reference_files.get(case_id)
        if prediction_path is None:
            failures.append({"case_id": case_id, "reason": "missing_prediction"})
            continue
        if reference_path is None:
            failures.append({"case_id": case_id, "reason": "missing_reference"})
            continue
        prediction_image = nib.load(str(prediction_path))
        reference_image = nib.load(str(reference_path))
        prediction = np.asanyarray(prediction_image.dataobj)
        reference = np.asanyarray(reference_image.dataobj)
        if prediction.shape != reference.shape:
            failures.append({"case_id": case_id, "reason": "shape_mismatch"})
            continue
        if not np.allclose(prediction_image.affine, reference_image.affine, atol=1e-4):
            failures.append({"case_id": case_id, "reason": "affine_mismatch"})
            continue
        spacing = reference_image.header.get_zooms()[:3]
        metrics = evaluate_case(
            prediction,
            reference,
            labels,
            spacing,
            tolerance_mm=args.surface_tolerance_mm,
            include_cldice=not args.skip_cldice,
        )
        rows.append({"case_id": case_id, **metrics})

    if failures and args.failure_policy == "error":
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"Evaluation stopped because {len(failures)} prediction/reference failures were found")
    if not rows:
        raise RuntimeError("No matching predictions and references were evaluated")
    args.output.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows).sort_values("case_id")
    dataframe.to_csv(args.output / "casewise_metrics.csv", index=False)
    metric_columns = [column for column in dataframe.columns if column != "case_id"]
    summary_rows = []
    for column in metric_columns:
        values = pd.to_numeric(dataframe[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        summary_rows.append(
            {
                "metric": column,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "median": float(values.median()),
                "min": float(values.min()),
                "max": float(values.max()),
                "n": int(values.notna().sum()),
            }
        )
    pd.DataFrame(summary_rows).to_csv(args.output / "metric_summary.csv", index=False)
    classwise = []
    label_names = {int(value): name for name, value in metadata["labels"].items() if int(value) != 0}
    for label in labels:
        record = {"label": label, "name": label_names[label]}
        for metric in ("dsc", "hd95_mm", "nsd", "cldice", "components"):
            column = f"label_{label}_{metric}"
            if column in dataframe:
                values = pd.to_numeric(dataframe[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
                record[f"{metric}_mean"] = float(values.mean())
                record[f"{metric}_median"] = float(values.median())
                record[f"{metric}_n"] = int(values.notna().sum())
        classwise.append(record)
    pd.DataFrame(classwise).to_csv(args.output / "classwise_summary.csv", index=False)
    overall = {
        "cases_evaluated": len(rows),
        "failures": failures,
        "labels": labels,
        "surface_tolerance_mm": args.surface_tolerance_mm,
        "failure_policy": args.failure_policy,
    }
    (args.output / "overall_summary.json").write_text(json.dumps(overall, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2))


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
