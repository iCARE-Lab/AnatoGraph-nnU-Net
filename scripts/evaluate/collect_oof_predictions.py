#!/usr/bin/env python3
"""Collect five fold-specific validation predictions without case leakage."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path)
    source.add_argument("--runs-root", type=Path)
    parser.add_argument(
        "--run-template",
        help="Run directory template used with --runs-root, for example e10_btcv_3d_fullres_fold{fold}_seed2026",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-folder", default="validation")
    parser.add_argument("--mode", choices=("copy", "symlink"), default="symlink")
    return parser.parse_args()


def validation_source(args: argparse.Namespace, fold: int) -> Path:
    if args.model_dir is not None:
        return args.model_dir / f"fold_{fold}" / args.validation_folder
    if not args.run_template:
        raise ValueError("--run-template is required with --runs-root")
    run_dir = args.runs_root / args.run_template.format(fold=fold)
    matches = list(run_dir.rglob(f"fold_{fold}/{args.validation_folder}"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one fold-{fold} validation directory under {run_dir}, found {len(matches)}")
    return matches[0]


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    seen = set()
    for fold in range(5):
        source_dir = validation_source(args, fold)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Missing validation folder: {source_dir}")
        for source in sorted(source_dir.glob("*.nii.gz")):
            if source.name in seen:
                raise RuntimeError(f"Case appears in more than one validation fold: {source.name}")
            seen.add(source.name)
            destination = args.output / source.name
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {destination}")
            if args.mode == "copy":
                shutil.copy2(source, destination)
            else:
                os.symlink(source.resolve(), destination)
            records.append({"file": source.name, "fold": fold, "source": str(source)})
    if not records:
        raise RuntimeError("No validation predictions were found")
    (args.output / "oof_manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Collected {len(records)} unique out-of-fold predictions in {args.output}")


if __name__ == "__main__":
    main()
