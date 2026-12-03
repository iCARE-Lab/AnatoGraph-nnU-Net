#!/usr/bin/env python3
"""Apply one frozen post-processing rule to a prediction directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("nibabel and numpy are required; activate the project environment") from exc
    from anatograph_nnunet.evaluation.postprocessing import PostprocessingConfig, postprocess_segmentation

    metadata = json.loads(args.dataset_json.read_text(encoding="utf-8"))
    labels = sorted(int(value) for value in metadata["labels"].values() if int(value) != 0)
    config = PostprocessingConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    files = sorted(args.predictions.glob("*.nii*"))
    if not files:
        raise RuntimeError(f"No prediction files found in {args.predictions}")
    args.output.mkdir(parents=True, exist_ok=True)
    for path in files:
        image = nib.load(str(path))
        segmentation = np.asanyarray(image.dataobj)
        spacing = image.header.get_zooms()[: segmentation.ndim]
        processed = postprocess_segmentation(segmentation, spacing, labels, config)
        nib.save(
            nib.Nifti1Image(processed.astype(segmentation.dtype), image.affine, image.header),
            str(args.output / path.name),
        )
    print(f"Applied '{config.name}' to {len(files)} predictions in {args.output}")


if __name__ == "__main__":
    main()
