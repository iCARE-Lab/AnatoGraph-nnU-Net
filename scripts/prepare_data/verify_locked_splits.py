"""Verify the original development folds against converted datasets."""

import json
import os
from pathlib import Path

root = Path(os.environ.get("nnUNet_raw", "datasets/nnUNet_raw"))
splits = Path(__file__).resolve().parents[2] / "datasets/splits"

datasets = {
    "aortaseg24": "Dataset501_AortaSeg24",
    "avt": "Dataset502_SEGA_AVT",
    "imagetbad": "Dataset503_ImageTBAD",
    "btcv": "Dataset504_BTCV",
    "joint": "Dataset505_AnatoGraphJoint",
}

counts = {
    "aortaseg24": 80,
    "avt": 45,
    "imagetbad": 80,
    "btcv": 24,
    "joint": 229,
}

locked = {}

for key, name in datasets.items():
    folder = root / name
    cases = {p.name[:-12] for p in
             (folder / "imagesTr").glob("*_0000.nii.gz")}
    labels = {p.name[:-7] for p in
              (folder / "labelsTr").glob("*.nii.gz")}
    heldout = {p.name[:-12] for p in
               (folder / "imagesTs").glob("*_0000.nii.gz")}

    assert cases == labels, f"{key}: image/label mismatch"
    assert len(cases) == counts[key], f"{key}: incorrect case count"
    assert not cases & heldout, f"{key}: held-out overlap"

    folds = json.loads((splits / f"{key}_5fold.json").read_text())
    assert len(folds) == 5

    seen = set()

    for i, fold in enumerate(folds):
        train, val = set(fold["train"]), set(fold["val"])

        assert len(train) == len(fold["train"])
        assert len(val) == len(fold["val"])
        assert not train & val, f"{key}: fold {i} overlap"
        assert train | val == cases, f"{key}: case mismatch"
        assert not seen & val, f"{key}: repeated validation"

        seen.update(val)

    assert seen == cases
    locked[key] = folds
    print(f"{name}: PASS ({len(cases)} development cases)")

for i in range(5):
    for partition in ("train", "val"):
        expected = {
            f"{key}_{case}"
            for key in datasets if key != "joint"
            for case in locked[key][i][partition]
        }
        assert expected == set(locked["joint"][i][partition])

print("All locked folds and joint partitions verified.")
