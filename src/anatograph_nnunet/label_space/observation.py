"""Dataset observation operators for the universal factor vocabulary."""

from __future__ import annotations

from typing import Dict, List, Tuple

from anatograph_nnunet.utils.config import load_yaml, project_root
from anatograph_nnunet.utils.datasets import DATASET_SPECS


FACTOR_NAMES = ("structure", "region", "compartment")


def factor_vocabulary() -> Dict[str, List[str]]:
    schema = load_yaml(project_root() / "configs/labels/universal_label_factors.yaml")
    return {name: list(schema["factors"][name]) for name in FACTOR_NAMES}


def _dataset_mappings(dataset_key: str) -> List[dict]:
    path = project_root() / f"configs/labels/{dataset_key}_projection.yaml"
    document = load_yaml(path)
    mappings = sorted(document["mappings"], key=lambda item: int(item["label"]))
    observed = [int(item["label"]) for item in mappings]
    if observed != list(range(len(mappings))):
        raise ValueError(f"Projection labels in {path} must be contiguous from zero; got {observed}")
    return mappings


def observation_indices(dataset_key: str, num_classes: int) -> Tuple[Dict[str, List[str]], Dict[str, List[int]]]:
    """Return the factor vocabulary and one category index per output class."""

    vocabulary = factor_vocabulary()
    if dataset_key == "joint":
        mappings = [_dataset_mappings("aortaseg24")[0]]
        for key in DATASET_SPECS:
            mappings.extend(_dataset_mappings(key)[1:])
    else:
        mappings = _dataset_mappings(dataset_key)
    if len(mappings) != num_classes:
        raise ValueError(
            f"{dataset_key} observation operator defines {len(mappings)} classes, but nnU-Net requested {num_classes}"
        )
    indices = {}
    for factor in FACTOR_NAMES:
        lookup = {name: index for index, name in enumerate(vocabulary[factor])}
        missing = sorted({str(item[factor]) for item in mappings} - set(lookup))
        if missing:
            raise ValueError(f"Unknown {factor} factors in {dataset_key}: {missing}")
        indices[factor] = [lookup[str(item[factor])] for item in mappings]
    return vocabulary, indices
