"""Conservative, validation-selectable morphology for segmentation predictions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class PostprocessingConfig:
    """A deterministic hard-segmentation post-processing rule.

    Component thresholds are applied independently to each foreground label.
    Hole filling only claims background voxels, so one predicted class can never
    overwrite another predicted class.
    """

    name: str
    min_component_volume_mm3: float = 0.0
    min_component_fraction: float = 0.0
    keep_largest_component: bool = False
    max_hole_volume_mm3: float = 0.0
    closing_radius_mm: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> PostprocessingConfig:
        return cls(
            name=str(values["name"]),
            min_component_volume_mm3=float(values.get("min_component_volume_mm3", 0.0)),
            min_component_fraction=float(values.get("min_component_fraction", 0.0)),
            keep_largest_component=bool(values.get("keep_largest_component", False)),
            max_hole_volume_mm3=float(values.get("max_hole_volume_mm3", 0.0)),
            closing_radius_mm=float(values.get("closing_radius_mm", 0.0)),
        )


def default_candidates(label_count: int) -> list[PostprocessingConfig]:
    """Return a deliberately small candidate set for OOF selection."""

    candidates = [
        PostprocessingConfig("none"),
        PostprocessingConfig("islands_10mm3", min_component_volume_mm3=10.0),
        PostprocessingConfig("islands_50mm3", min_component_volume_mm3=50.0),
        PostprocessingConfig("islands_100mm3", min_component_volume_mm3=100.0),
        PostprocessingConfig("islands_rel_0p001", min_component_fraction=0.001),
        PostprocessingConfig("islands_rel_0p005", min_component_fraction=0.005),
        PostprocessingConfig("largest_per_label", keep_largest_component=True),
        PostprocessingConfig("fill_holes_10mm3", max_hole_volume_mm3=10.0),
        PostprocessingConfig(
            "islands_rel_0p001_fill_10mm3",
            min_component_fraction=0.001,
            max_hole_volume_mm3=10.0,
        ),
    ]
    if label_count == 1:
        candidates.extend(
            [
                PostprocessingConfig("closing_1mm", closing_radius_mm=1.0),
                PostprocessingConfig(
                    "islands_rel_0p001_closing_1mm",
                    min_component_fraction=0.001,
                    closing_radius_mm=1.0,
                ),
            ]
        )
    return candidates


def _connectivity(ndim: int) -> np.ndarray:
    return ndimage.generate_binary_structure(ndim, ndim)


def _filter_components(
    mask: np.ndarray,
    voxel_volume_mm3: float,
    minimum_volume_mm3: float,
    minimum_fraction: float,
    keep_largest: bool,
) -> np.ndarray:
    components, count = ndimage.label(mask, structure=_connectivity(mask.ndim))
    if count <= 1:
        return mask.astype(bool, copy=True)
    sizes = np.bincount(components.ravel())[1:]
    largest_size = int(sizes.max())
    if keep_largest:
        keep = np.array([int(np.argmax(sizes)) + 1], dtype=int)
    else:
        minimum_voxels = max(
            minimum_volume_mm3 / max(voxel_volume_mm3, np.finfo(float).eps),
            minimum_fraction * largest_size,
        )
        keep = np.flatnonzero(sizes >= minimum_voxels) + 1
    return np.isin(components, keep)


def _fill_small_holes(
    mask: np.ndarray,
    available_background: np.ndarray,
    voxel_volume_mm3: float,
    maximum_volume_mm3: float,
) -> np.ndarray:
    if maximum_volume_mm3 <= 0 or not mask.any():
        return mask.astype(bool, copy=True)
    holes = ndimage.binary_fill_holes(mask) & ~mask & available_background
    components, count = ndimage.label(holes, structure=_connectivity(mask.ndim))
    if count == 0:
        return mask.astype(bool, copy=True)
    sizes = np.bincount(components.ravel())[1:]
    maximum_voxels = maximum_volume_mm3 / max(voxel_volume_mm3, np.finfo(float).eps)
    keep = np.flatnonzero(sizes <= maximum_voxels) + 1
    return mask | np.isin(components, keep)


def _ellipsoid(radius_mm: float, spacing: Sequence[float]) -> np.ndarray:
    radii = [max(1, int(np.ceil(radius_mm / value))) for value in spacing]
    coordinates = np.ogrid[tuple(slice(-radius, radius + 1) for radius in radii)]
    distance = sum((axis * spacing[index] / radius_mm) ** 2 for index, axis in enumerate(coordinates))
    return np.asarray(distance <= 1.0, dtype=bool)


def postprocess_segmentation(
    segmentation: np.ndarray,
    spacing: Iterable[float],
    labels: Iterable[int],
    config: PostprocessingConfig,
) -> np.ndarray:
    """Apply a rule without using the image or reference segmentation."""

    spacing_tuple = tuple(float(value) for value in spacing)
    if len(spacing_tuple) != segmentation.ndim:
        raise ValueError(f"Expected {segmentation.ndim} spacing values, received {len(spacing_tuple)}")
    output = np.asarray(segmentation).copy()
    voxel_volume_mm3 = float(np.prod(spacing_tuple))
    label_values = tuple(int(value) for value in labels)

    for label in label_values:
        mask = output == label
        if not mask.any():
            continue
        filtered = _filter_components(
            mask,
            voxel_volume_mm3,
            config.min_component_volume_mm3,
            config.min_component_fraction,
            config.keep_largest_component,
        )
        output[mask & ~filtered] = 0

    for label in label_values:
        mask = output == label
        filled = _fill_small_holes(
            mask,
            output == 0,
            voxel_volume_mm3,
            config.max_hole_volume_mm3,
        )
        output[filled & (output == 0)] = label

    if config.closing_radius_mm > 0:
        if len(label_values) != 1:
            raise ValueError("Morphological closing is only supported for binary segmentations")
        label = label_values[0]
        mask = output == label
        structure = _ellipsoid(config.closing_radius_mm, spacing_tuple)
        closed = ndimage.binary_closing(mask, structure=structure)
        output[closed] = label

    return output


def primary_dice(prediction: np.ndarray, target: np.ndarray, labels: Iterable[int]) -> float:
    """Macro Dice aligned with foreground-label evaluation.

    Labels absent from both arrays are excluded. A false-positive absent label is
    retained with Dice zero.
    """

    scores = []
    for label in labels:
        predicted = prediction == int(label)
        expected = target == int(label)
        if not expected.any() and not predicted.any():
            continue
        denominator = predicted.sum() + expected.sum()
        score = 0.0 if denominator == 0 else 2.0 * np.logical_and(predicted, expected).sum() / denominator
        scores.append(float(score))
    return float(np.mean(scores)) if scores else 1.0


def select_candidate(
    scores: Mapping[str, Mapping[str, float]],
    case_ids: Iterable[str],
    *,
    baseline_name: str = "none",
    minimum_mean_gain: float = 0.0005,
    maximum_case_drop: float = 0.02,
    maximum_drop_fraction: float = 0.10,
) -> str:
    """Select a candidate with mean-gain and individual-case safety guards."""

    selected_cases = tuple(case_ids)
    if not selected_cases:
        raise ValueError("At least one case is required for candidate selection")
    baseline = np.asarray([scores[baseline_name][case_id] for case_id in selected_cases], dtype=float)
    baseline_mean = float(baseline.mean())
    eligible = []
    for name, candidate_scores in scores.items():
        values = np.asarray([candidate_scores[case_id] for case_id in selected_cases], dtype=float)
        deltas = values - baseline
        severe_drop_fraction = float(np.mean(deltas < -maximum_case_drop))
        mean_score = float(values.mean())
        if name == baseline_name or (
            mean_score >= baseline_mean + minimum_mean_gain and severe_drop_fraction <= maximum_drop_fraction
        ):
            eligible.append((mean_score, -severe_drop_fraction, name))
    return max(eligible)[2]
