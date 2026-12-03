"""Casewise overlap, surface, centerline, and topology metrics."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy import ndimage


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    denominator = prediction.sum() + target.sum()
    return 1.0 if denominator == 0 else float(2.0 * np.logical_and(prediction, target).sum() / denominator)


def _surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return np.logical_xor(mask, ndimage.binary_erosion(mask, iterations=1, border_value=0))


def surface_distances(
    prediction: np.ndarray, target: np.ndarray, spacing: Iterable[float]
) -> Tuple[np.ndarray, np.ndarray]:
    prediction_surface = _surface(prediction.astype(bool))
    target_surface = _surface(target.astype(bool))
    if not prediction_surface.any() and not target_surface.any():
        return np.array([0.0]), np.array([0.0])
    if not prediction_surface.any() or not target_surface.any():
        return np.array([np.inf]), np.array([np.inf])
    target_distance = ndimage.distance_transform_edt(~target_surface, sampling=tuple(spacing))
    prediction_distance = ndimage.distance_transform_edt(~prediction_surface, sampling=tuple(spacing))
    return target_distance[prediction_surface], prediction_distance[target_surface]


def hd95(prediction: np.ndarray, target: np.ndarray, spacing: Iterable[float]) -> float:
    first, second = surface_distances(prediction, target, spacing)
    values = np.concatenate((first, second))
    return float(np.percentile(values, 95)) if np.isfinite(values).all() else float("inf")


def normalized_surface_dice(
    prediction: np.ndarray, target: np.ndarray, spacing: Iterable[float], tolerance_mm: float = 1.0
) -> float:
    first, second = surface_distances(prediction, target, spacing)
    if np.isinf(first).any() or np.isinf(second).any():
        return 0.0
    return float(((first <= tolerance_mm).sum() + (second <= tolerance_mm).sum()) / (len(first) + len(second)))


def centerline_dice(prediction: np.ndarray, target: np.ndarray) -> float:
    try:
        from skimage.morphology import skeletonize
    except ImportError as exc:
        raise RuntimeError("scikit-image is required for clDice") from exc
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    if not prediction.any() and not target.any():
        return 1.0
    pred_skeleton = skeletonize(prediction)
    target_skeleton = skeletonize(target)
    topology_precision = np.logical_and(pred_skeleton, target).sum() / max(1, pred_skeleton.sum())
    topology_sensitivity = np.logical_and(target_skeleton, prediction).sum() / max(1, target_skeleton.sum())
    denominator = topology_precision + topology_sensitivity
    return 0.0 if denominator == 0 else float(2 * topology_precision * topology_sensitivity / denominator)


def component_count(mask: np.ndarray) -> int:
    return int(ndimage.label(mask.astype(bool))[1])


def evaluate_case(
    prediction: np.ndarray,
    target: np.ndarray,
    labels: Iterable[int],
    spacing: Iterable[float],
    tolerance_mm: float = 1.0,
    include_cldice: bool = True,
) -> Dict[str, float]:
    results: Dict[str, float] = {}
    foreground_prediction = prediction > 0
    foreground_target = target > 0
    results["foreground_dsc"] = dice_score(foreground_prediction, foreground_target)
    results["foreground_hd95_mm"] = hd95(foreground_prediction, foreground_target, spacing)
    results["foreground_nsd"] = normalized_surface_dice(
        foreground_prediction, foreground_target, spacing, tolerance_mm
    )
    results["foreground_components"] = float(component_count(foreground_prediction))
    results["target_foreground_components"] = float(component_count(foreground_target))
    results["fragmentation_excess"] = float(
        max(0, component_count(foreground_prediction) - component_count(foreground_target))
    )
    target_volume = float(foreground_target.sum())
    results["foreground_volume_relative_error"] = (
        float(abs(float(foreground_prediction.sum()) - target_volume) / target_volume) if target_volume else 0.0
    )
    if include_cldice:
        results["foreground_cldice"] = centerline_dice(foreground_prediction, foreground_target)
    detected = []
    for label in labels:
        pred_mask = prediction == label
        target_mask = target == label
        prefix = f"label_{label}"
        results[f"{prefix}_dsc"] = dice_score(pred_mask, target_mask)
        results[f"{prefix}_hd95_mm"] = hd95(pred_mask, target_mask, spacing)
        results[f"{prefix}_nsd"] = normalized_surface_dice(pred_mask, target_mask, spacing, tolerance_mm)
        results[f"{prefix}_components"] = float(component_count(pred_mask))
        if target_mask.any():
            detected.append(float(np.logical_and(pred_mask, target_mask).any()))
        if include_cldice:
            results[f"{prefix}_cldice"] = centerline_dice(pred_mask, target_mask)
    results["class_detection_recall"] = float(np.mean(detected)) if detected else 1.0
    for metric in ("dsc", "hd95_mm", "nsd", "cldice", "components"):
        values = [value for key, value in results.items() if key.startswith("label_") and key.endswith(f"_{metric}")]
        finite = [value for value in values if np.isfinite(value)]
        results[f"macro_{metric}"] = float(np.mean(finite)) if finite else float("inf")
    return results
