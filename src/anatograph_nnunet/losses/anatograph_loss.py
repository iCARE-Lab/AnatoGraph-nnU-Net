"""Auxiliary objective for FCLF, BMGC, and FTNR."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from anatograph_nnunet.topology.ops import signed_distance_proxy, soft_skeletonize
from anatograph_nnunet.utils.config import AnatoGraphSettings
from anatograph_nnunet.utils.datasets import DATASET_SPECS


def _target_labels(target: Tensor) -> Tensor:
    if target.ndim == 5 and target.shape[1] == 1:
        return target[:, 0].long()
    if target.ndim == 4:
        return target.long()
    if target.ndim == 5 and target.shape[1] > 1:
        return target.argmax(1).long()
    raise ValueError(f"Unsupported target shape: {tuple(target.shape)}")


def dice_ce_loss(logits: Tensor, target: Tensor, mask: Tensor = None) -> Tensor:
    labels = _target_labels(target)
    ce = F.cross_entropy(logits, labels, reduction="none")
    if mask is not None:
        voxel_mask = mask[:, 0].to(ce.dtype)
        ce = (ce * voxel_mask).sum() / voxel_mask.sum().clamp_min(1.0)
    else:
        ce = ce.mean()

    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(labels.clamp_min(0), num_classes=logits.shape[1]).movedim(-1, 1).to(probabilities.dtype)
    if mask is not None:
        probabilities = probabilities * mask
        one_hot = one_hot * mask
    axes = tuple(range(2, logits.ndim))
    intersection = (probabilities * one_hot).sum(axes)
    denominator = probabilities.sum(axes) + one_hot.sum(axes)
    dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
    foreground_dice = dice[:, 1:] if dice.shape[1] > 1 else dice
    return ce + (1.0 - foreground_dice.mean())


def _neighbor_transition_masks(labels: Tensor) -> Tuple[Tensor, Tensor]:
    """Return foreground/background boundaries and foreground class transitions."""

    boundary = torch.zeros_like(labels, dtype=torch.bool)
    transition = torch.zeros_like(labels, dtype=torch.bool)
    for axis in range(1, labels.ndim):
        leading = [slice(None)] * labels.ndim
        trailing = [slice(None)] * labels.ndim
        leading[axis] = slice(0, -1)
        trailing[axis] = slice(1, None)
        first = labels[tuple(leading)]
        second = labels[tuple(trailing)]
        different = first != second
        foreground_boundary = different & ((first == 0) | (second == 0))
        class_transition = different & (first > 0) & (second > 0)
        boundary[tuple(leading)] |= foreground_boundary
        boundary[tuple(trailing)] |= foreground_boundary
        transition[tuple(leading)] |= class_transition
        transition[tuple(trailing)] |= class_transition
    return boundary, transition


def class_aware_refinement_loss(
    final_logits: Tensor,
    base_logits: Tensor,
    target: Tensor,
    confidence_threshold: float,
) -> Tuple[Tensor, Tensor]:
    """Concentrate supervision on E10 errors/transitions and protect correct voxels."""

    labels = _target_labels(target)
    boundary, transition = _neighbor_transition_masks(labels)
    with torch.no_grad():
        base_probabilities = torch.softmax(base_logits.float(), dim=1).to(final_logits.dtype)
        base_confidence, base_prediction = base_probabilities.max(1)
        base_error = base_prediction != labels

    ce = F.cross_entropy(final_logits, labels, reduction="none")
    weights = (
        1.0
        + 2.0 * boundary.to(ce.dtype)
        + 3.0 * transition.to(ce.dtype)
        + 1.0 * base_error.to(ce.dtype)
    )
    correction_loss = (ce * weights).sum() / weights.sum().clamp_min(1.0)

    protected = (
        (~base_error)
        & (base_confidence >= float(confidence_threshold))
        & (~boundary)
        & (~transition)
    )
    final_log_probabilities = F.log_softmax(final_logits.float(), dim=1)
    base_float = base_probabilities.float().clamp_min(1e-6)
    divergence = (base_float * (base_float.log() - final_log_probabilities)).sum(1)
    protected_float = protected.to(divergence.dtype)
    identity_loss = (divergence * protected_float).sum() / protected_float.sum().clamp_min(1.0)
    return correction_loss, identity_loss


def joint_class_indices() -> Dict[str, Tuple[int, ...]]:
    """Classes visible to each Dataset505 source, including shared background."""

    result = {}
    offset = 1
    for dataset, spec in DATASET_SPECS.items():
        count = len(spec["labels"]) - 1
        result[dataset] = (0, *range(offset, offset + count))
        offset += count
    return result


def source_from_case_key(case_key: str) -> str:
    for dataset in DATASET_SPECS:
        if str(case_key).startswith(f"{dataset}_"):
            return dataset
    raise ValueError(f"Dataset505 case key has no recognized source prefix: {case_key}")


def partial_joint_loss(logits: Tensor, target: Tensor, case_keys: Sequence[str], mask: Tensor = None) -> Tensor:
    """Exclude unobserved source taxonomies from Dataset505 normalization."""

    if logits.shape[0] != len(case_keys):
        raise ValueError(f"Batch has {logits.shape[0]} predictions but {len(case_keys)} case keys")
    available = joint_class_indices()
    losses = []
    labels = _target_labels(target)
    for batch_index, case_key in enumerate(case_keys):
        source = source_from_case_key(str(case_key))
        global_indices = available[source]
        selected = logits[batch_index : batch_index + 1, list(global_indices)]
        global_target = labels[batch_index : batch_index + 1]
        unknown = set(int(value) for value in torch.unique(global_target).detach().cpu().tolist()) - set(global_indices)
        if unknown:
            raise ValueError(
                f"Case {case_key} contains labels outside the {source} observation space: {sorted(unknown)}"
            )
        local_target = torch.zeros_like(global_target)
        for local_label, global_label in enumerate(global_indices[1:], start=1):
            local_target[global_target == global_label] = local_label
        local_mask = mask[batch_index : batch_index + 1] if mask is not None else None
        losses.append(dice_ce_loss(selected, local_target, local_mask))
    return torch.stack(losses).mean()


def partial_joint_deep_supervision_loss(outputs, targets, case_keys: Sequence[str], is_ddp: bool = False) -> Tensor:
    output_list = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
    target_list = list(targets) if isinstance(targets, (list, tuple)) else [targets]
    if len(output_list) != len(target_list):
        raise ValueError(f"Deep-supervision outputs/targets differ: {len(output_list)} versus {len(target_list)}")
    weights = [1.0 / (2**index) for index in range(len(output_list))]
    if len(weights) > 1:
        weights[-1] = 1e-6 if is_ddp else 0.0
    normalizer = sum(weights)
    return sum(
        weight * partial_joint_loss(logits, target, case_keys)
        for weight, logits, target in zip(weights, output_list, target_list)
    ) / normalizer


class AnatoGraphAuxiliaryLoss(nn.Module):
    def __init__(self, settings: AnatoGraphSettings) -> None:
        super().__init__()
        self.settings = settings

    def forward(
        self, output: Dict[str, Tensor], target: Tensor, case_keys: Sequence[str] = None
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        labels = _target_labels(target)
        foreground_target = (labels > 0).unsqueeze(1).to(output["final_logits"].dtype)
        zero = output["final_logits"].sum() * 0.0
        if self.settings.enable_fclf:
            factor_loss = (
                partial_joint_loss(output["factorized_logits"], target, case_keys)
                if self.settings.dataset_key == "joint"
                else dice_ce_loss(output["factorized_logits"], target)
            )
        else:
            factor_loss = zero

        graph_loss = zero
        surface_loss = zero
        if self.settings.enable_bmgc:
            centerline_target = soft_skeletonize(foreground_target, self.settings.skeleton_iterations)
            centerline_loss = F.binary_cross_entropy_with_logits(output["centerline_logits"], centerline_target)
            distance_target = signed_distance_proxy(foreground_target)
            surface_loss = F.smooth_l1_loss(output["signed_distance"], distance_target)
            reconstructed_loss = F.binary_cross_entropy_with_logits(
                output["reconstructed_logits"], foreground_target
            )
            subset_loss = F.relu(torch.sigmoid(output["centerline_logits"]) - foreground_target).mean()
            if self.settings.topology_loss == "dice_ce":
                graph_loss = zero
            elif self.settings.topology_loss == "cldice":
                graph_loss = centerline_loss + subset_loss
            elif self.settings.topology_loss == "skeleton_recall":
                predicted_centerline = torch.sigmoid(output["centerline_logits"])
                graph_loss = 1.0 - (predicted_centerline * centerline_target).sum() / centerline_target.sum().clamp_min(
                    1.0
                )
            elif self.settings.topology_loss == "bmgc":
                graph_loss = centerline_loss + reconstructed_loss + subset_loss
            else:
                raise ValueError(f"Unknown topology loss: {self.settings.topology_loss}")

        if self.settings.enable_ftnr and self.settings.refinement_crops > 0:
            refinement_loss = (
                partial_joint_loss(output["final_logits"], target, case_keys, output["refinement_mask"])
                if self.settings.dataset_key == "joint"
                else dice_ce_loss(output["final_logits"], target, output["refinement_mask"])
            )
        else:
            refinement_loss = zero

        if self.settings.enable_cagr:
            cagr_loss, cagr_identity_loss = class_aware_refinement_loss(
                output["final_logits"],
                output["pre_cagr_logits"],
                target,
                self.settings.cagr_confidence_threshold,
            )
        else:
            cagr_loss = zero
            cagr_identity_loss = zero

        weighted_factor = self.settings.factor_weight * factor_loss
        weighted_graph = self.settings.graph_weight * graph_loss
        weighted_surface = self.settings.surface_weight * surface_loss
        weighted_refinement = self.settings.refinement_weight * refinement_loss
        weighted_cagr = self.settings.cagr_weight * cagr_loss
        weighted_cagr_identity = self.settings.cagr_identity_weight * cagr_identity_loss
        total = (
            weighted_factor
            + weighted_graph
            + weighted_surface
            + weighted_refinement
            + weighted_cagr
            + weighted_cagr_identity
        )
        components = {
            "factor": factor_loss.detach(),
            "graph": graph_loss.detach(),
            "surface": surface_loss.detach(),
            "refinement": refinement_loss.detach(),
            "auxiliary_total": total.detach(),
        }
        if self.settings.enable_cagr:
            components.update(
                {
                    "class_graph_refinement": cagr_loss.detach(),
                    "class_graph_identity": cagr_identity_loss.detach(),
                }
            )
        return total, components
