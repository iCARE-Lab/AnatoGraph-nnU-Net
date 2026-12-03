"""nnU-Net backbone wrapper implementing the three AnatoGraph modules."""

from __future__ import annotations

from typing import Any, Dict, List, Union

import torch
from torch import Tensor, nn

from anatograph_nnunet.label_space.factors import FactorizedCrossDatasetLabelField, probability_summaries
from anatograph_nnunet.refinement.class_aware_graph_refiner import ClassAwareResidualGraphRefiner
from anatograph_nnunet.refinement.sparse_refiner import FailureTriggeredNativeResolutionRefiner
from anatograph_nnunet.topology.ops import BidirectionalMaskGraphHead
from anatograph_nnunet.utils.config import AnatoGraphSettings


class AnatoGraphNetwork(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int, settings: AnatoGraphSettings) -> None:
        super().__init__()
        self.backbone = backbone
        self.settings = settings
        self.fclf = (
            FactorizedCrossDatasetLabelField(
                num_classes=num_classes,
                dataset_key=settings.dataset_key,
                factor_channels=settings.factor_channels,
                hidden_channels=settings.hidden_channels,
            )
            if settings.enable_fclf
            else None
        )
        needs_topology = settings.enable_bmgc or (
            settings.enable_ftnr and settings.trigger_mode in {"graph", "surface", "combined"}
        )
        self.bmgc = BidirectionalMaskGraphHead(settings.hidden_channels) if needs_topology else None
        self.ftnr = (
            FailureTriggeredNativeResolutionRefiner(
                num_classes=num_classes,
                hidden_channels=settings.hidden_channels,
                num_crops=settings.refinement_crops,
                crop_size=settings.refinement_crop_size,
                trigger_mode=settings.trigger_mode,
            )
            if settings.enable_ftnr
            else None
        )
        if settings.enable_cagr and settings.dataset_key != "aortaseg24":
            raise ValueError("CAGR is currently locked to the committed AortaSeg24 24-class anatomy graph")
        self.cagr = (
            ClassAwareResidualGraphRefiner(
                num_classes=num_classes,
                hidden_channels=settings.cagr_hidden_channels,
                graph_steps=settings.cagr_graph_steps,
                max_residual=settings.cagr_max_residual,
            )
            if settings.enable_cagr
            else None
        )

    @property
    def decoder(self) -> nn.Module:
        return self.backbone.decoder

    def forward(self, image: Tensor, return_auxiliary: bool = False) -> Union[Tensor, List[Tensor], Dict[str, Any]]:
        backbone_output = self.backbone(image)
        primary_logits = backbone_output[0] if isinstance(backbone_output, (list, tuple)) else backbone_output

        foreground, entropy = probability_summaries(primary_logits)
        if self.settings.enable_fclf:
            factor = self.fclf(image, primary_logits)
            factorized_logits = primary_logits + factor["factor_residual"]
        else:
            factor = {
                "factor_field": primary_logits.new_zeros((primary_logits.shape[0], 0, *primary_logits.shape[2:])),
                "factor_residual": torch.zeros_like(primary_logits),
                "foreground": foreground,
                "entropy": entropy,
            }
            factorized_logits = primary_logits

        needs_topology = self.settings.enable_bmgc or (
            self.settings.enable_ftnr and self.settings.trigger_mode in {"graph", "surface", "combined"}
        )
        if needs_topology:
            topology = self.bmgc(factor["foreground"], factor["entropy"])
        else:
            zero = torch.zeros_like(factor["foreground"])
            topology = {
                "centerline_logits": zero,
                "signed_distance": zero,
                "graph_gate": zero,
                "reconstructed_logits": torch.logit(factor["foreground"].clamp(1e-5, 1.0 - 1e-5)),
                "reconstructed_mask": factor["foreground"],
                "graph_violation": zero,
            }
        gated_factorized_logits = (
            factorized_logits * (1.0 + 0.10 * topology["graph_gate"])
            if self.settings.enable_bmgc
            else factorized_logits
        )

        surface_disagreement = (factor["foreground"] - topology["reconstructed_mask"]).abs()
        if self.settings.enable_ftnr:
            refinement = self.ftnr(
                image,
                factor["foreground"],
                factor["entropy"],
                topology["graph_violation"],
                surface_disagreement,
            )
            pre_cagr_logits = gated_factorized_logits + refinement["refinement_correction"]
        else:
            zero_mask = torch.zeros_like(factor["foreground"])
            refinement = {
                "refinement_correction": torch.zeros_like(primary_logits),
                "refinement_mask": zero_mask,
                "failure_score": zero_mask,
            }
            pre_cagr_logits = gated_factorized_logits

        if self.settings.enable_cagr:
            class_graph_refinement = self.cagr(image, pre_cagr_logits)
            final_logits = pre_cagr_logits + class_graph_refinement["class_graph_correction"]
        else:
            zero_mask = torch.zeros_like(factor["foreground"])
            class_graph_refinement = {
                "class_graph_correction": torch.zeros_like(primary_logits),
                "class_graph_gate": zero_mask,
                "class_graph_nodes": primary_logits.new_zeros((primary_logits.shape[0], 0, 0)),
                "class_graph_entropy": factor["entropy"],
                "class_graph_uncertainty": zero_mask,
                "class_graph_boundary": zero_mask,
            }
            final_logits = pre_cagr_logits

        if isinstance(backbone_output, (list, tuple)):
            segmentation_output: Union[Tensor, List[Tensor]] = [final_logits, *list(backbone_output[1:])]
        else:
            segmentation_output = final_logits

        if not return_auxiliary:
            return segmentation_output
        return {
            "segmentation": segmentation_output,
            "base_logits": primary_logits,
            "factorized_logits": factorized_logits,
            "pre_cagr_logits": pre_cagr_logits,
            "final_logits": final_logits,
            **factor,
            **topology,
            **refinement,
            **class_graph_refinement,
            "surface_disagreement": surface_disagreement,
        }
