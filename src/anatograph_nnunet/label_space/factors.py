"""Factorized cross-dataset label field (FCLF)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import Tensor, nn

from anatograph_nnunet.label_space.observation import FACTOR_NAMES, observation_indices


def class_probabilities(logits: Tensor) -> Tensor:
    if logits.shape[1] == 1:
        foreground = torch.sigmoid(logits)
        return torch.cat((1.0 - foreground, foreground), dim=1)
    return torch.softmax(logits, dim=1)


def probability_summaries(logits: Tensor) -> Tuple[Tensor, Tensor]:
    probabilities = class_probabilities(logits)
    foreground = 1.0 - probabilities[:, :1]
    entropy = -(probabilities.clamp_min(1e-6) * probabilities.clamp_min(1e-6).log()).sum(1, keepdim=True)
    normalizer = torch.log(torch.tensor(float(probabilities.shape[1]), device=logits.device)).clamp_min(1.0)
    return foreground, entropy / normalizer


class FactorizedCrossDatasetLabelField(nn.Module):
    """Predict a compact anatomical factor field and project it to task logits.

    A compact dense field is compared with class prototypes composed from
    learned structure, region, and compartment embeddings. Output-space
    indices are non-persistent buffers, so joint-to-task transfer keeps the
    shared encoder and embeddings while rebuilding the observation operator.
    """

    def __init__(
        self, num_classes: int, dataset_key: str, factor_channels: int = 16, hidden_channels: int = 24
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(3, hidden_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(hidden_channels, factor_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(factor_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )
        vocabulary, indices = observation_indices(dataset_key, num_classes)
        self.factor_embeddings = nn.ModuleDict(
            {name: nn.Embedding(len(vocabulary[name]), factor_channels) for name in FACTOR_NAMES}
        )
        for name in FACTOR_NAMES:
            self.register_buffer(f"{name}_indices", torch.tensor(indices[name], dtype=torch.long), persistent=False)
        self.prototype_scale = 1.0 / math.sqrt(float(factor_channels))

    def class_prototypes(self) -> Tensor:
        prototypes = None
        for name in FACTOR_NAMES:
            indices = getattr(self, f"{name}_indices")
            values = self.factor_embeddings[name](indices)
            prototypes = values if prototypes is None else prototypes + values
        return prototypes / float(len(FACTOR_NAMES))

    def forward(self, image: Tensor, base_logits: Tensor) -> Dict[str, Tensor]:
        foreground, entropy = probability_summaries(base_logits)
        image_summary = image.mean(1, keepdim=True)
        factors = self.encoder(torch.cat((image_summary, foreground, entropy), dim=1))
        prototypes = self.class_prototypes()
        residual = torch.einsum("bfzyx,cf->bczyx", factors, prototypes) * self.prototype_scale
        return {
            "factor_field": factors,
            "factor_prototypes": prototypes,
            "factor_residual": residual,
            "entropy": entropy,
            "foreground": foreground,
        }
