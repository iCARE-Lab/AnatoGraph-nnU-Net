"""Differentiable morphology and bidirectional mask-graph consistency heads."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def soft_erode(mask: Tensor) -> Tensor:
    return -F.max_pool3d(-mask, kernel_size=3, stride=1, padding=1)


def soft_dilate(mask: Tensor) -> Tensor:
    return F.max_pool3d(mask, kernel_size=3, stride=1, padding=1)


def soft_open(mask: Tensor) -> Tensor:
    return soft_dilate(soft_erode(mask))


def soft_skeletonize(mask: Tensor, iterations: int = 5) -> Tensor:
    mask = mask.clamp(0.0, 1.0)
    skeleton = F.relu(mask - soft_open(mask))
    current = mask
    for _ in range(max(0, iterations - 1)):
        current = soft_erode(current)
        delta = F.relu(current - soft_open(current))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton.clamp(0.0, 1.0)


def signed_distance_proxy(mask: Tensor, iterations: int = 6) -> Tensor:
    inside = torch.zeros_like(mask)
    outside = torch.zeros_like(mask)
    inner = mask.clamp(0.0, 1.0)
    outer = 1.0 - inner
    for _ in range(iterations):
        inner = soft_erode(inner)
        outer = soft_erode(outer)
        inside = inside + inner
        outside = outside + outer
    return ((inside - outside) / float(max(1, iterations))).clamp(-1.0, 1.0)


class BidirectionalMaskGraphHead(nn.Module):
    """Predict centerline, surface field, and graph-to-mask gate."""

    def __init__(self, hidden_channels: int = 24) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(2, hidden_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )
        self.centerline = nn.Conv3d(hidden_channels, 1, 1)
        self.signed_distance = nn.Conv3d(hidden_channels, 1, 1)
        self.graph_gate = nn.Conv3d(hidden_channels, 1, 1)

    def forward(self, foreground: Tensor, entropy: Tensor) -> Dict[str, Tensor]:
        features = self.body(torch.cat((foreground, entropy), dim=1))
        centerline_logits = self.centerline(features)
        signed_distance = torch.tanh(self.signed_distance(features))
        graph_gate = torch.sigmoid(self.graph_gate(features))
        reconstructed_logits = -4.0 * signed_distance
        reconstructed_mask = torch.sigmoid(reconstructed_logits)
        centerline = torch.sigmoid(centerline_logits)
        violation = (
            (foreground - reconstructed_mask).abs()
            + F.relu(centerline - foreground)
            + (graph_gate - foreground).abs()
        ) / 3.0
        return {
            "centerline_logits": centerline_logits,
            "signed_distance": signed_distance,
            "graph_gate": graph_gate,
            "reconstructed_logits": reconstructed_logits,
            "reconstructed_mask": reconstructed_mask,
            "graph_violation": violation.clamp(0.0, 1.0),
        }
