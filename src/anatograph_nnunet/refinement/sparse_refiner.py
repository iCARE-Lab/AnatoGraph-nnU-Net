"""Failure-triggered sparse crop refinement."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _bounded_slice(center: int, crop: int, extent: int) -> slice:
    crop = min(crop, extent)
    start = max(0, min(center - crop // 2, extent - crop))
    return slice(start, start + crop)


class FailureTriggeredNativeResolutionRefiner(nn.Module):
    """Run a shared local corrector only around non-maximum failure peaks."""

    def __init__(
        self,
        num_classes: int,
        hidden_channels: int = 24,
        num_crops: int = 4,
        crop_size: Iterable[int] = (48, 48, 48),
        trigger_mode: str = "combined",
    ) -> None:
        super().__init__()
        self.num_crops = int(num_crops)
        self.crop_size = tuple(int(v) for v in crop_size)
        if len(self.crop_size) != 3:
            raise ValueError("FTNR expects a 3D crop size")
        self.trigger_mode = trigger_mode
        self.body = nn.Sequential(
            nn.Conv3d(4, hidden_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )
        self.seg_layers = nn.ModuleDict({"correction": nn.Conv3d(hidden_channels, num_classes, 1)})

    def failure_score(self, entropy: Tensor, graph_violation: Tensor, surface_disagreement: Tensor) -> Tensor:
        if self.trigger_mode == "entropy":
            score = entropy
        elif self.trigger_mode == "graph":
            score = graph_violation
        elif self.trigger_mode == "surface":
            score = surface_disagreement
        elif self.trigger_mode == "combined":
            score = (entropy + graph_violation + surface_disagreement) / 3.0
        else:
            raise ValueError(f"Unknown trigger mode: {self.trigger_mode}")
        return score.clamp(0.0, 1.0)

    def forward(
        self,
        image: Tensor,
        foreground: Tensor,
        entropy: Tensor,
        graph_violation: Tensor,
        surface_disagreement: Tensor,
    ) -> Dict[str, Tensor]:
        score = self.failure_score(entropy, graph_violation, surface_disagreement)
        inputs = torch.cat((image.mean(1, keepdim=True), foreground, entropy, graph_violation), dim=1)
        batch, _, depth, height, width = inputs.shape
        correction_channels = self.seg_layers["correction"].out_channels
        correction = inputs.new_zeros((batch, correction_channels, depth, height, width))
        weights = inputs.new_zeros((batch, 1, depth, height, width))
        if self.num_crops <= 0:
            return {"refinement_correction": correction, "refinement_mask": weights, "failure_score": score}

        local_max = F.max_pool3d(score, kernel_size=7, stride=1, padding=3)
        peaks = torch.where(score >= local_max - 1e-6, score, torch.zeros_like(score))
        flattened = peaks.flatten(1)
        count = min(self.num_crops, flattened.shape[1])
        indices = flattened.topk(count, dim=1).indices

        for batch_index in range(batch):
            for flat_index in indices[batch_index]:
                coordinate = int(flat_index.item())
                z = coordinate // (height * width)
                remainder = coordinate % (height * width)
                y = remainder // width
                x = remainder % width
                z_slice = _bounded_slice(z, self.crop_size[0], depth)
                y_slice = _bounded_slice(y, self.crop_size[1], height)
                x_slice = _bounded_slice(x, self.crop_size[2], width)
                crop = inputs[batch_index : batch_index + 1, :, z_slice, y_slice, x_slice]
                crop_correction = self.seg_layers["correction"](self.body(crop))
                correction[batch_index : batch_index + 1, :, z_slice, y_slice, x_slice] += crop_correction
                weights[batch_index : batch_index + 1, :, z_slice, y_slice, x_slice] += 1.0

        nonzero = weights > 0
        correction = correction / weights.clamp_min(1.0)
        correction = correction * nonzero.to(correction.dtype)
        return {
            "refinement_correction": correction,
            "refinement_mask": nonzero.to(correction.dtype),
            "failure_score": score,
        }
