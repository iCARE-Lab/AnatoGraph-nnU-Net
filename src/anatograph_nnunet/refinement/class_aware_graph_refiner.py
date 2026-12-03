"""Class-aware residual graph refinement for AortaSeg24.

The original FTNR is intentionally sparse and foreground-centric.  That is a
poor match for AortaSeg24, where most residual errors occur at boundaries
between adjacent named aortic zones.  This module consumes the complete class
probability field and performs case-conditioned message passing over the
committed AortaSeg24 anatomy graph before predicting a gated residual.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from anatograph_nnunet.label_space.factors import class_probabilities
from anatograph_nnunet.topology.ops import soft_dilate, soft_erode

# Undirected parent/continuation relations in the committed AortaSeg24 label
# space.  Background is deliberately not connected to every foreground node:
# foreground/background correction is handled by the local boundary pathway,
# while graph messages are reserved for anatomical class transitions.
AORTASEG24_GRAPH_EDGES: tuple[tuple[int, int], ...] = (
    (1, 2),  # zone 0 -> innominate artery
    (1, 3),  # zone 0 -> zone 1
    (3, 4),  # zone 1 -> left common carotid
    (3, 5),  # zone 1 -> zone 2
    (5, 6),  # zone 2 -> left subclavian
    (5, 7),  # zone 2 -> zone 3
    (7, 8),  # zone 3 -> zone 4
    (8, 9),  # zone 4 -> zone 5
    (9, 10),  # zone 5 -> zone 6
    (10, 11),  # zone 6 -> celiac artery
    (10, 12),  # zone 6 -> zone 7
    (12, 13),  # zone 7 -> superior mesenteric artery
    (12, 14),  # zone 7 -> zone 8
    (14, 15),  # zone 8 -> right renal artery
    (14, 16),  # zone 8 -> left renal artery
    (14, 17),  # zone 8 -> zone 9
    (17, 18),  # zone 9 -> right common iliac
    (17, 19),  # zone 9 -> left common iliac
    (18, 20),  # right common -> right internal iliac
    (18, 22),  # right common -> right external iliac
    (19, 21),  # left common -> left internal iliac
    (19, 23),  # left common -> left external iliac
)


def aortaseg24_adjacency(num_classes: int = 24) -> Tensor:
    """Return a symmetric, self-connected, row-normalized anatomy graph."""

    if num_classes != 24:
        raise ValueError(f"AortaSeg24 class graph requires 24 classes including background, got {num_classes}")
    adjacency = torch.eye(num_classes, dtype=torch.float32)
    for source, target in AORTASEG24_GRAPH_EDGES:
        adjacency[source, target] = 1.0
        adjacency[target, source] = 1.0
    return adjacency / adjacency.sum(1, keepdim=True).clamp_min(1.0)


def _group_count(channels: int) -> int:
    for candidate in (8, 4, 2, 1):
        if channels % candidate == 0:
            return candidate
    return 1


class _GraphMessageBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.self_projection = nn.Linear(channels, channels, bias=False)
        self.neighbor_projection = nn.Linear(channels, channels, bias=False)
        self.output = nn.Sequential(
            nn.GELU(),
            nn.Linear(channels, channels, bias=False),
        )
        self.normalization = nn.LayerNorm(channels)

    def forward(self, nodes: Tensor, adjacency: Tensor) -> Tensor:
        neighbors = torch.einsum("ij,bjh->bih", adjacency, nodes)
        update = self.output(self.self_projection(nodes) + self.neighbor_projection(neighbors))
        return self.normalization(nodes + update)


class ClassAwareResidualGraphRefiner(nn.Module):
    """Refine E10 logits using voxel features and an anatomical label graph.

    The correction head is zero-initialized, so inserting this module into an
    existing E10 checkpoint is an exact identity before fine-tuning.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_channels: int = 32,
        graph_steps: int = 2,
        max_residual: float = 2.0,
        adjacency: Tensor | None = None,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if graph_steps < 0:
            raise ValueError("graph_steps must be non-negative")
        if max_residual <= 0:
            raise ValueError("max_residual must be positive")
        self.num_classes = int(num_classes)
        self.max_residual = float(max_residual)
        graph = aortaseg24_adjacency(num_classes) if adjacency is None else adjacency.float()
        if graph.shape != (num_classes, num_classes):
            raise ValueError(f"Adjacency shape {tuple(graph.shape)} does not match {num_classes} classes")
        self.register_buffer("adjacency", graph, persistent=True)

        # CT summary + probabilities + graph-neighbor probabilities +
        # entropy + top-two uncertainty + foreground boundary.
        input_channels = 2 * num_classes + 4
        groups = _group_count(hidden_channels)
        self.voxel_encoder = nn.Sequential(
            nn.Conv3d(input_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
        )
        self.label_embeddings = nn.Parameter(torch.empty(num_classes, hidden_channels))
        nn.init.normal_(self.label_embeddings, mean=0.0, std=0.02)
        self.graph_blocks = nn.ModuleList([_GraphMessageBlock(hidden_channels) for _ in range(int(graph_steps))])
        self.local_correction = nn.Conv3d(hidden_channels, num_classes, 1)
        self.gate = nn.Sequential(
            nn.Conv3d(3, max(4, hidden_channels // 4), 3, padding=1),
            nn.GELU(),
            nn.Conv3d(max(4, hidden_channels // 4), 1, 1),
            nn.Sigmoid(),
        )
        self.graph_gain = nn.Parameter(torch.tensor(0.0))

        # Exact E10 identity at initialization while still allowing the local
        # head to receive gradients on the first update.
        nn.init.zeros_(self.local_correction.weight)
        nn.init.zeros_(self.local_correction.bias)

    def forward(self, image: Tensor, logits: Tensor) -> dict[str, Tensor]:
        if logits.shape[1] != self.num_classes:
            raise ValueError(f"Expected {self.num_classes} logit channels, got {logits.shape[1]}")
        probabilities = class_probabilities(logits)
        foreground = 1.0 - probabilities[:, :1]
        entropy = -(probabilities.clamp_min(1e-6) * probabilities.clamp_min(1e-6).log()).sum(1, keepdim=True)
        entropy = entropy / math.log(float(max(2, self.num_classes)))
        top_two = probabilities.topk(min(2, self.num_classes), dim=1).values
        if self.num_classes > 1:
            uncertainty = 1.0 - (top_two[:, :1] - top_two[:, 1:2])
        else:  # pragma: no cover - retained for defensive reuse
            uncertainty = 1.0 - top_two[:, :1]
        boundary = (soft_dilate(foreground) - soft_erode(foreground)).clamp(0.0, 1.0)
        graph_context = torch.einsum("ij,bjzyx->bizyx", self.adjacency, probabilities)

        voxel_inputs = torch.cat(
            (image.mean(1, keepdim=True), probabilities, graph_context, entropy, uncertainty, boundary),
            dim=1,
        )
        voxel_features = self.voxel_encoder(voxel_inputs)

        # The class-node pooling is a whole-volume reduction. Under CUDA AMP,
        # summing even bounded FP16 probabilities/features over a realistic
        # 3D patch can exceed 65504. That produced inf class nodes and, at the
        # identity initialization, the undefined product 0 * inf. Keep the
        # memory-intensive local convolutions under AMP, but perform the small
        # global graph pathway and its projection in FP32.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            float_features = voxel_features.float()
            flat_features = float_features.flatten(2)
            flat_probabilities = probabilities.float().flatten(2)
            normalizer = flat_probabilities.sum(2, keepdim=True).clamp_min(1e-4)
            class_nodes = torch.einsum("bcs,bhs->bch", flat_probabilities, flat_features)
            class_nodes = class_nodes / normalizer
            class_nodes = class_nodes + self.label_embeddings.float().unsqueeze(0)
            float_adjacency = self.adjacency.float()
            for block in self.graph_blocks:
                class_nodes = block(class_nodes, float_adjacency)

            graph_correction = torch.einsum("bhzyx,bch->bczyx", float_features, class_nodes)
            graph_correction = graph_correction / math.sqrt(float(voxel_features.shape[1]))
            graph_gain = torch.tanh(self.graph_gain.float())

        local_correction = self.local_correction(voxel_features)
        gate = self.gate(torch.cat((entropy, uncertainty, boundary), dim=1))
        raw_correction = local_correction.float() + graph_gain * graph_correction
        correction = gate.float() * self.max_residual * torch.tanh(raw_correction / self.max_residual)

        return {
            "class_graph_correction": correction,
            "class_graph_gate": gate,
            "class_graph_nodes": class_nodes,
            "class_graph_entropy": entropy,
            "class_graph_uncertainty": uncertainty,
            "class_graph_boundary": boundary,
        }
