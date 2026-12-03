"""Robust joint-to-task checkpoint transfer for heterogeneous nnU-Net plans."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel


def _unwrap_network(network: nn.Module) -> nn.Module:
    module = network.module if isinstance(network, DistributedDataParallel) else network
    return module._orig_mod if hasattr(module, "_orig_mod") else module


def _adapt_spatial_kernel(source: Tensor, target: Tensor) -> Optional[Tensor]:
    """Resize only convolution spatial axes while preserving kernel sums."""

    if source.ndim not in (4, 5) or source.ndim != target.ndim:
        return None
    if tuple(source.shape[:2]) != tuple(target.shape[:2]):
        return None
    source_spatial = tuple(int(value) for value in source.shape[2:])
    target_spatial = tuple(int(value) for value in target.shape[2:])
    if source_spatial == target_spatial:
        return source

    flattened = source.float().reshape(-1, 1, *source_spatial)
    if all(target_size <= source_size for source_size, target_size in zip(source_spatial, target_spatial)):
        resized = (
            F.adaptive_avg_pool3d(flattened, target_spatial)
            if source.ndim == 5
            else F.adaptive_avg_pool2d(flattened, target_spatial)
        )
    else:
        mode = "trilinear" if source.ndim == 5 else "bilinear"
        resized = F.interpolate(flattened, size=target_spatial, mode=mode, align_corners=False)

    source_volume = float(torch.tensor(source_spatial).prod().item())
    target_volume = float(torch.tensor(target_spatial).prod().item())
    resized = resized * (source_volume / target_volume)
    return resized.reshape(target.shape).to(dtype=target.dtype)


def load_anatograph_pretrained_weights(
    network: nn.Module, checkpoint: Path | str, verbose: bool = True
) -> Dict[str, object]:
    """Transfer exact tensors and spatially adapt compatible convolution kernels."""

    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    pretrained = saved["network_weights"]
    module = _unwrap_network(network)
    current = module.state_dict()

    transferred = {}
    exact = []
    adapted = []
    skipped_task = []
    skipped_missing = []
    skipped_shape = []

    for key, target in current.items():
        if key not in pretrained:
            skipped_missing.append(key)
            continue
        source = pretrained[key]
        if source.shape == target.shape:
            transferred[key] = source
            exact.append(key)
            continue
        if ".seg_layers." in key:
            # Joint-to-task heads remain task-specific, while same-task E10 to
            # E18 transfers preserve exact segmentation heads.
            skipped_task.append(key)
            continue
        converted = _adapt_spatial_kernel(source, target)
        if converted is not None:
            transferred[key] = converted
            adapted.append(
                {"key": key, "source_shape": list(source.shape), "target_shape": list(target.shape)}
            )
        else:
            skipped_shape.append(
                {"key": key, "source_shape": list(source.shape), "target_shape": list(target.shape)}
            )

    module.load_state_dict(transferred, strict=False)
    report: Dict[str, object] = {
        "checkpoint": str(checkpoint.resolve()),
        "exact_tensor_count": len(exact),
        "adapted_spatial_kernels": adapted,
        "skipped_task_specific": skipped_task,
        "skipped_missing": skipped_missing,
        "skipped_shape": skipped_shape,
    }
    if verbose:
        print(
            "AnatoGraph checkpoint transfer:",
            f"{len(exact)} exact, {len(adapted)} spatially adapted,",
            f"{len(skipped_task) + len(skipped_missing) + len(skipped_shape)} skipped",
        )
        for item in adapted:
            print(
                "  adapted",
                item["key"],
                tuple(item["source_shape"]),
                "->",
                tuple(item["target_shape"]),
            )
    return report
