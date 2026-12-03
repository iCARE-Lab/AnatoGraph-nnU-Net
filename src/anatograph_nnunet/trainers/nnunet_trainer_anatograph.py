"""nnU-Net v2 trainer subclass for AnatoGraph.

The runner imports this class directly, avoiding modifications to the installed
nnU-Net package. Inference is likewise initialized by the project predictor.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import autocast, nn

from anatograph_nnunet.losses.anatograph_loss import (
    AnatoGraphAuxiliaryLoss,
    joint_class_indices,
    partial_joint_deep_supervision_loss,
    source_from_case_key,
)
from anatograph_nnunet.networks.anatograph import AnatoGraphNetwork
from anatograph_nnunet.utils.config import AnatoGraphSettings, parse_bool

try:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.helpers import dummy_context
except ImportError as exc:  # pragma: no cover - dependency checked by the CLI
    raise ImportError("nnunetv2 is required to use nnUNetTrainerAnatoGraph") from exc


def ensure_finite_losses(losses: Dict[str, torch.Tensor]) -> None:
    """Stop immediately instead of allowing a numerically invalid run to finish."""

    invalid = []
    for name, value in losses.items():
        detached = value.detach()
        if not torch.isfinite(detached).all():
            invalid.append(name)
    if invalid:
        raise FloatingPointError(
            "Non-finite training loss detected in: " + ", ".join(sorted(invalid))
        )


class nnUNetTrainerAnatoGraph(nnUNetTrainer):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        # nnU-Net records constructor arguments by introspecting self.__init__
        # from inside its base constructor. The subclass must therefore expose
        # the same named parameters instead of forwarding *args/**kwargs.
        super().__init__(plans, configuration, fold, dataset_json, device)
        configured_lr = os.environ.get("ANATOGRAPH_INITIAL_LR")
        if configured_lr is not None:
            initial_lr = float(configured_lr)
            if initial_lr <= 0:
                raise ValueError("ANATOGRAPH_INITIAL_LR must be positive")
            self.initial_lr = initial_lr
        configured_epochs = os.environ.get("ANATOGRAPH_NUM_EPOCHS")
        if configured_epochs is not None:
            num_epochs = int(configured_epochs)
            if num_epochs <= 0:
                raise ValueError("ANATOGRAPH_NUM_EPOCHS must be positive")
            self.num_epochs = num_epochs
        self.anatograph_settings = AnatoGraphSettings.from_env()
        self.anatograph_loss = None

    def _do_i_compile(self) -> bool:
        # Sparse dynamic crop extraction is intentionally kept eager.
        return False

    @staticmethod
    def build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = nnUNetTrainer.build_network_architecture(
            plans_manager,
            configuration_manager,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision,
        )
        return AnatoGraphNetwork(backbone, num_output_channels, AnatoGraphSettings.from_env())

    def initialize(self) -> None:
        super().initialize()
        freeze_base = parse_bool(os.environ.get("ANATOGRAPH_FREEZE_BASE_FOR_CAGR"), False)
        if freeze_base:
            if not self.anatograph_settings.enable_cagr:
                raise ValueError("Base freezing is only valid when the CAGR module is enabled")
            module = self.network.module if self.is_ddp else self.network
            if hasattr(module, "_orig_mod"):
                module = module._orig_mod
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            for parameter in module.cagr.parameters():
                parameter.requires_grad_(True)
            trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
            total = sum(parameter.numel() for parameter in module.parameters())
            self.print_to_log_file(f"CAGR adapter training: {trainable}/{total} parameters trainable")
        self.anatograph_loss = AnatoGraphAuxiliaryLoss(self.anatograph_settings).to(self.device)

    def set_deep_supervision_enabled(self, enabled: bool) -> None:
        module = self.network.module if self.is_ddp else self.network
        if hasattr(module, "_orig_mod"):
            module = module._orig_mod
        module.backbone.decoder.deep_supervision = enabled

    def on_train_start(self) -> None:
        super().on_train_start()
        if self.local_rank == 0:
            settings_path = Path(self.output_folder_base) / "anatograph_settings.json"
            settings_path.write_text(json.dumps(self.anatograph_settings.to_dict(), indent=2) + "\n", encoding="utf-8")

    def do_split(self):
        train_keys, validation_keys = super().do_split()
        fraction = float(os.environ.get("ANATOGRAPH_LABEL_FRACTION", "1.0"))
        if not 0.0 < fraction <= 1.0:
            raise ValueError("ANATOGRAPH_LABEL_FRACTION must be in (0, 1]")
        if fraction < 1.0:
            seed = int(os.environ.get("ANATOGRAPH_SEED", "2026")) + int(self.fold)
            generator = np.random.default_rng(seed)
            selected = np.array(sorted(train_keys), dtype=object)
            generator.shuffle(selected)
            keep = max(1, int(round(len(selected) * fraction)))
            train_keys = selected[:keep].tolist()
            self.print_to_log_file(f"Using {keep}/{len(selected)} training cases ({fraction:.0%})")
        return train_keys, validation_keys

    def train_step(self, batch: Dict) -> Dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, list):
            target = [item.to(self.device, non_blocking=True) for item in target]
            high_resolution_target = target[0]
        else:
            target = target.to(self.device, non_blocking=True)
            high_resolution_target = target
        case_keys = batch.get("keys")
        if self.anatograph_settings.dataset_key == "joint" and case_keys is None:
            raise KeyError("Dataset505 partial-label training requires batch['keys'] source-prefixed case IDs")

        self.optimizer.zero_grad(set_to_none=True)
        context = autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()
        with context:
            output = self.network(data, return_auxiliary=True)
            base_loss = (
                partial_joint_deep_supervision_loss(output["segmentation"], target, case_keys, self.is_ddp)
                if self.anatograph_settings.dataset_key == "joint"
                else self.loss(output["segmentation"], target)
            )
            auxiliary_loss, components = self.anatograph_loss(output, high_resolution_target, case_keys)
            total_loss = base_loss + auxiliary_loss

        ensure_finite_losses(
            {
                "total": total_loss,
                "base": base_loss,
                **components,
            }
        )

        if self.grad_scaler is not None:
            self.grad_scaler.scale(total_loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            if not torch.isfinite(gradient_norm):
                # AMP overflows are expected occasionally. GradScaler recorded
                # the non-finite gradients during unscale_ and will safely skip
                # this optimizer step while reducing its scale. Raising here
                # would prevent that recovery mechanism from running.
                self.print_to_log_file(
                    "AMP overflow detected; GradScaler is skipping this optimizer step."
                )
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            if not torch.isfinite(gradient_norm):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("Non-finite gradient norm detected")
            self.optimizer.step()

        result = {"loss": total_loss.detach().cpu().numpy(), "base_loss": base_loss.detach().cpu().numpy()}
        result.update({name: value.cpu().numpy() for name, value in components.items()})
        return result

    def validation_step(self, batch: Dict) -> Dict:
        if self.anatograph_settings.dataset_key != "joint":
            return super().validation_step(batch)
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = (
            [item.to(self.device, non_blocking=True) for item in target]
            if isinstance(target, list)
            else target.to(self.device, non_blocking=True)
        )
        case_keys = batch.get("keys")
        if case_keys is None:
            raise KeyError("Dataset505 partial-label validation requires batch['keys']")
        context = autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()
        with context:
            output = self.network(data)
            loss = partial_joint_deep_supervision_loss(output, target, case_keys, self.is_ddp)
        high_output = output[0] if isinstance(output, (list, tuple)) else output
        high_target = target[0] if isinstance(target, list) else target
        labels = high_target[:, 0] if high_target.ndim == 5 else high_target
        class_count = high_output.shape[1] - 1
        tp = np.zeros(class_count, dtype=np.float64)
        fp = np.zeros(class_count, dtype=np.float64)
        fn = np.zeros(class_count, dtype=np.float64)
        available = joint_class_indices()
        for batch_index, case_key in enumerate(case_keys):
            indices = available[source_from_case_key(str(case_key))]
            local_prediction = high_output[batch_index, list(indices)].argmax(0)
            global_prediction = torch.zeros_like(local_prediction)
            for local_label, global_label in enumerate(indices[1:], start=1):
                global_prediction[local_prediction == local_label] = global_label
            reference = labels[batch_index]
            for global_label in indices[1:]:
                predicted = global_prediction == global_label
                expected = reference == global_label
                tp[global_label - 1] += torch.logical_and(predicted, expected).sum().item()
                fp[global_label - 1] += torch.logical_and(predicted, ~expected).sum().item()
                fn[global_label - 1] += torch.logical_and(~predicted, expected).sum().item()
        return {"loss": loss.detach().cpu().numpy(), "tp_hard": tp, "fp_hard": fp, "fn_hard": fn}
