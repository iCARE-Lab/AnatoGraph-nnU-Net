"""Configuration helpers shared by command-line tools and trainers."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping


def project_root() -> Path:
    configured = os.environ.get("ANATOGRAPH_PROJECT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required. Install the project with: pip install -e .") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return loaded


def dump_yaml(data: Mapping[str, Any], path: Path) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required. Install the project with: pip install -e .") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(data), handle, sort_keys=False)


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return loaded


def dump_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(data), handle, indent=2, sort_keys=True)
        handle.write("\n")


def parse_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def parse_int_tuple(value: str, default: Iterable[int]) -> tuple[int, ...]:
    if not value:
        return tuple(default)
    parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not parsed:
        raise ValueError("Expected at least one comma-separated integer")
    return parsed


@dataclass(frozen=True)
class AnatoGraphSettings:
    enable_fclf: bool = True
    enable_bmgc: bool = True
    enable_ftnr: bool = True
    enable_cagr: bool = False
    dataset_key: str = "avt"
    factor_channels: int = 16
    hidden_channels: int = 24
    refinement_crops: int = 4
    refinement_crop_size: tuple[int, int, int] = (48, 48, 48)
    skeleton_iterations: int = 5
    factor_weight: float = 0.25
    graph_weight: float = 0.10
    surface_weight: float = 0.10
    refinement_weight: float = 0.50
    cagr_hidden_channels: int = 32
    cagr_graph_steps: int = 2
    cagr_max_residual: float = 2.0
    cagr_weight: float = 0.25
    cagr_identity_weight: float = 0.10
    cagr_confidence_threshold: float = 0.80
    trigger_mode: str = "combined"
    topology_loss: str = "bmgc"

    @classmethod
    def from_env(cls) -> "AnatoGraphSettings":
        modules = {item.strip().lower() for item in os.environ.get("ANATOGRAPH_MODULES", "fclf,bmgc,ftnr").split(",")}
        return cls(
            enable_fclf="fclf" in modules,
            enable_bmgc="bmgc" in modules,
            enable_ftnr="ftnr" in modules,
            enable_cagr="cagr" in modules,
            dataset_key=os.environ.get("ANATOGRAPH_DATASET_KEY", "avt").lower(),
            factor_channels=int(os.environ.get("ANATOGRAPH_FACTOR_CHANNELS", "16")),
            hidden_channels=int(os.environ.get("ANATOGRAPH_HIDDEN_CHANNELS", "24")),
            refinement_crops=int(os.environ.get("ANATOGRAPH_REFINEMENT_CROPS", "4")),
            refinement_crop_size=parse_int_tuple(
                os.environ.get("ANATOGRAPH_REFINEMENT_CROP_SIZE", "48,48,48"), (48, 48, 48)
            ),
            skeleton_iterations=int(os.environ.get("ANATOGRAPH_SKELETON_ITERATIONS", "5")),
            factor_weight=float(os.environ.get("ANATOGRAPH_FACTOR_WEIGHT", "0.25")),
            graph_weight=float(os.environ.get("ANATOGRAPH_GRAPH_WEIGHT", "0.10")),
            surface_weight=float(os.environ.get("ANATOGRAPH_SURFACE_WEIGHT", "0.10")),
            refinement_weight=float(os.environ.get("ANATOGRAPH_REFINEMENT_WEIGHT", "0.50")),
            cagr_hidden_channels=int(os.environ.get("ANATOGRAPH_CAGR_HIDDEN_CHANNELS", "32")),
            cagr_graph_steps=int(os.environ.get("ANATOGRAPH_CAGR_GRAPH_STEPS", "2")),
            cagr_max_residual=float(os.environ.get("ANATOGRAPH_CAGR_MAX_RESIDUAL", "2.0")),
            cagr_weight=float(os.environ.get("ANATOGRAPH_CAGR_WEIGHT", "0.25")),
            cagr_identity_weight=float(os.environ.get("ANATOGRAPH_CAGR_IDENTITY_WEIGHT", "0.10")),
            cagr_confidence_threshold=float(
                os.environ.get("ANATOGRAPH_CAGR_CONFIDENCE_THRESHOLD", "0.80")
            ),
            trigger_mode=os.environ.get("ANATOGRAPH_TRIGGER_MODE", "combined").lower(),
            topology_loss=os.environ.get("ANATOGRAPH_TOPOLOGY_LOSS", "bmgc").lower(),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def export_to_env(self) -> None:
        enabled = []
        if self.enable_fclf:
            enabled.append("fclf")
        if self.enable_bmgc:
            enabled.append("bmgc")
        if self.enable_ftnr:
            enabled.append("ftnr")
        if self.enable_cagr:
            enabled.append("cagr")
        os.environ["ANATOGRAPH_MODULES"] = ",".join(enabled)
        os.environ["ANATOGRAPH_DATASET_KEY"] = self.dataset_key
        os.environ["ANATOGRAPH_FACTOR_CHANNELS"] = str(self.factor_channels)
        os.environ["ANATOGRAPH_HIDDEN_CHANNELS"] = str(self.hidden_channels)
        os.environ["ANATOGRAPH_REFINEMENT_CROPS"] = str(self.refinement_crops)
        os.environ["ANATOGRAPH_REFINEMENT_CROP_SIZE"] = ",".join(str(v) for v in self.refinement_crop_size)
        os.environ["ANATOGRAPH_SKELETON_ITERATIONS"] = str(self.skeleton_iterations)
        os.environ["ANATOGRAPH_FACTOR_WEIGHT"] = str(self.factor_weight)
        os.environ["ANATOGRAPH_GRAPH_WEIGHT"] = str(self.graph_weight)
        os.environ["ANATOGRAPH_SURFACE_WEIGHT"] = str(self.surface_weight)
        os.environ["ANATOGRAPH_REFINEMENT_WEIGHT"] = str(self.refinement_weight)
        os.environ["ANATOGRAPH_CAGR_HIDDEN_CHANNELS"] = str(self.cagr_hidden_channels)
        os.environ["ANATOGRAPH_CAGR_GRAPH_STEPS"] = str(self.cagr_graph_steps)
        os.environ["ANATOGRAPH_CAGR_MAX_RESIDUAL"] = str(self.cagr_max_residual)
        os.environ["ANATOGRAPH_CAGR_WEIGHT"] = str(self.cagr_weight)
        os.environ["ANATOGRAPH_CAGR_IDENTITY_WEIGHT"] = str(self.cagr_identity_weight)
        os.environ["ANATOGRAPH_CAGR_CONFIDENCE_THRESHOLD"] = str(self.cagr_confidence_threshold)
        os.environ["ANATOGRAPH_TRIGGER_MODE"] = self.trigger_mode
        os.environ["ANATOGRAPH_TOPOLOGY_LOSS"] = self.topology_loss
