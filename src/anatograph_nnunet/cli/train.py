"""Programmatic nnU-Net training runner that supports the external trainer class."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from anatograph_nnunet.utils.config import load_yaml, project_root
from anatograph_nnunet.utils.provenance import environment_snapshot, git_commit
from anatograph_nnunet.utils.reproducibility import seed_everything


DATASET_NAMES = {
    "aortaseg24": "Dataset501_AortaSeg24",
    "avt": "Dataset502_SEGA_AVT",
    "imagetbad": "Dataset503_ImageTBAD",
    "btcv": "Dataset504_BTCV",
    "joint": "Dataset505_AnatoGraphJoint",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one AnatoGraph/nnU-Net experiment fold.")
    parser.add_argument("--experiment", required=True, help="Experiment ID, for example E02 or E10")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_NAMES))
    parser.add_argument("--fold", choices=("0", "1", "2", "3", "4"), default="0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--configuration", default="3d_fullres")
    parser.add_argument("--plans", default=None, help="Override plans identifier")
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--pretrained-weights", type=Path)
    parser.add_argument("--continue-training", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--label-fraction", type=float, default=1.0)
    parser.add_argument("--trigger-mode", choices=("entropy", "graph", "surface", "combined"))
    parser.add_argument("--topology-loss", choices=("dice_ce", "cldice", "skeleton_recall", "bmgc"))
    parser.add_argument("--refinement-crops", type=int)
    parser.add_argument("--num-epochs", type=int, help="Override the nnU-Net training epoch count.")
    parser.add_argument(
        "--freeze-base-for-cagr",
        action="store_true",
        help="Train only the new class-aware graph refiner while preserving the loaded E10 model.",
    )
    parser.add_argument(
        "--initial-lr",
        type=float,
        help="Override nnU-Net's initial learning rate; useful for stable joint-to-task fine-tuning.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve and record the run without importing nnU-Net")
    return parser.parse_args()


def experiment_definition(root: Path, experiment_id: str) -> Dict[str, Any]:
    matrix = load_yaml(root / "configs/experiments/experiment_matrix.yaml")
    for experiment in matrix["experiments"]:
        if experiment["id"].upper() == experiment_id.upper():
            return experiment
    raise ValueError(f"Unknown experiment ID: {experiment_id}")


def configure_environment(experiment: Dict[str, Any], args: argparse.Namespace) -> None:
    modules = experiment.get("modules", {})
    enabled = [name for name in ("fclf", "bmgc", "ftnr", "cagr") if modules.get(name, False)]
    os.environ["ANATOGRAPH_MODULES"] = ",".join(enabled)
    os.environ["ANATOGRAPH_SEED"] = str(args.seed)
    os.environ["ANATOGRAPH_LABEL_FRACTION"] = str(args.label_fraction)
    os.environ["ANATOGRAPH_DATASET_KEY"] = args.dataset
    os.environ["nnUNet_compile"] = "false"
    trigger_mode = args.trigger_mode or experiment.get("trigger_mode")
    if not trigger_mode and modules.get("ftnr", False) and not modules.get("bmgc", False):
        trigger_mode = "entropy"
    os.environ["ANATOGRAPH_TRIGGER_MODE"] = trigger_mode or "combined"
    os.environ["ANATOGRAPH_TOPOLOGY_LOSS"] = args.topology_loss or experiment.get("topology_loss", "bmgc")
    if args.refinement_crops is not None:
        os.environ["ANATOGRAPH_REFINEMENT_CROPS"] = str(args.refinement_crops)
    if args.num_epochs is not None:
        if args.num_epochs <= 0:
            raise ValueError("--num-epochs must be positive")
        os.environ["ANATOGRAPH_NUM_EPOCHS"] = str(args.num_epochs)
    os.environ["ANATOGRAPH_FREEZE_BASE_FOR_CAGR"] = "true" if args.freeze_base_for_cagr else "false"
    if args.initial_lr is not None:
        if args.initial_lr <= 0:
            raise ValueError("--initial-lr must be positive")
        os.environ["ANATOGRAPH_INITIAL_LR"] = str(args.initial_lr)


def make_run_id(
    args: argparse.Namespace, dataset: str = None, experiment: str = None, include_variants: bool = True
) -> str:
    parts = [
        (experiment or args.experiment).lower(),
        dataset or args.dataset,
        args.configuration,
        f"fold{args.fold}",
        f"seed{args.seed}",
    ]
    if include_variants:
        if args.label_fraction != 1.0:
            parts.append(f"lf{int(round(args.label_fraction * 100)):03d}")
        if args.trigger_mode:
            parts.append(f"trigger-{args.trigger_mode}")
        if args.topology_loss:
            parts.append(f"topology-{args.topology_loss}")
        if args.refinement_crops is not None:
            parts.append(f"crops{args.refinement_crops}")
        if args.initial_lr is not None:
            parts.append(f"lr{args.initial_lr:g}")
        if args.num_epochs is not None:
            parts.append(f"epochs{args.num_epochs}")
        if args.freeze_base_for_cagr:
            parts.append("freeze-base")
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", "_".join(parts))


def model_directory(
    results_root: Path, run_id: str, dataset_name: str, trainer_name: str, plans: str, configuration: str
) -> Path:
    return results_root / "runs" / run_id / dataset_name / f"{trainer_name}__{plans}__{configuration}"


def default_joint_checkpoint(args: argparse.Namespace, plans: str, experiment: Dict[str, Any]) -> Path:
    results_root = Path(os.environ["nnUNet_results"]).resolve()
    source_experiment = str(experiment.get("pretrained_from", args.experiment))
    source_run_id = make_run_id(args, dataset="joint", experiment=source_experiment, include_variants=False)
    source_model = model_directory(
        results_root,
        source_run_id,
        DATASET_NAMES["joint"],
        "nnUNetTrainerAnatoGraph",
        plans,
        args.configuration,
    )
    return (
        source_model
        / f"fold_{args.fold}"
        / "checkpoint_final.pth"
    )


def run(args: argparse.Namespace) -> None:
    root = project_root()
    experiment = experiment_definition(root, args.experiment)
    if experiment.get("action") or args.experiment.upper() in {"E12", "E13", "E14", "E15", "E16", "E17"}:
        if args.experiment.upper() not in {"E12", "E13", "E14", "E16"}:
            raise ValueError(f"{args.experiment} is an analysis/preparation experiment, not a direct training run")
    configure_environment(experiment, args)
    seed_everything(args.seed)

    dataset_name = DATASET_NAMES[args.dataset]
    custom = any(experiment.get("modules", {}).values()) or args.label_fraction < 1.0
    plans_identifier = args.plans or (
        "nnUNetPlans" if args.experiment.upper() == "E01" else "nnUNetResEncUNetLPlans"
    )
    if args.dataset == "joint" and not experiment.get("joint_pretraining", False):
        raise ValueError(f"{args.experiment} does not define joint pretraining")

    pretrained = args.pretrained_weights
    uses_joint_checkpoint = experiment.get("joint_pretraining", False) or experiment.get("pretrained_from")
    if args.dataset != "joint" and uses_joint_checkpoint and pretrained is None:
        pretrained = default_joint_checkpoint(args, plans_identifier, experiment)
        if not pretrained.is_file() and not args.dry_run:
            raise FileNotFoundError(
                f"Joint checkpoint not found: {pretrained}. Train --dataset joint for this experiment and fold first."
            )

    run_id = make_run_id(args)
    run_dir = root / "results/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "run_summary.json"
    if summary_path.is_file() and not (args.continue_training or args.validation_only or args.dry_run):
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("status") == "completed":
            raise FileExistsError(
                f"Completed run {run_id} already exists. Use a new seed/variant or --validation-only; "
                "it will not be overwritten."
            )
    canonical_results_root = Path(os.environ["nnUNet_results"]).resolve()
    trainer_name = "nnUNetTrainerAnatoGraph" if custom else "nnUNetTrainer"
    trained_model_dir = model_directory(
        canonical_results_root, run_id, dataset_name, trainer_name, plans_identifier, args.configuration
    )
    resolved = {
        "run_id": run_id,
        "experiment": experiment,
        "dataset": dataset_name,
        "fold": args.fold,
        "seed": args.seed,
        "configuration": args.configuration,
        "plans": plans_identifier,
        "custom_trainer": custom,
        "pretrained_weights": str(pretrained) if pretrained else None,
        "initial_lr": args.initial_lr,
        "num_epochs": args.num_epochs,
        "freeze_base_for_cagr": args.freeze_base_for_cagr,
        "model_directory": str(trained_model_dir),
        "environment_overrides": {key: value for key, value in os.environ.items() if key.startswith("ANATOGRAPH_")},
    }
    (run_dir / "config_resolved.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    (run_dir / "environment.json").write_text(
        json.dumps(environment_snapshot(root), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "git_commit.txt").write_text(git_commit(root) + "\n", encoding="utf-8")
    print(json.dumps(resolved, indent=2))
    if args.dry_run:
        summary_path.write_text(
            json.dumps({"status": "resolved", "run_id": run_id, "model_directory": str(trained_model_dir)}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return

    # Each experiment/seed/variant gets its own nnU-Net results root. This avoids
    # checkpoint collisions while preserving nnU-Net's standard inner layout.
    os.environ["nnUNet_results"] = str(canonical_results_root / "runs" / run_id)

    try:
        import torch
        from batchgenerators.utilities.file_and_folder_operations import load_json
        from nnunetv2.run.load_pretrained_weights import load_pretrained_weights
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
    except ImportError as exc:
        raise RuntimeError("Training dependencies are missing. Run scripts/setup_env.sh first.") from exc

    preprocessed_root = Path(os.environ["nnUNet_preprocessed"])
    dataset_name = maybe_convert_to_dataset_name(dataset_name)
    dataset_folder = preprocessed_root / dataset_name
    plans_path = dataset_folder / f"{plans_identifier}.json"
    if not plans_path.is_file():
        raise FileNotFoundError(f"Missing plans file: {plans_path}. Run nnUNetv2_plan_and_preprocess first.")
    plans = load_json(str(plans_path))
    plans["continue_training"] = args.continue_training
    dataset_json = load_json(str(dataset_folder / "dataset.json"))
    device = torch.device(args.device)

    if custom:
        from anatograph_nnunet.trainers.nnunet_trainer_anatograph import nnUNetTrainerAnatoGraph

        trainer_class = nnUNetTrainerAnatoGraph
    else:
        trainer_class = nnUNetTrainer
    trainer = trainer_class(plans, args.configuration, int(args.fold), dataset_json, device=device)
    if not trainer.was_initialized:
        trainer.initialize()
    if pretrained:
        if custom:
            from anatograph_nnunet.utils.pretrained import load_anatograph_pretrained_weights

            transfer_report = load_anatograph_pretrained_weights(trainer.network, pretrained, verbose=True)
            (run_dir / "pretrained_transfer_report.json").write_text(
                json.dumps(transfer_report, indent=2) + "\n", encoding="utf-8"
            )
        else:
            load_pretrained_weights(trainer.network, str(pretrained), verbose=True)
    if args.continue_training or args.validation_only:
        checkpoint_name = "checkpoint_final.pth" if args.validation_only else "checkpoint_latest.pth"
        checkpoint = Path(trainer.output_folder) / checkpoint_name
        if not checkpoint.is_file() and args.continue_training:
            checkpoint = Path(trainer.output_folder) / "checkpoint_final.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Requested checkpoint not found: {checkpoint}")
        trainer.load_checkpoint(str(checkpoint))
    try:
        if not args.validation_only:
            trainer.run_training()
        if args.dataset != "joint":
            trainer.perform_actual_validation(args.save_probabilities)
    except Exception as exc:
        summary_path.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "run_id": run_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise
    summary_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "run_id": run_id,
                "model_directory": str(trained_model_dir),
                "checkpoint": str(trained_model_dir / f"fold_{args.fold}" / "checkpoint_final.pth"),
                "finished_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
