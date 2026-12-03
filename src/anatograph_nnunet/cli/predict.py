"""Prediction runner that reconstructs external AnatoGraph trainer checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from anatograph_nnunet.utils.config import AnatoGraphSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict with an nnU-Net or AnatoGraph trained-model folder.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--checkpoint", default="checkpoint_final.pth")
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--step-size", type=float, default=0.5)
    parser.add_argument("--disable-tta", action="store_true")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--npp", type=int, default=3)
    parser.add_argument("--nps", type=int, default=3)
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    try:
        import torch
        from batchgenerators.utilities.file_and_folder_operations import load_json
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    except ImportError as exc:
        raise RuntimeError("Prediction dependencies are missing. Run scripts/setup_env.sh first.") from exc

    model_dir = args.model_dir.resolve()
    folds = [int(value) if value != "all" else value for value in args.folds]
    first_checkpoint = torch.load(
        model_dir / f"fold_{folds[0]}" / args.checkpoint, map_location="cpu", weights_only=False
    )
    trainer_name = first_checkpoint.get("trainer_name", "nnUNetTrainer")
    device = torch.device(args.device)
    predictor = nnUNetPredictor(
        tile_step_size=args.step_size,
        use_gaussian=True,
        use_mirroring=not args.disable_tta,
        perform_everything_on_device=args.device == "cuda",
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )

    if trainer_name != "nnUNetTrainerAnatoGraph":
        predictor.initialize_from_trained_model_folder(str(model_dir), folds, args.checkpoint)
    else:
        settings_path = model_dir / "anatograph_settings.json"
        if not settings_path.is_file():
            raise FileNotFoundError(f"Missing AnatoGraph reconstruction settings: {settings_path}")
        settings = AnatoGraphSettings(**json.loads(settings_path.read_text(encoding="utf-8")))
        settings.export_to_env()
        os.environ["nnUNet_compile"] = "false"

        plans = load_json(str(model_dir / "plans.json"))
        dataset_json = load_json(str(model_dir / "dataset.json"))
        plans_manager = PlansManager(plans)
        configuration_name = first_checkpoint["init_args"]["configuration"]
        configuration_manager = plans_manager.get_configuration(configuration_name)
        num_inputs = determine_num_input_channels(plans_manager, configuration_manager, dataset_json)
        num_outputs = plans_manager.get_label_manager(dataset_json).num_segmentation_heads
        from anatograph_nnunet.trainers.nnunet_trainer_anatograph import nnUNetTrainerAnatoGraph

        network = nnUNetTrainerAnatoGraph.build_network_architecture(
            plans_manager,
            configuration_manager,
            num_inputs,
            num_outputs,
            enable_deep_supervision=False,
        )
        parameters = []
        for fold in folds:
            checkpoint = torch.load(
                model_dir / f"fold_{fold}" / args.checkpoint, map_location="cpu", weights_only=False
            )
            parameters.append(checkpoint["network_weights"])
        network.load_state_dict(parameters[0])
        network.to(device)
        network.eval()
        predictor.manual_initialization(
            network,
            plans_manager,
            configuration_manager,
            parameters,
            dataset_json,
            trainer_name,
            first_checkpoint.get("inference_allowed_mirroring_axes"),
        )

    args.output.mkdir(parents=True, exist_ok=True)
    predictor.predict_from_files(
        str(args.input),
        str(args.output),
        save_probabilities=args.save_probabilities,
        overwrite=args.overwrite,
        num_processes_preprocessing=args.npp,
        num_processes_segmentation_export=args.nps,
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
