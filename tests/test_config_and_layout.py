import os
from pathlib import Path

from anatograph_nnunet.label_space.observation import observation_indices
from anatograph_nnunet.utils.config import AnatoGraphSettings, parse_bool, parse_int_tuple
from anatograph_nnunet.utils.datasets import DATASET_SPECS, sanitize_case_id

ROOT = Path(__file__).resolve().parents[1]


def test_required_entrypoints_exist():
    required = [
        "LICENSE",
        "pyproject.toml",
        "scripts/env.sh",
        "scripts/setup_env.sh",
        "scripts/prepare_all.sh",
        "scripts/check_project.sh",
        "datasets/splits/benchmark_partitions.json",
    ]
    assert all((ROOT / rel).is_file() for rel in required)


def test_dataset_ids_and_case_sanitization():
    assert {spec["id"] for spec in DATASET_SPECS.values()} == {501, 502, 503, 504}
    assert sanitize_case_id("patient 01_0000") == "patient_01"
    assert DATASET_SPECS["aortaseg24"]["labels"]["right_renal_artery"] == 15
    assert DATASET_SPECS["aortaseg24"]["labels"]["left_renal_artery"] == 16
    assert DATASET_SPECS["avt"]["name"] == "Dataset502_SEGA_AVT"


def test_settings_parsers():
    assert parse_bool("yes") is True
    assert parse_int_tuple("8,16,24", ()) == (8, 16, 24)
    try:
        parse_bool("perhaps")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid boolean")
    prev = os.environ.get("ANATOGRAPH_MODULES")
    try:
        os.environ["ANATOGRAPH_MODULES"] = "fclf,ftnr"
        settings = AnatoGraphSettings.from_env()
        assert settings.enable_fclf and settings.enable_ftnr and not settings.enable_bmgc
    finally:
        if prev is None:
            os.environ.pop("ANATOGRAPH_MODULES", None)
        else:
            os.environ["ANATOGRAPH_MODULES"] = prev


def test_observation_operators_match_output_spaces():
    expected_classes = {"aortaseg24": 24, "avt": 2, "imagetbad": 4, "btcv": 14, "joint": 41}
    for dataset, classes in expected_classes.items():
        vocabulary, indices = observation_indices(dataset, classes)
        assert set(vocabulary) == {"structure", "region", "compartment"}
        assert all(len(values) == classes for values in indices.values())
