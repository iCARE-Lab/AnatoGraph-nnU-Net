"""Canonical dataset identifiers and expected official label names."""

from collections import OrderedDict
import re


DATASET_SPECS = {
    "aortaseg24": {
        "id": 501,
        "name": "Dataset501_AortaSeg24",
        "channel": "CT",
        "labels": OrderedDict(
            [
                ("background", 0),
                ("zone_0", 1),
                ("innominate_artery", 2),
                ("zone_1", 3),
                ("left_common_carotid_artery", 4),
                ("zone_2", 5),
                ("left_subclavian_artery", 6),
                ("zone_3", 7),
                ("zone_4", 8),
                ("zone_5", 9),
                ("zone_6", 10),
                ("celiac_artery", 11),
                ("zone_7", 12),
                ("superior_mesenteric_artery", 13),
                ("zone_8", 14),
                ("right_renal_artery", 15),
                ("left_renal_artery", 16),
                ("zone_9", 17),
                ("right_common_iliac_artery", 18),
                ("left_common_iliac_artery", 19),
                ("right_internal_iliac_artery", 20),
                ("left_internal_iliac_artery", 21),
                ("right_external_iliac_artery", 22),
                ("left_external_iliac_artery", 23),
            ]
        ),
    },
    "avt": {
        "id": 502,
        "name": "Dataset502_SEGA_AVT",
        "channel": "CT",
        "labels": OrderedDict([("background", 0), ("vascular_tree", 1)]),
    },
    "imagetbad": {
        "id": 503,
        "name": "Dataset503_ImageTBAD",
        "channel": "CT",
        "labels": OrderedDict(
            [("background", 0), ("true_lumen", 1), ("false_lumen", 2), ("false_lumen_thrombus", 3)]
        ),
    },
    "btcv": {
        "id": 504,
        "name": "Dataset504_BTCV",
        "channel": "CT",
        "labels": OrderedDict(
            [
                ("background", 0),
                ("spleen", 1),
                ("right_kidney", 2),
                ("left_kidney", 3),
                ("gallbladder", 4),
                ("esophagus", 5),
                ("liver", 6),
                ("stomach", 7),
                ("aorta", 8),
                ("inferior_vena_cava", 9),
                ("portal_and_splenic_veins", 10),
                ("pancreas", 11),
                ("right_adrenal_gland", 12),
                ("left_adrenal_gland", 13),
            ]
        ),
    },
}


def dataset_spec(key: str):
    normalized = key.lower()
    if normalized not in DATASET_SPECS:
        raise KeyError(f"Unknown dataset key {key!r}; expected one of {sorted(DATASET_SPECS)}")
    return DATASET_SPECS[normalized]


def sanitize_case_id(value: str) -> str:
    """Return the single case-ID spelling used by audits, splits, and conversion."""

    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    return cleaned[:-5] if cleaned.endswith("_0000") else cleaned
