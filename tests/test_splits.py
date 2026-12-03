import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "datasets/splits"


def test_locked_five_fold_splits_and_partitions():
    partitions = json.loads((SPLITS / "benchmark_partitions.json").read_text(encoding="utf-8"))
    expected_dev = {"aortaseg24": 80, "avt": 45, "imagetbad": 80, "btcv": 24}
    expected_test = {"aortaseg24": 20, "avt": 11, "imagetbad": 20, "btcv": 6}

    for key in expected_dev:
        dev_ids = {x["case_id"] for x in partitions[key]["development"]}
        test_ids = {x["case_id"] for x in partitions[key]["heldout_test"]}
        assert len(dev_ids) == expected_dev[key]
        assert len(test_ids) == expected_test[key]
        assert not (dev_ids & test_ids)

        folds = json.loads((SPLITS / f"{key}_5fold.json").read_text(encoding="utf-8"))
        assert len(folds) == 5
        val_seen = set()
        for fold in folds:
            tr, va = set(fold["train"]), set(fold["val"])
            assert not (tr & va)
            assert (tr | va) == dev_ids
            assert not (val_seen & va)
            val_seen.update(va)
        assert val_seen == dev_ids
