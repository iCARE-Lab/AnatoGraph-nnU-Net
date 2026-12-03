#!/usr/bin/env python3
"""Apply precommitted go/no-go rules to the E18 AortaSeg24 pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e02", type=Path, required=True)
    parser.add_argument("--e10", type=Path, required=True)
    parser.add_argument("--e18", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_summary(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["metric"]: float(row["mean"]) for row in csv.DictReader(handle)}


def load_paired_dsc(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matches = [row for row in rows if row["metric"] == "macro_dsc"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one macro_dsc row in {path}, found {len(matches)}")
    return matches[0]


def main() -> None:
    args = parse_args()
    e02 = load_summary(args.e02)
    e10 = load_summary(args.e10)
    e18 = load_summary(args.e18)
    paired = load_paired_dsc(args.paired)

    dsc_gain = e18["macro_dsc"] - e10["macro_dsc"]
    checks = {
        "minimum_dsc_gain_0p003": dsc_gain >= 0.003,
        "beats_e02_macro_dsc": e18["macro_dsc"] >= e02["macro_dsc"],
        "nsd_preserved": e18["macro_nsd"] >= e10["macro_nsd"] - 0.002,
        "cldice_preserved": e18["foreground_cldice"] >= e10["foreground_cldice"] - 0.001,
        "hd95_not_materially_worse": e18["macro_hd95_mm"] <= e10["macro_hd95_mm"] + 0.5,
        "fragmentation_advantage_preserved": (e18["fragmentation_excess"] <= e10["fragmentation_excess"] + 0.25),
    }
    ci95_low = float(paired["ci95_low"])
    adjusted_p = float(paired["holm_adjusted_p"])
    strong = (
        all(checks.values())
        and dsc_gain >= 0.005
        and e18["macro_dsc"] >= 0.790
        and ci95_low > 0.0
        and adjusted_p < 0.05
    )
    if strong:
        decision = "strong_continue"
    elif all(checks.values()):
        decision = "continue"
    else:
        decision = "stop_or_redesign"

    report = {
        "decision": decision,
        "precommitted_rules": checks,
        "macro_dsc": {
            "e02": e02["macro_dsc"],
            "e10": e10["macro_dsc"],
            "e18": e18["macro_dsc"],
            "e18_minus_e10": dsc_gain,
            "paired_ci95_low": ci95_low,
            "holm_adjusted_p": adjusted_p,
        },
        "e18_metrics": e18,
        "interpretation": (
            "Advance to three seeds and ablations only for continue/strong_continue; "
            "do not tune on the official test set."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
