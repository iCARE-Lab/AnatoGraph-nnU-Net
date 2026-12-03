#!/usr/bin/env python3
"""Paired tests, bootstrap confidence intervals, and Holm correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def holm_adjust(p_values):
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    total = len(p_values)
    for rank, (index, p_value) in enumerate(indexed):
        candidate = min(1.0, (total - rank) * p_value)
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--proposed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", default="macro_dsc,macro_nsd,macro_hd95_mm")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lower-is-better", default="macro_hd95_mm,fragmentation_excess")
    parser.add_argument("--pair-columns", default="case_id", help="Comma-separated pairing keys, e.g. case_id,seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import numpy as np
        import pandas as pd
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise RuntimeError("numpy, pandas, and scipy are required") from exc
    baseline = pd.read_csv(args.baseline)
    proposed = pd.read_csv(args.proposed)
    pair_columns = [value.strip() for value in args.pair_columns.split(",") if value.strip()]
    merged = baseline.merge(proposed, on=pair_columns, suffixes=("_baseline", "_proposed"), validate="one_to_one")
    metrics = [value.strip() for value in args.metrics.split(",") if value.strip()]
    lower_is_better = {value.strip() for value in args.lower_is_better.split(",") if value.strip()}
    rng = np.random.default_rng(args.seed)
    rows = []
    p_values = []
    for metric in metrics:
        first = pd.to_numeric(merged[f"{metric}_baseline"], errors="coerce").to_numpy()
        second = pd.to_numeric(merged[f"{metric}_proposed"], errors="coerce").to_numpy()
        valid = np.isfinite(first) & np.isfinite(second)
        first, second = first[valid], second[valid]
        if len(first) == 0:
            raise ValueError(f"No finite paired values for {metric}")
        raw_difference = second - first
        improvement = -raw_difference if metric in lower_is_better else raw_difference
        samples = rng.integers(0, len(improvement), size=(args.bootstrap_samples, len(improvement)))
        bootstrap_means = improvement[samples].mean(axis=1)
        if np.allclose(improvement, 0):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(second, first, alternative="two-sided", zero_method="wilcox")
        p_values.append(float(p_value))
        rows.append(
            {
                "metric": metric,
                "n": len(improvement),
                "baseline_mean": float(first.mean()),
                "proposed_mean": float(second.mean()),
                "direction": "lower_is_better" if metric in lower_is_better else "higher_is_better",
                "raw_proposed_minus_baseline": float(raw_difference.mean()),
                "mean_improvement": float(improvement.mean()),
                "median_improvement": float(np.median(improvement)),
                "ci95_low": float(np.percentile(bootstrap_means, 2.5)),
                "ci95_high": float(np.percentile(bootstrap_means, 97.5)),
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
                "wins": int((improvement > 0).sum()),
                "ties": int((improvement == 0).sum()),
                "losses": int((improvement < 0).sum()),
                "standardized_effect": float(improvement.mean() / improvement.std(ddof=1))
                if len(improvement) > 1 and improvement.std(ddof=1) > 0
                else 0.0,
            }
        )
    adjusted = holm_adjust(p_values)
    for row, value in zip(rows, adjusted):
        row["holm_adjusted_p"] = value
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "paired_tests.csv", index=False)
    (args.output / "analysis_metadata.json").write_text(
        json.dumps(
            {
                "baseline": str(args.baseline),
                "proposed": str(args.proposed),
                "paired_cases": len(merged),
                "pair_columns": pair_columns,
                "bootstrap_samples": args.bootstrap_samples,
                "seed": args.seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
