#!/usr/bin/env python3
"""Combine metric summaries into CSV, Markdown, and LaTeX tables."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="NAME=metric_summary.csv; repeat as needed")
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--metrics", default="macro_dsc,macro_nsd,macro_hd95_mm")
    args = parser.parse_args()
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required") from exc
    requested = [value.strip() for value in args.metrics.split(",") if value.strip()]
    rows = []
    for item in args.input:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH, got {item}")
        name, path = item.split("=", 1)
        summary = pd.read_csv(path).set_index("metric")
        row = {"method": name}
        for metric in requested:
            if metric not in summary.index:
                row[metric] = "NA"
            else:
                values = summary.loc[metric]
                row[metric] = f"{values['mean']:.4f} ± {values['std']:.4f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_prefix.with_suffix(".csv"), index=False)
    args.output_prefix.with_suffix(".md").write_text(table.to_markdown(index=False) + "\n", encoding="utf-8")
    args.output_prefix.with_suffix(".tex").write_text(
        table.to_latex(index=False, escape=True, caption="Segmentation performance.", label="tab:performance"),
        encoding="utf-8",
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
