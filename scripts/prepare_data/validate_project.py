#!/usr/bin/env python3
"""Validate repository layout and Python syntax."""

import argparse
import ast
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    root = parser.parse_args().root.resolve()
    required = [
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "configs/datasets",
        "configs/labels",
        "configs/experiments/experiment_matrix.yaml",
        "datasets/splits/benchmark_partitions.json",
        "scripts/prepare_all.sh",
        "src/anatograph_nnunet",
    ]
    errors = [f"missing:{rel}" for rel in required if not (root / rel).exists()]
    py_files = [
        p for folder in ("src", "scripts", "tests")
        for p in sorted((root / folder).rglob("*.py"))
        if not p.name.startswith("._")
    ]
    for path in py_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append(f"syntax:{path.relative_to(root)}:{exc}")
    print(json.dumps({"root": str(root), "python_files": len(py_files), "ok": not errors, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 2)


if __name__ == "__main__":
    main()
