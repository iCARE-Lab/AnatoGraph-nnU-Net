#!/usr/bin/env python3
"""Download and verify AnatoGraph-nnU-Net checkpoints from GitHub Releases."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import tempfile
import shutil
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs/checkpoints_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available models and sizes.")
    parser.add_argument("--model", nargs="+", help="Model ID(s) to download, e.g. E10_SEGA_AVT E10_AortaSeg24.")
    parser.add_argument("--all", action="store_true", help="Download all 10 released models (50 folds).")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4], choices=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints", help="Target directory.")
    parser.add_argument(
        "--archive-dir", type=Path, default=None,
        help="Use local checkpoint archives instead of downloading."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    models = manifest["models"]

    if args.list or (not args.model and not args.all):
        print(f"Available models from {manifest['repository']} ({manifest['release_tag']}):\n")
        for mid, info in models.items():
            total_gb = sum(f["size_mb"] for f in info["folds"]) / 1024.0
            print(f"  {mid:<22} | 5 folds ({total_gb:.2f} GiB) | {info['description']}")
        return

    selected = list(models.keys()) if args.all else args.model
    for mid in selected:
        if mid not in models:
            raise SystemExit(f"Unknown model '{mid}'. Run with --list to see valid model IDs.")

    base_url = f"https://github.com/{manifest['repository']}/releases/download/{manifest['release_tag']}"
    args.output.mkdir(parents=True, exist_ok=True)

    for mid in selected:
        info = models[mid]
        for fold_entry in info["folds"]:
            if fold_entry["fold"] not in args.folds:
                continue
            fold = fold_entry["fold"]
            asset = fold_entry["asset"]

            if asset != f"{mid}_fold{fold}.tar":
                raise RuntimeError(f"Unexpected asset name: {asset}")

            expected = {
                f"{mid}/dataset.json",
                f"{mid}/dataset_fingerprint.json",
                f"{mid}/plans.json",
                f"{mid}/fold_{fold}/checkpoint_final.pth",
            }

            if not mid.startswith("E02_"):
                expected.add(f"{mid}/anatograph_settings.json")

            with tempfile.TemporaryDirectory(dir=args.output) as temp:
                staging = Path(temp)

                if args.archive_dir is not None:
                    archive = args.archive_dir / asset
                    print(f"[LOCAL] {asset}")
                else:
                    archive = staging / asset
                    print(f"[DOWNLOAD] {asset}")
                    urllib.request.urlretrieve(
                        f"{base_url}/{asset}", archive
                    )

                actual_sha = sha256_file(archive)

                if actual_sha != fold_entry["sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch: {asset}")

                with tarfile.open(archive, "r") as tf:
                    members = tf.getmembers()
                    names = {m.name for m in members}

                    if names != expected or len(members) != len(expected):
                        raise RuntimeError(f"Unexpected archive contents: {asset}")

                    for member in members:
                        if not member.isfile():
                            raise RuntimeError(f"Unsafe member: {member.name}")

                        target = staging / member.name
                        target.parent.mkdir(parents=True, exist_ok=True)

                        with tf.extractfile(member) as source:
                            with target.open("wb") as destination:
                                shutil.copyfileobj(source, destination)

                # Install shared metadata before the checkpoint.
                ordered = sorted(expected, key=lambda n: n.endswith(".pth"))

                for name in ordered:
                    source = staging / name
                    target = args.output / name
                    target.parent.mkdir(parents=True, exist_ok=True)

                    if target.exists():
                        if sha256_file(source) != sha256_file(target):
                            raise RuntimeError(f"Existing file differs: {target}")
                    else:
                        os.replace(source, target)

                print(f"[OK] Verified and installed {mid}/fold_{fold}")



if __name__ == "__main__":
    main()
