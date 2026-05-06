#!/usr/bin/env python3
"""Merge common result tables recursively into one directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TARGETS = ["metrics_long.csv", "metrics_agg.csv", "ranks.csv", "bootstrap_summary.csv"]


def merge_one(root: Path, output: Path, filename: str) -> None:
    frames = []
    for path in root.rglob(filename):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "_source_path" in df.columns:
            df["_source_path"] = str(path)
        else:
            df.insert(0, "_source_path", str(path))
        frames.append(df)
    if not frames:
        return
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output / filename, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    output = Path(args.output)
    for filename in TARGETS:
        merge_one(root, output, filename)
    print(f"Merged available result tables into {output}")


if __name__ == "__main__":
    main()
