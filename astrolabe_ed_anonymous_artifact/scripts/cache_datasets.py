#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.data import summarize_dataset  # noqa: E402
from audit_loss_bench.utils import ensure_dir, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = ensure_dir(args.output)
    rows = []
    for dataset in args.datasets:
        summary = summarize_dataset(dataset, data_root=args.data_root)
        rows.append(summary)
        write_json(out / f"{dataset}_summary.json", summary)
    pd.DataFrame(rows).to_csv(out / "dataset_registry.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
