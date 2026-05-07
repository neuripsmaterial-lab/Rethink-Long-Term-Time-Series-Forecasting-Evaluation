#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.analysis import load_table_tree, metamer_candidates  # noqa: E402
from audit_loss_bench.utils import ensure_dir, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    metrics = load_table_tree(args.root, "metrics_agg.csv")
    metrics = metrics[metrics["panel"].isin(["real_audit", "loss_audit_real", "modern_sanity"])] if not metrics.empty else metrics
    result = metamer_candidates(metrics, args.anchor, top_k=args.top_k)
    out = ensure_dir(args.output)
    result.to_csv(out / "metamers.csv", index=False)
    write_json(out / "summary.json", {"anchor": args.anchor, "rows": len(result)})
    print(out)


if __name__ == "__main__":
    main()
