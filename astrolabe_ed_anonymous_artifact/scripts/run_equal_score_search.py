#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.metrics import anchor_column, compute_metrics  # noqa: E402
from audit_loss_bench.synthetic import apply_distortion, distortion_grid, generate_regime  # noqa: E402
from audit_loss_bench.utils import ensure_dir, write_json  # noqa: E402


REGIMES = [
    "smooth_seasonal",
    "trend_dominant",
    "bursty_event_heavy",
    "intermittent",
    "heteroskedastic",
    "regime_break",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    anchor = anchor_column(args.anchor)
    rows = []
    for regime in REGIMES:
        y_true = generate_regime(regime, length=256, seed=0)
        history = y_true[:128]
        candidates = []
        for distortion, severity in distortion_grid():
            y_pred = apply_distortion(y_true, distortion, severity)
            metrics = compute_metrics(y_true, y_pred, history)
            candidates.append(
                {
                    "regime": regime,
                    "distortion": distortion,
                    "severity": severity,
                    **metrics,
                }
            )
        for left, right in itertools.combinations(candidates, 2):
            rows.append(
                {
                    "regime": regime,
                    "anchor_metric": anchor,
                    "left_label": f"{left['distortion']}@{left['severity']:.2f}",
                    "right_label": f"{right['distortion']}@{right['severity']:.2f}",
                    "anchor_diff": abs(float(left.get(anchor, 0.0)) - float(right.get(anchor, 0.0))),
                    "astrolabe_full_diff": abs(float(left["astrolabe_full"]) - float(right["astrolabe_full"])),
                    "left_astrolabe_full": float(left["astrolabe_full"]),
                    "right_astrolabe_full": float(right["astrolabe_full"]),
                }
            )

    result = pd.DataFrame(rows).sort_values(["anchor_diff", "astrolabe_full_diff"], ascending=[True, False]).head(args.top_k)
    out = ensure_dir(args.output)
    result.to_csv(out / "counterexamples.csv", index=False)
    write_json(out / "summary.json", {"anchor": anchor, "rows": len(result)})
    print(out)


if __name__ == "__main__":
    main()
