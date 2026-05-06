from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import write_csv_rows


def rows_for_card(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        card = json.load(handle)

    task_id = str(card["task_id"])
    dataset = str(card["data"]["dataset"])
    horizon = str(card["horizon"]["steps"])
    normalizations = card["protocol"].get("normalizations", ["train_frozen"])
    seeds = card["protocol"].get("seeds", [0])
    run_matrix = card["protocol"].get("run_matrix", [])

    rows: list[dict] = []
    for entry in run_matrix:
        model = entry["model"]
        losses = entry.get("losses", ["none"])
        for normalization in normalizations:
            for loss in losses:
                for seed in seeds:
                    rows.append(
                        {
                            "task_id": task_id,
                            "dataset": dataset,
                            "horizon": horizon,
                            "model": model,
                            "normalization": normalization,
                            "loss": loss,
                            "seed": seed,
                            "status": "planned",
                        }
                    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-cards", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    card_paths = sorted(Path(args.task_cards).glob("*.json"))
    if not card_paths:
        raise SystemExit(f"No task cards found in {args.task_cards}")

    rows: list[dict] = []
    for path in card_paths:
        rows.extend(rows_for_card(path))

    write_csv_rows(
        args.out,
        rows,
        ["task_id", "dataset", "horizon", "model", "normalization", "loss", "seed", "status"],
    )


if __name__ == "__main__":
    main()

