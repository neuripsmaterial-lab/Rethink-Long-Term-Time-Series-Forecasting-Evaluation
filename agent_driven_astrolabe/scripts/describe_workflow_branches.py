#!/usr/bin/env python3
"""Render the ASTROLABE evaluation-layer branch matrix as Markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def render(config: dict) -> str:
    axes = config["axes"]
    branches = config["branches"]
    lines = [
        "# ASTROLABE Evaluation-Layer Branches",
        "",
        "The protocol has two independent axes.",
        "",
        "| Axis | Option | Meaning |",
        "| --- | --- | --- |",
    ]
    for axis_name, options in axes.items():
        for option_id, option in options.items():
            lines.append(f"| `{axis_name}` | `{option_id}` ({option['label']}) | {option['meaning']} |")

    lines.extend(
        [
            "",
            "## Branch Matrix",
            "",
            "| Branch | Driver | Execution depth | Review default | Human gate | Agent role | Claim boundary |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for branch in branches:
        default = "yes" if branch.get("review_default") else "no"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{branch['id']}`",
                    f"`{branch['driver']}`",
                    f"`{branch['execution_depth']}`",
                    default,
                    branch["human_gate"],
                    branch["agent_role"],
                    branch["claim_boundary"],
                ]
            )
            + " |"
        )

    lines.extend(["", "## Entrypoints", ""])
    for branch in branches:
        lines.append(f"### `{branch['id']}`")
        lines.append("")
        lines.append(branch["purpose"])
        lines.append("")
        for command in branch["entrypoints"]:
            lines.append(f"- `{command}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(root / "configs" / "workflow_branches.json"))
    parser.add_argument("--out", default="../reproduced_outputs/agent_workflow_demo/workflow_branches.md")
    args = parser.parse_args()

    out = root / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(load_config(Path(args.config))), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
