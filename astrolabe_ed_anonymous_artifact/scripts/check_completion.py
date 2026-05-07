#!/usr/bin/env python3
"""Check completion by parsing --output paths from manifest commands."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


OUTPUT_RE = re.compile(r"--output\s+(\S+)")


def path_from_command(cmd: str) -> Path | None:
    match = OUTPUT_RE.search(cmd)
    if not match:
        return None
    return Path(match.group(1))


def check_manifest(path: Path, root: Path) -> tuple[int, int, list[str]]:
    total = 0
    done = 0
    missing: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cmd = line.strip()
        if not cmd:
            continue
        rel = path_from_command(cmd)
        if rel is None:
            continue
        total += 1
        candidate = (root / rel).resolve() if not rel.is_absolute() else rel
        if candidate.exists() and (any(candidate.iterdir()) if candidate.is_dir() else True):
            done += 1
        else:
            missing.append(cmd)
    return done, total, missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Repo root or cluster-kit root")
    parser.add_argument("--manifests", default="manifests")
    parser.add_argument("--show-missing", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    manifests = root / args.manifests
    grand_done = 0
    grand_total = 0
    for manifest in sorted(manifests.glob("*.txt")):
        done, total, missing = check_manifest(manifest, root)
        grand_done += done
        grand_total += total
        pct = 0.0 if total == 0 else 100.0 * done / total
        print(f"{manifest.name}: {done}/{total} completed ({pct:.1f}%)")
        if args.show_missing and missing:
            for cmd in missing[:10]:
                print("  MISSING:", cmd)
    overall = 0.0 if grand_total == 0 else 100.0 * grand_done / grand_total
    print(f"OVERALL: {grand_done}/{grand_total} completed ({overall:.1f}%)")


if __name__ == "__main__":
    main()
