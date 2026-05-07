from __future__ import annotations

import argparse
import re
from pathlib import Path


PATTERNS = [
    re.compile(r"(?:^|[\s='\":(])/(?:Users|home)/[^\s'\"<>:]+", re.IGNORECASE),
    re.compile(r"(?:^|[\s='\":(])[A-Z]:\\Users\\[^\\\s'\"<>:]+", re.IGNORECASE),
    re.compile(r"(?:^|[\s='\":(])~/(?:Desktop|Documents|Downloads|Projects|work|workspace)/[^\s'\"<>:]+", re.IGNORECASE),
    re.compile(r"(?:^|[\s='\":(])(?:Desktop|Documents|Downloads)/[^\s'\"<>:]+", re.IGNORECASE),
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE),
    re.compile(r"(?<!://)\b(?:[a-z0-9-]+\.)+ac\.[a-z]{2}\b", re.IGNORECASE),
    re.compile(r"\bGPT\s+Pro\b", re.IGNORECASE),
    re.compile(r"\bChatGPT\b", re.IGNORECASE),
    re.compile(r"gpt[_-]?pro[_-]?upload[_-]?pack", re.IGNORECASE),
    re.compile(r"上传包"),
    re.compile(r"上传版"),
]

FORBIDDEN_NAMES = {".DS_Store", "__pycache__", ".pytest_cache"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo"}

SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "reproduced_outputs",
}


def iter_text_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.name == "check_anonymity.py":
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".zip", ".gz"}:
            continue
        yield path


def iter_forbidden_paths(root: Path):
    for path in root.rglob("*"):
        if path.name in FORBIDDEN_NAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the artifact for common deanonymization strings.")
    parser.add_argument("--root", default=".", help="Repository root to scan.")
    args = parser.parse_args()

    root = Path(args.root)
    forbidden_paths = list(iter_forbidden_paths(root))
    if forbidden_paths:
        for path in forbidden_paths:
            print(f"Forbidden generated or local-runtime path: {path}")
        raise SystemExit(1)

    findings: list[tuple[Path, int, str]] = []
    for path in iter_text_files(root):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(lines, start=1):
            if any(pattern.search(line) for pattern in PATTERNS):
                findings.append((path, lineno, line.strip()))

    if findings:
        for path, lineno, text in findings:
            print(f"{path}:{lineno}: {text}")
        raise SystemExit(1)

    print("No configured deanonymization patterns found.")


if __name__ == "__main__":
    main()
