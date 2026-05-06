# Anonymization notes

This repository is prepared for double-blind review.

- No author names, affiliations, institutional email addresses, or personal local paths are intentionally included.
- Raw datasets are not redistributed.
- External public datasets are referenced only by dataset names and expected layout.
- Code and artifacts are provided under anonymous project naming.
- Cluster job scripts, logs, generated command manifests, and local runtime state are excluded.

Before submission, run:

```bash
python scripts/check_anonymity.py
```

The check searches for common local-path, affiliation, author-identifying,
personal workflow, and generated runtime-file patterns. It intentionally fails
on packaging by-products such as `.DS_Store`, `__pycache__`, and `.pyc` files;
remove those generated files before creating the final archive.
