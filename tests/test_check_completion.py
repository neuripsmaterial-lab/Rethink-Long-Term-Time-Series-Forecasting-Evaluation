from __future__ import annotations

from pathlib import Path

from scripts.check_completion import check_manifest


def test_check_manifest_ignores_commands_without_output(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.txt"
    artifact = tmp_path / "artifacts" / "done"
    artifact.mkdir(parents=True)
    (artifact / "metrics.csv").write_text("metric,value\nmae,1.0\n", encoding="utf-8")
    manifest.write_text(
        "\n".join(
            [
                "python scripts/check_completion.py --root . --manifests manifests",
                "python scripts/run_real_supervised_panel.py --output artifacts/done",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    done, total, missing = check_manifest(manifest, tmp_path)

    assert done == 1
    assert total == 1
    assert missing == []
