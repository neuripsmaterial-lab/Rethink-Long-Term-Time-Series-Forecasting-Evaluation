from __future__ import annotations

import json
from pathlib import Path

from scripts.assert_manuscript_claims import ROOT, check_claims


def test_claim_expectations_match_current_source_tables() -> None:
    failures = check_claims(ROOT / "paper_artifacts", ROOT / "configs" / "claim_expectations.json")

    assert failures == []


def test_claim_check_reports_changed_expectation(tmp_path: Path) -> None:
    expectations_path = ROOT / "configs" / "claim_expectations.json"
    expectations = json.loads(expectations_path.read_text(encoding="utf-8"))
    expectations["horizon_protocol"]["benchmark_grid_96_to_720"]["winner_changed"] = 99

    modified_expectations = tmp_path / "claim_expectations.json"
    modified_expectations.write_text(json.dumps(expectations), encoding="utf-8")

    failures = check_claims(ROOT / "paper_artifacts", modified_expectations)

    assert any("winner_changed" in failure for failure in failures)
