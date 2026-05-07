# Source Table Index

This directory contains compact reviewer-facing source tables for checking the
main manuscript claims. The tables are intended to be small enough to inspect
directly while preserving the numbers used by the released artifact.

The reviewer-facing source-of-record boundary is also documented in
`../../docs/source_of_record.md`.

## Scope

- The CSV files are derived from direct experiment outputs used for the real
  panel, horizon-protocol check, modern-model sanity slice, loss audit, and
  synthetic validation.
- Recursive merged intermediates, smoke-test outputs, and local scratch results
  are excluded because they are not needed for claim checking.
- Legacy aggregate tables under `../evidence/final_tables/` are retained only
  for traceability and are not current manuscript source-of-record files. The
  rank/proxy anchors still used in the current manuscript are copied here as
  `10_rank_flip_matrix.csv` and `11_proxy_utility_correlations.csv`.
- The Markdown files provide reviewer context for how the tables support the
  manuscript claims; they are not required to run the artifact code.

## Files

- `00_SOURCE_TABLE_INDEX.md`: this index.
- `01_CLAIM_CONTEXT.md`: concise interpretation guide for the released tables.
- `02_real_audit_clean.csv`: clean real-panel audit metrics by dataset,
  scaling regime, and model.
- `03_real_metric_disagreement.csv`: disagreement summary across evaluation
  views.
- `04_real_near_tie_pairs.csv`: near-tie model pairs under the audit protocol.
- `05_normalization_sensitivity.csv`: sensitivity of scores to preprocessing
  regime.
- `06_modern_sanity_vs_real_best.csv`: TimesFM sanity slice against the best
  real-panel configurations.
- `06_modern_sanity_provenance.md`: modern-model checkpoint/backend and
  mock-fallback provenance for the retained TimesFM table.
- `07_loss_audit_seed_mean.csv`: seed-mean loss-audit summary.
- `08_loss_best_vs_mse.csv`: best-loss comparison against MSE baselines.
- `09_synthetic_evidence_en.md`: English synthetic-evidence notes.
- `09_synthetic_evidence_zh.md`: Chinese companion interpretation record.
- `10_rank_flip_matrix.csv`: RQ2 pooled rank-disagreement anchors.
- `11_proxy_utility_correlations.csv`: RQ2 proxy-correlation anchors by metric
  view.
- `../evidence/horizon_protocol/`: horizon-protocol CSV/YAML evidence for the
  main manuscript's benchmark-grid versus task-grounded horizon comparison.
- `../final_figures/`: final manuscript figure assets used by the current
  NeurIPS source.

The `legacy_common_*` files in `../evidence/horizon_protocol/` are current
evidence for the conventional benchmark-grid horizon contrast. In that local
filename prefix, `legacy` names the benchmark protocol rather than retired
artifact status.

`scripts/render_final_figures.py` can regenerate
`../final_figures/fig2_combined_audit_results.png.png` from the released source
tables when the plotting dependencies are installed.

## Recommended Reviewer Use

1. Start with `01_CLAIM_CONTEXT.md` for the main claim map.
2. Inspect the CSV files directly for the numeric anchors.
3. Rebuild the compact claim tables from the repository root:

```bash
python scripts/rebuild_claim_tables.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/claim_tables

python scripts/assert_manuscript_claims.py \
  --artifact-root paper_artifacts \
  --expectations configs/claim_expectations.json
```

The rebuilt files can be compared with the released tables under
`paper_artifacts/submission_tables/` and `reproduced_outputs/claim_tables/`.
