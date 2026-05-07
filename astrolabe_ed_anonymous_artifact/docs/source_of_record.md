# Reviewer Source of Record

This note defines the current source-of-record files for manuscript claim
checking. If an older aggregate table disagrees with the files below, treat the
files below and `paper_artifacts/source_tables/00_SOURCE_TABLE_INDEX.md` as the
current authority unless a replacement is explicitly documented.

## Current Manuscript Source Tables

The current manuscript numeric claims are anchored in
`paper_artifacts/source_tables/` and summarized for reviewers in
`paper_artifacts/MANUSCRIPT_SOURCE_OF_RECORD.md`.

- `02_real_audit_clean.csv`: real-panel metric values by dataset, model,
  scaling regime, and horizon.
- `03_real_metric_disagreement.csv`: metric-view winner disagreement and proxy
  construct comparisons.
- `04_real_near_tie_pairs.csv`: near-tie pairs used for local ambiguity claims.
- `05_normalization_sensitivity.csv`: train-frozen versus oracle-global
  preprocessing sensitivity.
- `06_modern_sanity_vs_real_best.csv` and
  `06_modern_sanity_provenance.md`: retained TimesFM sanity slice and
  provenance.
- `07_loss_audit_seed_mean.csv` and `08_loss_best_vs_mse.csv`: fixed-backbone
  loss-prior evidence.
- `09_synthetic_evidence_en.md` and `09_synthetic_evidence_zh.md`: synthetic
  mechanism interpretation notes.
- `10_rank_flip_matrix.csv`: rank-disagreement anchors used in the RQ2 main
  text.
- `11_proxy_utility_correlations.csv`: proxy-correlation anchors used in the
  RQ2 main text.

`paper_artifacts/submission_tables/` contains submission-facing display CSVs.
Those files are useful for checking what appears in the manuscript, but the
numeric source-of-record is the compact source-table directory above.

## Current Horizon Evidence

The current horizon-protocol evidence is
`paper_artifacts/evidence/horizon_protocol/`.

- `legacy_common_deep_short_vs_long_summary.csv` is the source for the
  benchmark-grid 96-to-720 horizon comparison.
- `legacy_common_deep_baseline_winners.csv`,
  `legacy_common_deep_rankings_96_vs_720.csv`, and
  `legacy_common_deep_rank_shift_96_to_720.csv` support inspection of the same
  benchmark-grid pool.
- `practical_horizon_protocol_common_datasets.yaml` records the task-grounded
  practical horizon definitions.
- `practical_v3_deep_short_vs_long_summary.csv` is the source for the
  task-grounded practical horizon comparison.
- `practical_v3_deep_baseline_winners.csv` supports inspection of the
  practical-horizon winners.

The `legacy_common_*` prefix in this directory means the conventional benchmark
horizon protocol, not retired artifact status. These files remain current for
the benchmark-grid contrast. The practical-v3 files remain current for the
task-grounded horizon contrast.

## Current Auxiliary Evidence

The following compact evidence directories remain current supporting material
for bounded claims:

- `paper_artifacts/evidence/ws2_near_ties/`
- `paper_artifacts/evidence/ws4_external_utility/`
- `paper_artifacts/evidence/ws5_synthetic/`

Use them as supporting evidence only within the claim boundaries described in
`docs/evaluation_layer_protocol.md` and `paper_artifacts/source_tables/01_CLAIM_CONTEXT.md`.

## Legacy Or Not Current

- `paper_artifacts/evidence/final_tables/` is retained for traceability to an
  earlier aggregation pass. It is not the current manuscript source-of-record;
  the retained rank/proxy anchors still used in the manuscript are promoted as
  `paper_artifacts/source_tables/10_rank_flip_matrix.csv` and
  `paper_artifacts/source_tables/11_proxy_utility_correlations.csv`.
- Rebuilt files under `reproduced_outputs/` are reviewer-generated checks. They
  may be compared against the current source tables, but they do not replace
  those tables unless a reviewer explicitly accepts a replacement rerun.
- The released source tables remain the manuscript source-of-record unless a
  replacement rerun is explicitly accepted and the manuscript is updated with
  that replacement.
- Archival source-generation helpers, including versioned helper scripts, may
  refer to full local intermediates that are not part of the compact reviewer
  package.

## Reviewer Quick Path

1. Read this file, then
   `paper_artifacts/source_tables/00_SOURCE_TABLE_INDEX.md`.
2. Inspect the source tables and horizon evidence listed above.
3. Run `python scripts/rebuild_claim_tables.py`,
   `python scripts/rebuild_all_main_claims.py`, and
   `python scripts/assert_manuscript_claims.py` from the artifact root if
   rebuilt checks are needed.
