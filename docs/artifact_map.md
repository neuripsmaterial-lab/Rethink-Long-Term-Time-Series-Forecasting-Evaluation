# Artifact map

## Directly useful for manuscript review

- `docs/evaluation_layer_protocol.md`: workflow and pipeline map for the
  evaluation layer, including human-led normal versus agent-assisted entry lines,
  model-free versus model-including execution depth, script inputs and outputs,
  and paper-claim/source-table mapping.
- `paper_artifacts/source_tables/`: compact source-of-truth tables used for
  manuscript interpretation; start with `00_SOURCE_TABLE_INDEX.md` and
  `01_CLAIM_CONTEXT.md`.
- `paper_artifacts/submission_tables/`: submission-facing table CSVs.
- `paper_artifacts/figures/`: rendered manuscript figures in PNG format.
- `paper_artifacts/final_figures/`: final manuscript figure assets used by the
  current NeurIPS source.
- `paper_artifacts/evidence/horizon_protocol/`: RQ1 horizon-protocol CSV/YAML
  evidence for benchmark-grid and task-grounded horizon comparisons.
- `paper_artifacts/evidence/ws1_metric_formulas/`: metric formula and component-overlap notes.
- `paper_artifacts/evidence/ws2_near_ties/`: near-tie protocol, candidate pairs, and sensitivity summaries.
- `paper_artifacts/evidence/ws3_bootstrap/`: compact bootstrap and winner-stability summaries.
- `paper_artifacts/evidence/ws4_external_utility/`: alert and turning-point downstream utility checks.
- `paper_artifacts/evidence/ws5_synthetic/`: synthetic mechanism evidence and selected Figure 3 case.

## Reusable pipeline code

- `astrolabe_audit/`: stable lightweight scoring interface for external prediction CSVs.
- `audit_loss_bench/`: experiment implementation used by the paper.
- `agent_driven_astrolabe/`: task-card templates, agent prompts, branch-matrix
  config, deterministic workflow scripts, and a tiny model-free example run
  that writes to `reproduced_outputs/agent_workflow_demo/`.
- `scripts/`: runners and table builders.
- `tests/`: smoke and metric tests.

## Excluded from this repository

- Raw datasets.
- Large model caches.
- Local logs and cluster execution files.
- Large intermediate preview snapshots.
- Personal paths or author-identifying metadata.
