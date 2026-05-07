# Reproducibility notes

The artifact supports two execution depths:

- **Model-free:** use fixed prediction files and compact released tables for
  scoring and claim checking.
- **Model-including:** train or call models and rebuild downstream result
  tables or figures.

The workflow-level protocol is documented in
`docs/evaluation_layer_protocol.md`. It also separates the two entry lines:
human-led normal workflow and agent-assisted / agent-driven workflow. The agent
workflow is bundled in `agent_driven_astrolabe/`, and its default demo output is
`reproduced_outputs/agent_workflow_demo/`.

## Model-free claim checking

Fast claim checking does not require raw datasets. It uses the included compact source tables and should complete in seconds:

```bash
python scripts/run_smoke_tests.py
```

The claim-table step can also be run directly:

```bash
python scripts/rebuild_claim_tables.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/claim_tables

python scripts/rebuild_all_main_claims.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/main_claims

python scripts/assert_manuscript_claims.py \
  --artifact-root paper_artifacts \
  --expectations configs/claim_expectations.json
```

Expected outputs:

- `reproduced_outputs/smoke_score/metrics.csv`
- `reproduced_outputs/smoke_rank/model_metrics.csv`
- `reproduced_outputs/smoke_rank/winner_summary.csv`
- `reproduced_outputs/claim_tables/rebuilt_cellwise_winners.csv`
- `reproduced_outputs/claim_tables/rebuilt_winner_agreement_summary.csv`
- `reproduced_outputs/main_claims/rebuilt_horizon_protocol_summary.csv`
- `reproduced_outputs/main_claims/rebuilt_metric_disagreement_summary.csv`
- `reproduced_outputs/main_claims/rebuilt_normalization_top5.csv`
- `reproduced_outputs/main_claims/rebuilt_loss_top5_vs_mse.csv`
- `reproduced_outputs/main_claims/rebuilt_modern_sanity_summary.csv`
The assertion script exits nonzero if the released source tables no longer
match the manuscript claim anchors recorded in
`configs/claim_expectations.json`.

The optional agent-assisted model-free demo can also be run without raw
datasets:

```bash
cd agent_driven_astrolabe
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv
```

Expected agent demo outputs are under
`reproduced_outputs/agent_workflow_demo/`.

## Model-including full experiment reruns

Full reruns require public raw datasets arranged as CSV files under a local `data/raw/` directory. The artifact does not redistribute those datasets. The original experiment runners are provided in `scripts/` and call into `audit_loss_bench/`.
Target columns can be passed through the dataset API or recorded as
`target_column` values in `configs/datasets.yaml`. If neither is provided, the
loader falls back to the last numeric column and emits a warning so reruns do
not silently depend on column order.

Install the experiment extra before full reruns:

```bash
python -m pip install -e ".[dev,experiment]"
```

The bounded modern-model slice also needs the optional modern dependencies and
checkpoint access:

```bash
python -m pip install -e ".[dev,experiment,modern]"
```

The retained TimesFM source table was produced with the checkpoint documented in
`paper_artifacts/source_tables/06_modern_sanity_provenance.md`. Mock fallback
outputs are allowed only for plumbing tests, not for manuscript claims.

When plotting dependencies are installed, the current combined-audit manuscript
figure can be regenerated from released source tables:

```bash
python scripts/render_final_figures.py
```

For example:

```bash
python scripts/run_synthetic_panel.py \
  --suite direct_validation \
  --regime smooth_seasonal \
  --output reproduced_outputs/synthetic_smoke
```

Real-data runs require dataset-specific CSV files and take longer:

```bash
python scripts/run_real_supervised_panel.py \
  --dataset weather \
  --model ridge \
  --scaling train_frozen \
  --data-root data/raw \
  --target OT \
  --output reproduced_outputs/real_weather_ridge
```

The paper claims should be reviewed primarily against the included source tables, figures, and compact evidence summaries rather than by requiring reviewers to rerun the entire 48-hour experiment plan.
Those source tables are published compact results and remain the manuscript
source-of-record unless a replacement rerun is explicitly accepted and the
manuscript is updated with that replacement.

Some `*_v13.py` scripts are retained as source-generation or archival helpers
from the experiment build. They may expect full local intermediates that are not
redistributed in this compact artifact. They are not part of the default
reviewer quick path; the executable quick path is `scripts/run_smoke_tests.py`,
the CLI scoring/ranking commands, `scripts/rebuild_claim_tables.py`,
`scripts/rebuild_all_main_claims.py`, and the optional
`agent_driven_astrolabe/scripts/run_all.py` demo.
