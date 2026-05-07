# Tutorial

This tutorial shows the intended reviewer workflow for the anonymous artifact.

## 1. Install the artifact

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

For full model-training reruns rather than the lightweight audit CLI, install:

```bash
python -m pip install -e ".[dev,experiment]"
```

Run the smoke tests:

```bash
python scripts/run_smoke_tests.py
```

`pytest -q` is also supported in standard Python environments.

## 2. Read the evaluation-layer map

Before checking individual tables, read:

```text
docs/evaluation_layer_protocol.md
paper_artifacts/source_tables/00_SOURCE_TABLE_INDEX.md
paper_artifacts/source_tables/01_CLAIM_CONTEXT.md
```

The protocol page separates two entry lines and two execution depths:

- human-led normal workflow versus agent-assisted / agent-driven workflow;
- model-free scoring and claim checking versus model-including full reruns.

The agent-assisted path uses `agent_driven_astrolabe/` for task cards,
prediction CSVs, run manifests, deterministic metric checks, and a final
Markdown report. It is not a replacement for human review; the final report
must still pass a human reviewer gate.

## 3. Score one prediction file

The example prediction files follow the same schema used by the paper artifacts: `sample_id`, `horizon_idx`, `y_true`, and `y_pred`.

```bash
astrolabe-audit score \
  --predictions examples/predictions_clean.csv \
  --history examples/train_history.csv \
  --output reproduced_outputs/example_score \
  --label clean_example
```

The output directory contains:

- `metrics.csv`: one row of scalar metrics.
- `metrics_long.csv`: long-form metric names and values.

## 4. Compare multiple forecasters

```bash
astrolabe-audit rank \
  --manifest examples/prediction_manifest.csv \
  --output reproduced_outputs/example_rank
```

The output directory contains:

- `model_metrics.csv`: one metric row per model.
- `winner_summary.csv`: winner under each metric or audit view.

This command is the simplest way to apply ASTROLABE to new prediction files from another forecasting benchmark.

## 5. Rebuild compact paper claim checks

```bash
python scripts/rebuild_claim_tables.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/claim_tables

python scripts/rebuild_all_main_claims.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/main_claims
```

This rebuilds:

- `rebuilt_cellwise_winners.csv`
- `rebuilt_winner_agreement_summary.csv`
- main-claim summaries under `reproduced_outputs/main_claims/`

The cellwise winner files are generated from
`paper_artifacts/source_tables/02_real_audit_clean.csv`; the wider main-claim
summaries use the released source tables and compact evidence files under
`paper_artifacts/`.

## 6. Run the agent-assisted model-free demo

This optional demo uses fixed example predictions. It checks the
agent-assisted workflow and output contracts without training or calling
models.

```bash
cd agent_driven_astrolabe
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv
```

The output is written to `reproduced_outputs/agent_workflow_demo/` from the
artifact root and includes `final_report.md`.

## 7. Re-running full experiments

The full experiment runners are provided in `scripts/` and the underlying implementation is in `audit_loss_bench/`. Full reproduction requires public raw datasets arranged according to the expected CSV layout and is more expensive than the smoke examples above.

For review, the intended fast path is:

1. Run tests.
2. Run the example audit CLI.
3. Rebuild compact claim-check tables.
4. Optionally run the agent-assisted model-free demo.
5. Inspect the source artifacts in `paper_artifacts/`.
