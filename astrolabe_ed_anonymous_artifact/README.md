# ASTROLABE anonymous audit artifact

This repository is an anonymized reviewer artifact for an evaluation-audit paper on long-horizon forecasting. It provides a lightweight, executable pipeline for applying ASTROLABE-style audit metrics to forecasting predictions and for checking the source tables used in the manuscript.

The artifact is intentionally scoped as a reusable audit pipeline, not as a finished general forecasting benchmark platform. It does not redistribute raw datasets.

## What is included

- `astrolabe_audit/`: small reusable CLI/API for scoring prediction CSV files with MAE, RMSE, MASE, correlation, trend, peak, volatility, ASTROLABE-Min, and ASTROLABE-Full.
- `audit_loss_bench/`: experiment code used by the paper for synthetic, real-panel, model, loss, and result utilities.
- `agent_driven_astrolabe/`: task-card, branch-matrix, and Markdown-report workflow for human-led or agent-assisted execution of the evaluation layer.
- `scripts/`: reproduction and analysis scripts for the paper experiments.
- `paper_artifacts/`: compact source tables, horizon evidence, submission tables, evidence summaries, and manuscript figures used to check paper claims.
- `docs/`: reviewer-facing tutorial, evaluation-layer workflow protocol, command manifest, artifact map, reproducibility notes, asset/license notes, and anonymization notes.
- `examples/`: tiny prediction files for a local smoke run.
- `tests/`: unit and smoke tests.

## What is excluded

- Raw datasets and downloaded benchmark candidates.
- Model caches, cluster logs, SLURM files, generated command manifests, direct queue state, and local machine paths.
- Large intermediate tables that are not needed for claim checking. Their compact summaries are retained in `paper_artifacts/`.

## Quickstart: human-led model-free path

From the artifact root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/run_smoke_tests.py
```

For full experiment reruns, install the heavier optional stack:

```bash
python -m pip install -e ".[dev,experiment]"
```

## Workflow forks

The evaluation layer has two entry lines and two execution depths. The
agent-assisted line is a human plus code-agent workflow; it does not replace the
human confirmation step.

| Entry line | Model-free fixed inputs | Model-including rerun |
| --- | --- | --- |
| Human-led normal workflow | Default reviewer path: smoke tests, CLI scoring/ranking, and source-table claim checks. | Optional full reruns with public raw datasets and experiment dependencies. |
| Agent-assisted / agent-driven workflow | Optional task-card/report workflow over fixed predictions and manifests. | Optional agent-coordinated run-matrix workflow, with human approval before model-producing jobs and final human review. |

Render the branch matrix:

```bash
python agent_driven_astrolabe/scripts/describe_workflow_branches.py
```

Run the bundled agent-assisted model-free demo:

```bash
cd agent_driven_astrolabe
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv
```

The default output is `reproduced_outputs/agent_workflow_demo/` from the
artifact root.

Score one prediction file:

```bash
astrolabe-audit score \
  --predictions examples/predictions_clean.csv \
  --history examples/train_history.csv \
  --output reproduced_outputs/example_score \
  --label clean_example
```

Compare several prediction files:

```bash
astrolabe-audit rank \
  --manifest examples/prediction_manifest.csv \
  --output reproduced_outputs/example_rank
```

Rebuild compact paper claim-check tables from included artifacts:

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

## Prediction CSV schema

The reusable CLI expects:

- `y_true`: observed target value.
- `y_pred`: forecast value.
- Optional `sample_id`: forecast-window identifier.
- Optional `horizon_idx`: horizon-step index within a forecast window.

If `sample_id` and `horizon_idx` are absent, the file is treated as one forecast window.

For MASE, pass `--history` with a CSV containing a numeric training-history column. If no history file is provided, the CLI uses the flattened truth values as a fallback denominator source and the MASE value should be interpreted as an audit convenience rather than a canonical training-history MASE.

## Compact panel scope

The real-data panel is a univariate target-column slice of the public LTSF CSVs.
The configured target column for the released compact panel is recorded in
`configs/datasets.yaml`; the model-including rerun scripts also accept
`--target` for explicit overrides. If neither a configured target nor `--target`
is available, the loader warns before falling back to the last numeric column.

`DLinear` and `PatchTST` in this artifact are lightweight in-artifact
implementations used for controlled protocol auditing, not full
leaderboard-tuned official implementations.

## Reviewer notes

This artifact supports three review activities:

1. Inspect the metric definitions and audit pipeline.
2. Run a small end-to-end audit on example predictions.
3. Check that manuscript-level winner and agreement claims are generated from released CSV artifacts.

See `docs/tutorial.md` for the recommended walkthrough.
See `docs/evaluation_layer_protocol.md` for the full workflow map, including
the human-led normal and agent-assisted entry lines, model-free and
model-including execution depths, script inputs and outputs, and the mapping
from paper claims to released source tables.

`pytest -q` can also be used in standard Python environments. The standalone smoke script is the primary low-friction verification path because it avoids relying on any pytest plugins or terminal-capture behavior.
