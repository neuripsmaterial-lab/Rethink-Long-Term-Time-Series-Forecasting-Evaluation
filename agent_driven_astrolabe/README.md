# Agent-Driven ASTROLABE Evaluation Protocol

This folder is a reusable mini-repo for running an ASTROLABE-style long-term
time-series forecasting (LTSF) evaluation with a code agent. The intended use is:

1. Write a human-reviewed task card that ties each forecast horizon to a real
   operational need.
2. Produce prediction CSVs with your own forecasting code.
3. Run deterministic scripts that check metric-view stability, normalization
   sensitivity, loss sensitivity, and model-scope boundaries.
4. Render a final Markdown report from the generated check outputs.

The protocol follows the audit-first lesson of the ASTROLABE paper in this
workspace: forecasting conclusions should be reported as conditional on metric
view, scaling protocol, training loss, and model coverage.

## Folder Layout

```text
agent_driven_astrolabe/
  README.md
  workflow.md
  configs/
    protocol.json
    check_matrix.json
  prompts/
    task_card_author.md
    code_agent_task.md
    reviewer_gate.md
  scripts/
    validate_task_cards.py
    build_run_matrix.py
    aggregate_metric_views.py
    check_metric_view_stability.py
    compare_normalization.py
    compare_loss_sensitivity.py
    check_model_scope.py
    render_final_report.py
    run_all.py
  examples/
    task_cards/
    predictions/
    runs/
    outputs/
  templates/
    final_report.md
```

## Quick Start

From this folder:

```bash
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv
```

The scripts use only the Python standard library. The example prediction file
is intentionally tiny; it proves the workflow and file contracts, not model
quality.

## Core Inputs

Task cards live in `examples/task_cards/*.json` or your own task-card folder.
Each card should define the decision context, forecast target, horizon, why that
horizon is neither too short nor too long for the use case, and the planned
normalization, loss, model, and seed coverage.

Prediction CSVs are row-level forecast outputs with this minimum schema:

```text
task_id,dataset,horizon,context_length,model,normalization,loss,seed,window_id,step,y_true,y_pred
```

Add `mase_denom` when MASE is reported. It should be computed from the
training-history scale for the corresponding task/model cell. The aggregation
script fails by default when `mase_denom` is missing; use
`--allow-derived-mase` only for toy/debug runs.

Run manifests use:

```text
task_id,dataset,horizon,model,normalization,loss,seed,status
```

## Four Evaluation Checks

The workflow treats the evaluation as four practical checks:

1. `horizon_alignment`: the task card connects horizon length to a real action.
2. `metric_view_stability`: winners are compared across MAE, legacy point score,
   ASTROLABE-Min, ASTROLABE-Full, and the internal utility construct.
3. `protocol_sensitivity`: normalization and loss changes are checked as
   benchmark conditions, not implementation details.
4. `model_scope`: claims are bounded by the models that were actually run,
   including baseline and modern-model coverage.

## Script Outputs

By default `run_all.py` writes:

```text
../reproduced_outputs/agent_workflow_demo/task_card_validation.csv
../reproduced_outputs/agent_workflow_demo/metric_views.csv
../reproduced_outputs/agent_workflow_demo/metric_view_stability.csv
../reproduced_outputs/agent_workflow_demo/normalization_sensitivity.csv
../reproduced_outputs/agent_workflow_demo/loss_sensitivity.csv
../reproduced_outputs/agent_workflow_demo/model_scope_check.csv
../reproduced_outputs/agent_workflow_demo/final_report.md
```

Use `templates/final_report.md` when you want a hand-edited report skeleton.
Use `scripts/render_final_report.py` when you want a deterministic summary from
CSV outputs.
