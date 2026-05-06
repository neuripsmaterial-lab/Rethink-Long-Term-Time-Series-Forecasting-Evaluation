# Workflow

This protocol is built for a human plus code-agent loop. The human owns the
forecasting need and claim boundary. The agent owns repeatable execution,
schema checks, and deterministic summaries.

## 1. Create Task Cards

Start with `prompts/task_card_author.md`. For each dataset or operational use
case, create one task card. The card must answer:

- What decision is made from the forecast?
- What target variable is forecast?
- What horizon is needed for that decision?
- Why would a shorter horizon fail?
- Why would a longer horizon become less useful or less credible?
- Which metric views, normalization regimes, losses, models, and seeds are in
  scope?

Run:

```bash
python scripts/validate_task_cards.py \
  --task-cards examples/task_cards \
  --out ../reproduced_outputs/agent_workflow_demo/task_card_validation.csv
```

Do not proceed when `hard_failures` is nonzero.

## 2. Build Or Review The Run Matrix

If you want the agent to derive planned runs from task cards:

```bash
python scripts/build_run_matrix.py \
  --task-cards examples/task_cards \
  --out ../reproduced_outputs/agent_workflow_demo/run_matrix.csv
```

The generated matrix is a plan, not proof of execution. Replace or annotate it
with your actual run manifest after forecasts finish.

## 3. Produce Forecast Predictions

Train or call models outside this mini-repo. Save raw-unit predictions as:

```text
task_id,dataset,horizon,context_length,model,normalization,loss,seed,window_id,step,y_true,y_pred
```

Include `mase_denom` for every row when MASE is part of the report. The
denominator should come from the training-history scale, not from the held-out
truth sequence.

Keep normalization and loss explicit. If a baseline has no learned loss, use
`none`.

## 4. Aggregate Metric Views

Run:

```bash
python scripts/aggregate_metric_views.py \
  --predictions examples/predictions/minimal_predictions.csv \
  --config configs/protocol.json \
  --out ../reproduced_outputs/agent_workflow_demo/metric_views.csv
```

This computes MAE, RMSE, MASE, Pearson correlation, trend-direction accuracy,
peak F1, volatility similarity, legacy point score, proxy utility,
ASTROLABE-Min, and ASTROLABE-Full.

## 5. Check Metric-View Stability

Run:

```bash
python scripts/check_metric_view_stability.py \
  --metrics ../reproduced_outputs/agent_workflow_demo/metric_views.csv \
  --config configs/protocol.json \
  --out ../reproduced_outputs/agent_workflow_demo/metric_view_stability.csv
```

If MAE and ASTROLABE-Full select different winners, report the disagreement as
a result. Do not collapse the benchmark into a single leaderboard.

## 6. Check Normalization Sensitivity

Run:

```bash
python scripts/compare_normalization.py \
  --metrics ../reproduced_outputs/agent_workflow_demo/metric_views.csv \
  --config configs/protocol.json \
  --out ../reproduced_outputs/agent_workflow_demo/normalization_sensitivity.csv
```

Large deltas mean the conclusion is protocol-conditioned. State which
normalization regime supports each claim.

## 7. Check Loss Sensitivity

Run:

```bash
python scripts/compare_loss_sensitivity.py \
  --metrics ../reproduced_outputs/agent_workflow_demo/metric_views.csv \
  --config configs/protocol.json \
  --out ../reproduced_outputs/agent_workflow_demo/loss_sensitivity.csv
```

The loss check should hold the backbone fixed. Treat a better loss as evidence
that the objective matters, not as a universal recommendation.

## 8. Check Model Scope

Run:

```bash
python scripts/check_model_scope.py \
  --run-manifest examples/runs/run_manifest.csv \
  --metrics ../reproduced_outputs/agent_workflow_demo/metric_views.csv \
  --config configs/protocol.json \
  --out ../reproduced_outputs/agent_workflow_demo/model_scope_check.csv
```

Use this to bound claims. Missing baselines weaken any ranking claim. Missing
modern-model coverage means the result is not a broad foundation-model
leaderboard.

## 9. Render The Final Report

Run:

```bash
python scripts/render_final_report.py \
  --task-validation ../reproduced_outputs/agent_workflow_demo/task_card_validation.csv \
  --metric-stability ../reproduced_outputs/agent_workflow_demo/metric_view_stability.csv \
  --normalization ../reproduced_outputs/agent_workflow_demo/normalization_sensitivity.csv \
  --loss ../reproduced_outputs/agent_workflow_demo/loss_sensitivity.csv \
  --model-scope ../reproduced_outputs/agent_workflow_demo/model_scope_check.csv \
  --out ../reproduced_outputs/agent_workflow_demo/final_report.md
```

The report should preserve the audit logic:

- state the task-card horizon rationale before scores;
- show metric-view disagreements rather than hiding them;
- mark normalization and loss sensitivity as protocol findings;
- keep model claims inside the observed model panel.
