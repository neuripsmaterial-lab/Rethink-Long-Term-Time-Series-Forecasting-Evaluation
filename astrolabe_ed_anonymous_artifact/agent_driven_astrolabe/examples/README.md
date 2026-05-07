# Agent-Driven ASTROLABE Examples

These scripts are deterministic, lightweight checks for agent-produced ASTROLABE artifacts. They use only the Python standard library. If full YAML support is needed, install `PyYAML`; otherwise the bundled fallback parser accepts the simple YAML subset used by `configs/example_config.yaml`.

## Validate Config And Task Cards

```bash
python agent_driven_astrolabe/scripts/validate_task_cards.py \
  --config agent_driven_astrolabe/configs/example_config.yaml \
  --report reproduced_outputs/agent_workflow_example/validation_report.json
```

Task cards may be JSON/YAML files with either one task mapping or a top-level `tasks` list. A minimal card has:

```yaml
id: real-audit-weather-dlinear
agent: agent2
panel: real_audit
command: python scripts/run_loss_panel.py --panel real --backbone dlinear --task weather
inputs:
  - data/raw/weather.csv
outputs:
  - artifacts/real_audit_core/dlinear/weather/metrics_agg.csv
depends_on: []
```

## Metric-View Stability From Predictions

Prediction CSV schema:

```text
dataset,scaling,horizon,model,y_true,y_pred,mase_denom
```

Run:

```bash
python agent_driven_astrolabe/scripts/metric_view_stability.py \
  --predictions predictions.csv \
  --out-dir reproduced_outputs/agent_workflow_example/metric_view_stability
```

Outputs include `metrics_by_model.csv`, `view_winners.csv`, `cell_stability.csv`, `view_stability_summary.csv`, and `metric_view_stability.md`.

## Compare Two Normalization Outputs

Use this when two CSVs share row keys and numeric metric columns, for example train-frozen versus oracle-global outputs:

```bash
python agent_driven_astrolabe/scripts/compare_normalization_outputs.py \
  --left train_frozen_metrics.csv \
  --right oracle_global_metrics.csv \
  --key-cols dataset,model,horizon \
  --out-dir reproduced_outputs/agent_workflow_example/normalization_comparison
```

If `--metrics` is omitted, common numeric columns are inferred.

## Compare Loss Outputs

Scores CSV schema:

```text
dataset,model,loss,mae_mean,rmse_mean,proxy_utility_mean,astrolabe_full_mean
```

Run:

```bash
python agent_driven_astrolabe/scripts/compare_loss_outputs.py \
  --scores loss_scores.csv \
  --group-cols dataset,model \
  --baseline-loss mse \
  --out-dir reproduced_outputs/agent_workflow_example/loss_comparison
```

Outputs include `loss_metric_best.csv`, `loss_vs_baseline.csv`, `loss_rank_disagreement.csv`, and `loss_summary.md`.

## Generate A Combined Markdown Summary

```bash
python agent_driven_astrolabe/scripts/generate_summary.py \
  --input-dir reproduced_outputs/agent_workflow_example \
  --output reproduced_outputs/agent_workflow_example/summary.md
```
