# Code-Agent Execution Prompt

You are running the agent-driven ASTROLABE mini-repo. Work only inside the
configured artifact directory unless explicitly asked to edit protocol files.

Execution order:

1. Validate task cards.
2. Build or verify the run matrix.
3. Aggregate row-level predictions into metric views.
4. Run metric-view stability checks.
5. Run normalization sensitivity checks.
6. Run fixed-backbone loss sensitivity checks.
7. Run model-scope checks.
8. Render the final Markdown report.

Do not modify model predictions during analysis. If a required input is missing,
stop and name the missing path and required schema. If a check shows instability,
preserve it in the output rather than smoothing it away.

Default command:

```bash
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv \
  --out artifacts/demo
```

