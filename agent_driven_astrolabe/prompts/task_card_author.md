# Task-Card Author Prompt

You are creating an ASTROLABE-style LTSF evaluation task card. The goal is to
align the forecast horizon with a real use case before any leaderboard is run.

Produce one JSON task card with these fields:

```json
{
  "task_id": "",
  "owner": "",
  "decision_context": "",
  "target_variable": "",
  "action_triggered_by_forecast": "",
  "horizon": {
    "steps": 0,
    "unit": "",
    "real_need": "",
    "why_not_shorter": "",
    "why_not_longer": ""
  },
  "data": {
    "dataset": "",
    "granularity": "",
    "context_length": 0,
    "split_policy": ""
  },
  "utility": {
    "primary_failure_modes": [],
    "peak_quantile": 0.8,
    "relevant_metrics": []
  },
  "protocol": {
    "normalizations": ["train_frozen", "oracle_global"],
    "run_matrix": [
      {"model": "naive", "losses": ["none"]},
      {"model": "seasonal_naive", "losses": ["none"]},
      {"model": "dlinear", "losses": ["mse", "mae"]}
    ],
    "seeds": [0]
  },
  "acceptance_criteria": [],
  "claim_boundary": ""
}
```

Rules:

- The horizon must be justified by a concrete decision or intervention.
- The card must explain why shorter and longer horizons are weaker choices.
- Use `none` for baselines with no learned loss.
- Keep claims bounded to the model families, losses, seeds, and normalization
  regimes listed in the card.
- If the use case is vague, ask for clarification before inventing a horizon.

