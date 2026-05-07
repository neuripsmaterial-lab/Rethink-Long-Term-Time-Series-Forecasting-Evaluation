# Command Manifest

This manifest lists the reviewer-facing commands that are expected to run from
the artifact root. It records the intended entry points; it is not a generated
cluster queue log.

## Fast Model-Free Checks

```bash
python scripts/run_smoke_tests.py
```

```bash
python scripts/check_anonymity.py --root .
```

```bash
python scripts/rebuild_claim_tables.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/claim_tables
```

```bash
python scripts/rebuild_all_main_claims.py \
  --artifact-root paper_artifacts \
  --output reproduced_outputs/main_claims
```

```bash
python scripts/assert_manuscript_claims.py \
  --artifact-root paper_artifacts \
  --expectations configs/claim_expectations.json
```

## Reusable CLI

```bash
astrolabe-audit score \
  --predictions examples/predictions_clean.csv \
  --history examples/train_history.csv \
  --output reproduced_outputs/example_score \
  --label clean_example
```

```bash
astrolabe-audit rank \
  --manifest examples/prediction_manifest.csv \
  --output reproduced_outputs/example_rank
```

## Agent-Assisted Model-Free Demo

```bash
python agent_driven_astrolabe/scripts/describe_workflow_branches.py
```

```bash
cd agent_driven_astrolabe
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv
```

## Optional Model-Including Reruns

These commands require public raw datasets under `data/raw/` and optional
experiment dependencies. They are not required for the fast manuscript
claim-check path.

```bash
python scripts/run_real_supervised_panel.py \
  --dataset weather \
  --model ridge \
  --scaling train_frozen \
  --data-root data/raw \
  --target OT \
  --output reproduced_outputs/real_weather_ridge
```

```bash
python scripts/run_loss_panel.py \
  --panel real \
  --backbone dlinear \
  --task weather \
  --loss mse \
  --data-root data/raw \
  --target OT \
  --output reproduced_outputs/loss_weather_dlinear_mse
```

```bash
python scripts/run_synthetic_panel.py \
  --suite direct_validation \
  --regime smooth_seasonal \
  --output reproduced_outputs/synthetic_smoke
```
