# Evaluation layer protocol

This document explains the workflow behind the anonymous artifact. The protocol
is an evaluation layer: it audits whether a forecasting conclusion remains
stable across metric view, horizon semantics, normalization availability,
training loss, and model scope. It is not a new model-training recipe and it is
not a universal deployment utility function.

The workflow has two independent axes.

## Axis 1: entry line

| Entry line | Who drives it | What it is for | Human role |
| --- | --- | --- | --- |
| **Human-led normal workflow** | A reviewer or artifact user runs the documented commands directly. | Normal artifact review, paper claim checking, and scoring fixed prediction files. | The human chooses what to inspect, confirms claim boundaries, and decides whether evidence supports the paper text. |
| **Agent-assisted / agent-driven workflow** | A code agent follows the bundled task-card, prompt, check, and report contracts in `agent_driven_astrolabe/`. | Structured execution when a reviewer or user wants an auditable agent-produced report. | The human owns the forecasting need, approves task cards and run scope, and performs the final reviewer gate. The agent does not replace human confirmation. |

## Axis 2: execution depth

| Execution depth | Uses trained or called models? | Inputs | Outputs | Typical cost |
| --- | --- | --- | --- | --- |
| **Model-free** | No. It uses fixed prediction CSVs and released compact tables. | `examples/`, `paper_artifacts/source_tables/`, `paper_artifacts/evidence/`, optional external prediction CSVs. | Scores, ranks, rebuilt claim-check tables, source-table inspection, optional agent workflow demo report. | Seconds to minutes. |
| **Model-including** | Yes. It trains compact models, calls a modern model, or reruns full experiment panels. | Public raw datasets under `data/raw/`, model/loss/scaling configs, optional agent-approved run matrix. | New per-run metrics, predictions, aggregated tables, figures, and sensitivity summaries. | Longer, environment-dependent. |

These axes form four valid paths. The model-free paths are sufficient for the
main reviewer claim checks in this anonymous package. The model-including paths
are optional rerun paths for deeper reproduction.

## Four workflow paths

| Path | Use when | Main commands or files | Required human confirmation |
| --- | --- | --- | --- |
| **A. Human-led + model-free** | Checking the paper claims or scoring fixed predictions without training models. | `python scripts/run_smoke_tests.py`; `python -m astrolabe_audit.cli score`; `python -m astrolabe_audit.cli rank`; `python scripts/rebuild_claim_tables.py`; `python scripts/rebuild_all_main_claims.py`; `python scripts/assert_manuscript_claims.py`. | Confirm that rebuilt tables and released source tables support only the stated claims. |
| **B. Human-led + model-including** | Reproducing or extending experiment runs with raw public datasets and local compute. | `scripts/run_real_supervised_panel.py`; `scripts/run_loss_panel.py`; `scripts/run_modern_benchmark_panel.py`; `scripts/run_synthetic_panel.py`; `scripts/make_tables.py`; `scripts/make_main_figures.py`. | Confirm dataset availability, scaling regime, horizon, model scope, loss scope, and whether rerun outputs replace or only supplement released source tables. |
| **C. Agent-assisted + model-free** | Demonstrating the agent workflow or checking fixed predictions through task cards and deterministic reports. | `agent_driven_astrolabe/README.md`; `agent_driven_astrolabe/workflow.md`; `python scripts/run_all.py` from `agent_driven_astrolabe/`. | Review the task cards, generated CSV checks, and `reproduced_outputs/agent_workflow_demo/final_report.md`; do not treat the demo as model-quality evidence. |
| **D. Agent-assisted + model-including** | Using an agent to coordinate a larger rerun while preserving auditability. | Agent creates or validates task cards and run matrix; models are trained or called outside the check scripts; agent then aggregates predictions and renders a report. | Approve the task card and run matrix before compute, verify completed runs after compute, and apply the final reviewer gate before any claim is used. |

In all four paths, disagreement is a finding. If MAE, ASTROLABE-Full,
normalization regime, or training loss changes the winner, the report should
state the conditioning variable instead of hiding the instability.

## Human-led normal workflow

### Model-free depth

Run commands from the artifact root after installing the package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Fast validation, after generated packaging by-products such as `.DS_Store` and
`__pycache__` have been removed:

```bash
python scripts/run_smoke_tests.py
python scripts/check_anonymity.py
```

The smoke script verifies metric ordering on tiny example forecasts, runs the
CLI scoring and ranking paths, rebuilds compact claim-check tables, rebuilds
main-claim summaries, and renders the workflow branch matrix.

To run the model-free pieces manually:

```bash
python -m astrolabe_audit.cli score \
  --predictions examples/predictions_clean.csv \
  --history examples/train_history.csv \
  --output reproduced_outputs/example_score \
  --label clean_example

python -m astrolabe_audit.cli rank \
  --manifest examples/prediction_manifest.csv \
  --output reproduced_outputs/example_rank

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

Model-free reviewer sequence:

1. Read `docs/source_of_record.md` and `docs/experiment_design.md` to confirm
   the source-of-record boundary, evaluation scope, and limits.
2. Run `scripts/run_smoke_tests.py`.
3. Inspect `paper_artifacts/source_tables/00_SOURCE_TABLE_INDEX.md` and
   `paper_artifacts/source_tables/01_CLAIM_CONTEXT.md`.
4. Compare rebuilt outputs in `reproduced_outputs/claim_tables/` with the
   manuscript-facing tables and run `scripts/assert_manuscript_claims.py`.
5. Keep full experiment reruns optional because raw public datasets are not
   redistributed in this artifact.

### Model-including depth

Install the experiment extra before model-including reruns:

```bash
python -m pip install -e ".[dev,experiment]"
```

Representative commands:

```bash
python scripts/run_real_supervised_panel.py \
  --dataset weather \
  --model ridge \
  --scaling train_frozen \
  --data-root data/raw \
  --output reproduced_outputs/real_weather_ridge

python scripts/run_loss_panel.py \
  --panel real \
  --backbone dlinear \
  --task weather \
  --loss mse \
  --data-root data/raw \
  --output reproduced_outputs/loss_weather_dlinear_mse

python scripts/run_modern_benchmark_panel.py \
  --model timesfm \
  --dataset weather \
  --data-root data/raw \
  --output reproduced_outputs/modern_weather_timesfm

python scripts/run_synthetic_panel.py \
  --suite direct_validation \
  --regime smooth_seasonal \
  --output reproduced_outputs/synthetic_smooth_direct
```

Use `scripts/make_tables.py` and `scripts/make_main_figures.py` only after a
result root contains the required rerun outputs. Treat these reruns as
additional evidence unless the reviewer explicitly decides to replace the
released source tables.

## Agent-assisted / agent-driven workflow

The bundled agent workflow lives in `agent_driven_astrolabe/`. It is a human
plus code-agent loop:

- The human owns the real need, horizon rationale, claim boundary, and final
  approval.
- The agent owns repeatable schema checks, metric aggregation, deterministic
  summaries, and draft report rendering.

### Model-free depth

This path uses the included agent examples and does not train or call models.
It demonstrates the workflow and file contracts only.

To render the branch matrix used by the agent workflow:

```bash
python agent_driven_astrolabe/scripts/describe_workflow_branches.py
```

From the artifact root:

```bash
cd agent_driven_astrolabe
python scripts/run_all.py \
  --task-cards examples/task_cards \
  --predictions examples/predictions/minimal_predictions.csv \
  --run-manifest examples/runs/run_manifest.csv
```

By default this writes:

```text
reproduced_outputs/agent_workflow_demo/task_card_validation.csv
reproduced_outputs/agent_workflow_demo/metric_views.csv
reproduced_outputs/agent_workflow_demo/metric_view_stability.csv
reproduced_outputs/agent_workflow_demo/normalization_sensitivity.csv
reproduced_outputs/agent_workflow_demo/loss_sensitivity.csv
reproduced_outputs/agent_workflow_demo/model_scope_check.csv
reproduced_outputs/agent_workflow_demo/final_report.md
```

The human review step is mandatory: read the task card, inspect every generated
CSV, and check `final_report.md` against `agent_driven_astrolabe/prompts/reviewer_gate.md`.
The demo proves that the agent pipeline is executable; it does not prove model
quality.

### Model-including depth

This path uses the same agent contracts after real model predictions have been
produced. The agent may help build or validate the run matrix, but model
training or model calls remain separate from the deterministic check scripts.

Required inputs:

- Task card Markdown or JSON describing decision context, target, horizon,
  split policy, metric plan, normalization plan, loss plan, model panel, seeds,
  and claim boundary.
- Prediction CSV with
  `task_id,dataset,horizon,context_length,model,normalization,loss,seed,window_id,step,y_true,y_pred,mase_denom`.
  The `mase_denom` value should come from the training-history scale for the
  corresponding task cell.
- Run manifest CSV with
  `task_id,dataset,horizon,model,normalization,loss,seed,status`.

Required order:

1. Human approves task cards and claim boundaries.
2. Agent builds or checks the run matrix.
3. Human approves the model-including run scope before compute.
4. Models are trained or called and write prediction CSVs.
5. Agent aggregates metrics and runs stability, normalization, loss, and model
   scope checks.
6. Agent renders a final Markdown report.
7. Human applies the reviewer gate before any claim is used.

Expected deterministic outputs:

```text
task_card_validation.csv
metric_views.csv
metric_view_stability.csv
normalization_sensitivity.csv
loss_sensitivity.csv
model_scope_check.csv
final_report.md
```

## Protocol layers

| Layer | Question | Human-led evidence | Agent-assisted evidence |
| --- | --- | --- | --- |
| Horizon alignment | Is the forecast horizon tied to a real decision need? | `docs/experiment_design.md` records the benchmark horizons and scope limits. | Task cards must state the decision, horizon unit, why shorter is insufficient, and why longer is weaker. |
| Metric-view stability | Do model winners change across metric views? | `astrolabe-audit rank`, `scripts/rebuild_claim_tables.py`, and `paper_artifacts/source_tables/03_real_metric_disagreement.csv`. | `metric_views.csv` and `metric_view_stability.csv`. |
| Normalization availability | Does the conclusion depend on train-only versus full-series statistics? | `paper_artifacts/source_tables/05_normalization_sensitivity.csv`. | `normalization_sensitivity.csv`. |
| Loss prior | Does training loss change a fixed-backbone conclusion? | `paper_artifacts/source_tables/07_loss_audit_seed_mean.csv` and `08_loss_best_vs_mse.csv`. | `loss_sensitivity.csv`. |
| Local ambiguity | Do near ties under a pointwise anchor hide structural differences? | `paper_artifacts/source_tables/04_real_near_tie_pairs.csv` and `paper_artifacts/evidence/ws2_near_ties/`. | Include near-tie results as explicit report evidence if the task requires local ambiguity analysis. |
| Mechanism and bounded utility | Do controlled diagnostics explain why the audit view differs? | `paper_artifacts/evidence/ws4_external_utility/` and `paper_artifacts/evidence/ws5_synthetic/`. | Keep event utility and synthetic checks explicitly bounded in the final report. |
| Model scope | Are model claims bounded by the panel that actually ran? | `docs/experiment_design.md`, `paper_artifacts/source_tables/06_modern_sanity_vs_real_best.csv`, and the source-table context files. | `model_scope_check.csv` and run manifest status fields. |

## Input and output contracts

| Entry point | Depth | Inputs | Outputs | Review use |
| --- | --- | --- | --- | --- |
| `python -m astrolabe_audit.cli score` | Model-free | Prediction CSV with `y_true,y_pred` and optional `sample_id,horizon_idx`; optional train-history CSV. | `metrics.csv`, `metrics_long.csv`. | Scores one fixed forecaster under the reusable audit metrics. |
| `python -m astrolabe_audit.cli rank` | Model-free | Manifest CSV with `model,predictions` and optional `history`. | `model_metrics.csv`, `winner_summary.csv`. | Compares fixed forecasters under all metric views. |
| `python scripts/run_smoke_tests.py` | Model-free | Included examples and compact source tables. | `reproduced_outputs/smoke_score/`, `reproduced_outputs/smoke_rank/`, `reproduced_outputs/claim_tables/`, `reproduced_outputs/main_claims/`, `reproduced_outputs/agent_workflow_demo/workflow_branches.md`. | Fast end-to-end check of CLI, claim rebuild, claim assertions, and branch-matrix logic. |
| `python scripts/rebuild_claim_tables.py` | Model-free | `paper_artifacts/source_tables/02_real_audit_clean.csv`. | `rebuilt_cellwise_winners.csv`, `rebuilt_winner_agreement_summary.csv`. | Recomputes core winner and agreement claims from released CSVs. |
| `python scripts/rebuild_all_main_claims.py` | Model-free | Released source tables plus current horizon-protocol evidence under `paper_artifacts/`. | `rebuilt_horizon_protocol_summary.csv`, `rebuilt_metric_disagreement_summary.csv`, `rebuilt_normalization_top5.csv`, `rebuilt_loss_top5_vs_mse.csv`, `rebuilt_modern_sanity_summary.csv`. | Rebuilds the wider main-claim summaries from current source-of-record artifacts. |
| `python scripts/assert_manuscript_claims.py` | Model-free | Released source tables and `configs/claim_expectations.json`. | Pass/fail claim-anchor check. | Fails if the source tables no longer support the recorded manuscript claim anchors. |
| `agent_driven_astrolabe/scripts/run_all.py` | Model-free or model-including after predictions exist | Task cards, prediction CSV, run manifest, protocol config. | `task_card_validation.csv`, `metric_views.csv`, `metric_view_stability.csv`, `normalization_sensitivity.csv`, `loss_sensitivity.csv`, `model_scope_check.csv`, `final_report.md`. | Produces an auditable agent-assisted report for human review. |
| `python scripts/run_synthetic_panel.py` | Model-including or generated-data rerun | Synthetic suite and regime arguments. | Synthetic metrics and response evidence under the selected output directory. | Optional mechanism rerun. |
| `python scripts/run_real_supervised_panel.py` | Model-including | Public raw dataset CSVs, model, dataset, scaling, horizon, and output path. | Per-run metrics, predictions, and metadata. | Optional real-panel rerun. |
| `python scripts/run_loss_panel.py` | Model-including | Panel type, backbone, task, loss, seed, data root, and output path. | Fixed-backbone loss-audit run artifacts. | Optional loss-prior rerun. |
| `python scripts/run_modern_benchmark_panel.py` | Model-including | Modern model, task or dataset, data root, horizon, and output path. | Modern-slice run artifacts. | Optional bounded modern-model sanity rerun. |
| `python scripts/make_tables.py` | Model-including postprocessing | Result root containing run outputs. | Aggregated table CSVs. | Regenerates tables from rerun outputs. |
| `python scripts/make_main_figures.py` | Model-including postprocessing | Result root containing table outputs. | Main figure PNGs. | Regenerates visual evidence from tables. |

## Claim-to-source mapping

| Manuscript claim or display | Primary source files | Quick check |
| --- | --- | --- |
| Horizon-protocol endpoints change winners in `2/8` benchmark-grid datasets and `7/8` task-grounded datasets. | `paper_artifacts/evidence/horizon_protocol/legacy_common_deep_short_vs_long_summary.csv`, `practical_v3_deep_short_vs_long_summary.csv`, and `practical_horizon_protocol_common_datasets.yaml`. | Run `scripts/rebuild_all_main_claims.py` and inspect `rebuilt_horizon_protocol_summary.csv`. |
| MAE and ASTROLABE-Full disagree on `5/6` datasets under `oracle_global`; they disagree on `9/12` dataset-normalization cells overall. | `paper_artifacts/source_tables/02_real_audit_clean.csv`, `03_real_metric_disagreement.csv`, `paper_artifacts/submission_tables/table1_summary.csv`, `paper_artifacts/figures/fig1_benchmark_conclusions.png`. | Run `scripts/rebuild_claim_tables.py` and inspect `rebuilt_winner_agreement_summary.csv`. |
| ASTROLABE-Full matches the proxy construct more often than MAE or the legacy point score in the real panel. | `paper_artifacts/source_tables/03_real_metric_disagreement.csv`. | Inspect the winner-match and correlation columns. |
| Near ties under pointwise anchors remain structurally ambiguous. | `paper_artifacts/source_tables/04_real_near_tie_pairs.csv`, `paper_artifacts/evidence/ws2_near_ties/near_tie_protocol.md`, `near_tie_sensitivity_summary.csv`. | Confirm the near-tie rule and concordance summaries. |
| Normalization changes selected deep-model behavior, especially PatchTST on Traffic and Weather. | `paper_artifacts/source_tables/05_normalization_sensitivity.csv`, `paper_artifacts/figures/fig4_preprocessing_regime.png`. | Inspect the `astrolabe_full_delta` column. |
| Training loss can act as a hidden evaluation prior under a fixed backbone. | `paper_artifacts/source_tables/07_loss_audit_seed_mean.csv`, `08_loss_best_vs_mse.csv`, `paper_artifacts/figures/fig5_loss_hidden_prior.png`. | Compare each best loss against the MSE row for the same dataset and backbone. |
| TimesFM improves selected cells but does not erase the need for audit-oriented evaluation. | `paper_artifacts/source_tables/06_modern_sanity_vs_real_best.csv`, `paper_artifacts/figures/fig6_modern_sanity_and_routing.png`. | Inspect `beats_best_real_on_astrolabe` and `beats_best_real_on_mae`. |
| Event-sensitive utility checks favor the structured audit view in a bounded setting. | `paper_artifacts/evidence/ws4_external_utility/external_utility_summary.md`, `external_utility_rank_alignment.csv`. | Verify that the summary calls these bounded checks, not deployment utility. |
| Synthetic equal-anchor cases show why a single metric can hide structural differences. | `paper_artifacts/source_tables/09_synthetic_evidence_en.md`, `paper_artifacts/source_tables/09_synthetic_evidence_zh.md`, `paper_artifacts/evidence/ws5_synthetic/`, `paper_artifacts/figures/fig3_synthetic_mechanism.png`. | Inspect the equal-anchor cases and synthetic regime summary. |

## Reporting rules

- State the entry line: human-led normal workflow or agent-assisted /
  agent-driven workflow.
- State the execution depth: model-free claim checking/scoring or
  model-including rerun.
- State the metric view and scaling regime in every winner claim.
- Report horizon as part of the audited cell, not only as a step count.
- Treat `oracle_global` as an audit condition, not as a deployment protocol.
- Treat proxy utility as construct-level evidence because it overlaps with
  ASTROLABE-Full.
- Treat event utility checks as bounded downstream checks, not deployment-level
  cost functions.
- Keep model claims inside the observed model panel and the released source
  tables unless a human reviewer explicitly accepts replacement rerun outputs.
