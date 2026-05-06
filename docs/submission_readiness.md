# Submission readiness notes

This artifact is prepared for an evaluation and datasets style submission where the primary contribution is an empirical and methodological audit of forecasting evaluation practice.

## Recommended contribution framing

Use this framing:

> ASTROLABE is a lightweight audit layer for exposing evaluation-view, preprocessing-regime, and loss-prior dependence in long-horizon forecasting benchmarks.

Avoid this framing:

> ASTROLABE is a finished general-purpose forecasting benchmark platform.

Avoid this framing:

> ASTROLABE-Full is a universally correct replacement metric.

## What the artifact is meant to demonstrate

- The metric definitions are explicit and executable.
- The evaluation-layer workflow is documented as four explicit branches:
  human-led/model-free, human-led/model-including, agent-assisted/model-free,
  and agent-assisted/model-including.
- The paper tables are backed by released CSV artifacts.
- Reviewers can run a small end-to-end example quickly.
- The full experiment implementation is available for inspection.
- The release is anonymized and does not depend on local machine paths.

## What reviewers should not need to do

- Download large raw datasets to check the paper's main table logic.
- Rerun the complete 48-hour experiment plan.
- Inspect cluster job state, local logs, or model caches.
- Treat the artifact as a mature public software platform.
