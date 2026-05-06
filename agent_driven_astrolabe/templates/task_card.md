# ASTROLABE Task Card

## Metadata

| Field | Value |
| --- | --- |
| Task name | `<short descriptive name>` |
| Task id | `<stable_id>` |
| Version | `<v0.1>` |
| Owner | `<name or role>` |
| Date | `<YYYY-MM-DD>` |
| Status | `<draft / ready / needs-data / needs-owner-decision / blocked>` |

## Human Confirmation Gate

The task card is not executable evidence until a human confirms it. For JSON or
YAML cards, include:

```yaml
human_confirmation:
  status: confirmed
  reviewer_role: <human role, not an agent name>
  confirmed_date: <YYYY-MM-DD>
  locked_config_hash: <hash, version id, or immutable config tag>
  notes: <optional short note>
```

The validator treats missing or non-confirmed gates as hard failures. Agents may
draft this section, but only the human confirmation fixes the task card and
claim boundary.

## Real-Need Statement

State the real operational, scientific, or user-facing need in one paragraph.

- Stakeholder or downstream process: `<who uses the output>`
- Decision affected: `<what action changes because of the prediction>`
- Consequence of error: `<what happens when the model is wrong>`
- Minimum useful performance: `<threshold, baseline comparison, or qualitative requirement>`

## Horizon Rationale

| Item | Specification |
| --- | --- |
| Forecast issue time | `<when prediction is made>` |
| Target interval | `<what future interval is predicted>` |
| Requested horizon | `<e.g., 96 steps / 30 days / 12 months>` |
| Minimum useful horizon | `<shortest horizon that still supports the decision>` |
| Maximum justified horizon | `<longest horizon still tied to the real need>` |
| Horizon weighting | `<uniform / decision-weighted / reported separately>` |

Explain why this horizon is needed. If the horizon is inherited from a benchmark convention, state what real need now justifies keeping it.

## Dataset And Splits

| Field | Specification |
| --- | --- |
| Dataset source | `<name/path/url if allowed>` |
| Unit of observation | `<series/entity/window/sample>` |
| Sampling cadence | `<regular/irregular and interval>` |
| Train split | `<date/entity/rule>` |
| Validation split | `<date/entity/rule>` |
| Test split | `<date/entity/rule>` |
| Exclusions | `<invalid entities, time spans, labels, or conditions>` |
| Required manifests | `<files that record split and run membership>` |

## Input Schema

| Name | Type | Shape/Cadence | Allowed At Issue Time | Notes |
| --- | --- | --- | --- | --- |
| `<feature>` | `<numeric/categorical/text/etc.>` | `<shape>` | `<yes/no>` | `<constraints>` |

## Target Schema

| Name | Type | Unit | Valid Range | Missingness Rule | Notes |
| --- | --- | --- | --- | --- | --- |
| `<target>` | `<numeric/event/rank/etc.>` | `<unit>` | `<range>` | `<mask/drop/impute>` | `<constraints>` |

## Prediction Contract

| Field | Specification |
| --- | --- |
| Output type | `<point / quantile / distribution / event probability / rank / class / other>` |
| Output shape | `<batch, horizon, variable, quantile, etc.>` |
| Required identifiers | `<entity_id, issue_time, horizon, target_name, etc.>` |
| Valid value constraints | `<bounds, monotonicity, probability simplex, etc.>` |
| Submission format | `<file/table/schema>` |

## Leakage Boundaries

List information that is allowed and forbidden.

| Source | Allowed? | Rule |
| --- | --- | --- |
| Future target values | `No` | `<exact boundary>` |
| Test split statistics | `No` | `<exact boundary>` |
| Calendar or known-future covariates | `<yes/no>` | `<availability rule>` |
| Entity metadata | `<yes/no>` | `<availability rule>` |

## Baselines

| Baseline | Purpose | Required? | Implementation Notes |
| --- | --- | --- | --- |
| Naive / persistence | `<sanity floor>` | `<yes/no>` | `<details>` |
| Seasonal naive | `<seasonality floor>` | `<yes/no>` | `<details>` |
| Simple learned baseline | `<modeling floor>` | `<yes/no>` | `<details>` |
| Existing reference model | `<comparability>` | `<yes/no>` | `<details>` |

## Metric Plan

| Metric | Direction | Unit | Reporting Slices | Rationale |
| --- | --- | --- | --- | --- |
| `<metric>` | `<lower/higher>` | `<unit/unitless>` | `<by horizon/entity/etc.>` | `<why it matches need>` |

## Normalization Plan

| Quantity | Normalization Basis | Fit On | Degenerate Case Rule | Rationale |
| --- | --- | --- | --- | --- |
| `<metric/loss/target>` | `<raw/train-only scale/etc.>` | `<train/validation/etc.>` | `<epsilon/drop/flag>` | `<why fair>` |

## Loss And Selection Plan

| Use | Loss/Score | Scale | Reduction | Rationale |
| --- | --- | --- | --- | --- |
| Training | `<loss>` | `<raw/normalized/transformed>` | `<batch/horizon/entity>` | `<why compatible>` |
| Validation | `<loss or metric>` | `<scale>` | `<reduction>` | `<why compatible>` |
| Checkpoint selection | `<criterion>` | `<scale>` | `<reduction>` | `<why compatible>` |

## Evaluation Conditions/Checks

- Need check: `<pass/revise/blocked and reason>`
- Horizon check: `<pass/revise/blocked and reason>`
- Information check: `<pass/revise/blocked and reason>`
- Outcome check: `<pass/revise/blocked and reason>`
- Metric check: `<pass/revise/blocked and reason>`
- Normalization check: `<pass/revise/blocked and reason>`
- Loss check: `<pass/revise/blocked and reason>`
- Auditability check: `<pass/revise/blocked and reason>`

## Implementation Handoff

| Agent | Required Review | Blocking Questions |
| --- | --- | --- |
| Metric-review agent | `<what to validate>` | `<questions>` |
| Normalization-review agent | `<what to validate>` | `<questions>` |
| Loss-review agent | `<what to validate>` | `<questions>` |
| Synthesis agent | `<what to integrate>` | `<questions>` |

## Open Questions

1. `<question>`
2. `<question>`
3. `<question>`

## Claim Boundaries

State what this task can support and what it cannot support. Include limits from data coverage, horizon choice, metric choice, normalization, and baselines.
