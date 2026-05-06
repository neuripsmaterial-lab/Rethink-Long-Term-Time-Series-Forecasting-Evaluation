# ASTROLABE Final Evaluation Summary

## Metadata

| Field | Value |
| --- | --- |
| Task name | `<task name>` |
| Task id | `<stable_id>` |
| Summary version | `<v0.1>` |
| Date | `<YYYY-MM-DD>` |
| Final state | `<ready-for-implementation / ready-with-disclosures / needs-revision / blocked>` |
| Synthesis owner | `<name or role>` |

## Artifact Inventory

| Artifact | Path | Status | Notes |
| --- | --- | --- | --- |
| Task card | `<path>` | `<ready/needs-data/etc.>` | `<notes>` |
| Metric review | `<path>` | `<pass/revise/blocked>` | `<notes>` |
| Normalization review | `<path>` | `<pass/revise/blocked>` | `<notes>` |
| Loss review | `<path>` | `<pass/revise/blocked>` | `<notes>` |
| Experiment manifest | `<path>` | `<available/missing/not-needed>` | `<notes>` |

## Decision Summary

State the final decision in one paragraph. Include whether implementation can proceed and what must be disclosed.

## Accepted Task Definition

- Real need: `<summary>`
- Stakeholder or process: `<summary>`
- Decision affected: `<summary>`
- Forecast issue time: `<summary>`
- Target interval: `<summary>`
- Horizon policy: `<summary>`
- Output type: `<summary>`

## Accepted Metric Plan

| Metric | Direction | Unit | Required Slices | Baseline Comparison | Decision Rationale |
| --- | --- | --- | --- | --- | --- |
| `<metric>` | `<lower/higher>` | `<unit/unitless>` | `<slices>` | `<baseline>` | `<rationale>` |

Rejected or deferred metrics:

| Metric | Reason | Required Action |
| --- | --- | --- |
| `<metric>` | `<reason>` | `<action>` |

## Accepted Normalization Plan

| Quantity | Rule | Fit On | Aggregation Weight | Degenerate Case Rule |
| --- | --- | --- | --- | --- |
| `<quantity>` | `<rule>` | `<split/context>` | `<weight>` | `<rule>` |

## Accepted Loss And Selection Plan

| Use | Loss/Score | Mask | Reduction | Alignment Note |
| --- | --- | --- | --- | --- |
| Training | `<loss>` | `<mask>` | `<reduction>` | `<note>` |
| Validation | `<loss or metric>` | `<mask>` | `<reduction>` | `<note>` |
| Checkpoint selection | `<criterion>` | `<mask>` | `<reduction>` | `<note>` |

## Leakage And Reproducibility Contract

Required controls:

- Split manifest: `<required file or rule>`
- Scaler fit boundary: `<train-only / other explicit rule>`
- Forbidden data: `<future targets, test statistics, unavailable metadata, etc.>`
- Required seeds: `<seed list or policy>`
- Required config fields: `<fields>`
- Required result fields: `<fields>`

## Implementation Contract For Code Agents

1. `<exact implementation requirement>`
2. `<exact implementation requirement>`
3. `<exact implementation requirement>`

## Audit Checklist

- Real-need alignment checked: `<yes/no>`
- Horizon justification checked: `<yes/no>`
- Input availability and leakage checked: `<yes/no>`
- Metric implementation checked: `<yes/no>`
- Normalization implementation checked: `<yes/no>`
- Loss and selection alignment checked: `<yes/no>`
- Baselines run and reported: `<yes/no>`
- Result slices present: `<yes/no>`
- Degenerate cases tested: `<yes/no>`
- Claim boundaries documented: `<yes/no>`

## Open Owner Decisions

| Decision | Options | Impact | Owner |
| --- | --- | --- | --- |
| `<decision>` | `<options>` | `<impact>` | `<owner>` |

## Required Code Or Configuration Changes

| Area | Required Change | File/Module | Blocking? |
| --- | --- | --- | --- |
| `<area>` | `<change>` | `<path or module>` | `<yes/no>` |

## Claim Boundaries

Supported claims:

- `<claim>`

Unsupported claims:

- `<claim>`

## Changed Paths

List every file changed while preparing this summary.

- `<path>`
