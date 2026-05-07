# WS2 Near-Tie Protocol

## Rule definition

For each `dataset × scaling × anchor` cell, all unordered model pairs are enumerated.

The **primary near-tie rule** is:

`abs(anchor gap) <= min(5% of within-cell anchor range, 25th percentile of all pairwise anchor gaps in that cell)`

Sensitivity settings are also computed under:

- `pct10`, `pct25`, `pct40` over pairwise anchor gaps
- `range2p5`, `range5`, `range10` over within-cell anchor range

Sign conventions:

- Positive anchor margin means the `left` model is better under the anchor.
- Positive ASTROLABE or proxy margin means the `left` model is better under that view.

## Primary-rule results

### `mae`

- Qualified pairs: `18`
- ASTROLABE/proxy concordant: `16/18`
- Anchor/proxy concordant: `9/18`
- Median |anchor margin|: `0.011502`
- Median |ASTROLABE margin|: `0.013949`

### `legacy_point_score`

- Qualified pairs: `16`
- ASTROLABE/proxy concordant: `15/16`
- Anchor/proxy concordant: `9/16`
- Median |anchor margin|: `0.003464`
- Median |ASTROLABE margin|: `0.017343`

## Sensitivity decision

The near-tie claim is retained only if ASTROLABE shows a concordance advantage under the primary rule and at least two sensitivity settings.

### `mae`

- Rules with positive ASTROLABE concordance advantage: `pct10, pct25, pct40, primary, range10, range2p5, range5`
- Primary-rule retained: `True`
- At least two sensitivity rules retained: `True`

### `legacy_point_score`

- Rules with positive ASTROLABE concordance advantage: `pct10, pct25, pct40, primary, range10, range2p5, range5`
- Primary-rule retained: `True`
- At least two sensitivity rules retained: `True`

## Output files

- Exhaustive candidates: `artifacts/v13_upgrade/ws2/all_pair_candidates.csv`
- Primary-rule subset: `artifacts/v13_upgrade/ws2/near_tie_primary_rule.csv`
- Sensitivity summary: `artifacts/v13_upgrade/ws2/near_tie_sensitivity_summary.csv`

Total exhaustive candidate rows: `240`
Primary-rule rows exported: `34`
