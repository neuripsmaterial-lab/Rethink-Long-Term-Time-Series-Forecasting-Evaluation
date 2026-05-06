# Horizon Protocol Evidence

This folder keeps only common-baseline evidence for the ASTROLABE horizon/task-utility argument. It intentionally excludes the new method family and mixed method-comparison result tables.

## Files

- `practical_horizon_protocol_common_datasets.yaml`: dataset-specific practical horizon protocol excerpt for 8 common LTSF datasets.
- `practical_v3_deep_baseline_winners.csv`: practical-v3 best deep baseline per dataset and horizon from the source summary table.
- `practical_v3_deep_short_vs_long_summary.csv`: shortest vs longest practical horizon summary. The reported best deep baseline changes in 7/8 datasets.
- `legacy_common_deep_baseline_winners.csv`: legacy standard-horizon winners among common baselines only: TimeMixer, iTransformer, PatchTST, TimesNet, DLinear, Autoformer, and FEDformer.
- `legacy_common_deep_short_vs_long_summary.csv`: shortest vs longest legacy horizon summary among the same common baseline pool.
- `legacy_common_deep_rankings_96_vs_720.csv`: full MSE ranking for the same common baseline pool at horizon 96 and 720.
- `legacy_common_deep_rank_shift_96_to_720.csv`: per-model rank and MSE changes from horizon 96 to 720.

## Recommended Manuscript Use

For the most conservative claim, use `legacy_common_deep_rankings_96_vs_720.csv` and `legacy_common_deep_short_vs_long_summary.csv`: they use only TimeMixer, iTransformer, PatchTST, TimesNet, DLinear, Autoformer, and FEDformer.

Use `practical_v3_deep_short_vs_long_summary.csv` only as auxiliary evidence for decision-aligned horizons, because that source table reports the best deep baseline rather than every model's per-horizon score.

Bounded manuscript statement: horizon semantics can change which standard baseline looks strongest. Do not describe these files as evidence for any new method.
