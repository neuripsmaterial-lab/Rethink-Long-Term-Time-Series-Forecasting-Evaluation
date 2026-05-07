# WS4 External Utility Summary

- Real-panel evaluated files: `60`
- Supplementary modern files: `4`
- Verdict: `strong`
- Combined-task loss counts vs MAE / legacy: `0` / `0`

## Panel summaries

### alert
- `MAE`: winner match `0.333`, mean abs rank diff `1.650`, rank corr `-0.006`
- `legacy_point_score`: winner match `0.333`, mean abs rank diff `1.650`, rank corr `-0.006`
- `ASTROLABE-Full`: winner match `0.583`, mean abs rank diff `1.233`, rank corr `0.331`

### turning_point
- `MAE`: winner match `0.083`, mean abs rank diff `1.400`, rank corr `0.129`
- `legacy_point_score`: winner match `0.167`, mean abs rank diff `1.333`, rank corr `0.200`
- `ASTROLABE-Full`: winner match `0.333`, mean abs rank diff `0.983`, rank corr `0.564`

### combined
- `MAE`: winner match `0.083`, mean abs rank diff `1.600`, rank corr `0.010`
- `legacy_point_score`: winner match `0.167`, mean abs rank diff `1.567`, rank corr `0.076`
- `ASTROLABE-Full`: winner match `0.333`, mean abs rank diff `1.017`, rank corr `0.550`

## Manuscript-ready wording

External downstream validation based on exceedance-alert detection and major turning-point recovery showed that ASTROLABE-Full matched or exceeded MAE and the legacy pointwise score on ranking agreement, with the clearest advantage on the more event-sensitive task.

## Notes

- `weather_probe` and `weather_probe2` were excluded from the supplementary modern slice.
- Modern supplementary rows are not pooled into the 12-cell real-panel decision summary.
