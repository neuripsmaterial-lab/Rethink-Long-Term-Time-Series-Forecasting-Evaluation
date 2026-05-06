# Modern-model sanity provenance

This note describes the source-table context for
`06_modern_sanity_vs_real_best.csv`.

- Model adapter: `audit_loss_bench/tsfm.py`.
- Retained model-scope table: TimesFM deterministic point forecasts.
- Checkpoint identifier used by the adapter: `google/timesfm-2.0-500m-pytorch`.
- Backend selection: `cuda` when available, otherwise `cpu`.
- Forecast mode: deterministic point forecast truncated to the configured
  horizon.
- Mock fallback: not used for retained source-table values. The mock fallback
  exists only for local plumbing tests and must not be used for paper claims.
- Checkpoints and model caches are not redistributed in this artifact.

The default reviewer path does not require modern-model installation. To rerun
the bounded modern slice, install the optional stack:

```bash
python -m pip install -e ".[dev,experiment,modern]"
```

Network access or a pre-populated Hugging Face cache may be required by the
underlying model packages.
