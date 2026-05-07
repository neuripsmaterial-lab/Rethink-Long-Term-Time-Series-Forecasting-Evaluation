# WS3 Bootstrap Summary

- Bootstrap replicates: `1000`
- Random seed: `20260410`
- Point-estimate AST-vs-MAE winner disagreements: `9/12`
- Bootstrap AST-vs-MAE disagreement count: mean `5.71/12`, 95% CI `[2, 9]`
- Share of replicates with disagreement count at least the point estimate: `0.051`
- Share of replicates with AST-vs-MAE disagreement in at least 75% of cells: `0.051`
- ASTROLABE-Full beats MAE on winner-match rate in `0.998` of replicates
- ASTROLABE-Full beats legacy on winner-match rate in `0.998` of replicates
- ASTROLABE-Full has smaller mean rank gap than MAE in `1.000` of replicates
- ASTROLABE-Full has smaller mean rank gap than legacy in `1.000` of replicates

## Winner stability highlights

- `electricity / oracle_global / ASTROLABE-Full` modal winner: `patchtst` with probability `0.758`
- `electricity / train_frozen / MAE` modal winner: `patchtst` with probability `0.753`
- `electricity / oracle_global / MAE` modal winner: `patchtst` with probability `0.697`
- `electricity / train_frozen / ASTROLABE-Full` modal winner: `patchtst` with probability `0.694`
- `exchange / train_frozen / proxy_utility_construct` modal winner: `patchtst` with probability `0.691`
- `traffic / train_frozen / ASTROLABE-Full` modal winner: `ridge` with probability `0.686`
- `exchange / oracle_global / proxy_utility_construct` modal winner: `patchtst` with probability `0.682`
- `traffic / train_frozen / MAE` modal winner: `ridge` with probability `0.674`
- `traffic / train_frozen / proxy_utility_construct` modal winner: `ridge` with probability `0.623`
- `exchange / train_frozen / ASTROLABE-Full` modal winner: `patchtst` with probability `0.586`
- `electricity / oracle_global / proxy_utility_construct` modal winner: `patchtst` with probability `0.576`
- `exchange / oracle_global / ASTROLABE-Full` modal winner: `patchtst` with probability `0.548`
- `weather / oracle_global / proxy_utility_construct` modal winner: `dlinear` with probability `0.546`
- `weather / train_frozen / MAE` modal winner: `naive` with probability `0.543`
- `weather / oracle_global / MAE` modal winner: `naive` with probability `0.531`
- `etth1 / oracle_global / proxy_utility_construct` modal winner: `dlinear` with probability `0.510`
- `traffic / oracle_global / MAE` modal winner: `ridge` with probability `0.504`
- `traffic / oracle_global / proxy_utility_construct` modal winner: `patchtst` with probability `0.499`
- `electricity / train_frozen / proxy_utility_construct` modal winner: `patchtst` with probability `0.498`
- `traffic / oracle_global / ASTROLABE-Full` modal winner: `patchtst` with probability `0.482`
- `weather / train_frozen / proxy_utility_construct` modal winner: `ridge` with probability `0.474`
- `etth1 / train_frozen / MAE` modal winner: `naive` with probability `0.461`
- `etth1 / train_frozen / proxy_utility_construct` modal winner: `dlinear` with probability `0.450`
- `etth1 / oracle_global / MAE` modal winner: `naive` with probability `0.426`
- `etth1 / oracle_global / ASTROLABE-Full` modal winner: `dlinear` with probability `0.372`
- `ettm1 / oracle_global / proxy_utility_construct` modal winner: `patchtst` with probability `0.357`
- `weather / train_frozen / ASTROLABE-Full` modal winner: `naive` with probability `0.350`
- `ettm1 / oracle_global / ASTROLABE-Full` modal winner: `patchtst` with probability `0.335`
- `weather / oracle_global / ASTROLABE-Full` modal winner: `dlinear` with probability `0.334`
- `etth1 / train_frozen / ASTROLABE-Full` modal winner: `dlinear` with probability `0.332`
- `ettm1 / train_frozen / MAE` modal winner: `naive` with probability `0.327`
- `ettm1 / train_frozen / proxy_utility_construct` modal winner: `patchtst` with probability `0.324`
- `ettm1 / oracle_global / MAE` modal winner: `naive` with probability `0.323`
- `ettm1 / train_frozen / ASTROLABE-Full` modal winner: `ridge` with probability `0.320`
- `exchange / oracle_global / MAE` modal winner: `patchtst` with probability `0.279`
- `exchange / train_frozen / MAE` modal winner: `patchtst` with probability `0.270`

## Rank-agreement CI highlights

- `ASTROLABE-Full / winner_matches_proxy_construct`: point estimate `0.667`, bootstrap mean `0.719`, 95% CI `[0.498, 0.917]`
- `ASTROLABE-Full / mean_abs_rank_diff_to_proxy_construct`: point estimate `0.600`, bootstrap mean `0.548`, 95% CI `[0.333, 0.767]`
- `ASTROLABE-Full / rank_corr_with_proxy_construct`: point estimate `0.750`, bootstrap mean `0.758`, 95% CI `[0.608, 0.875]`
- `ASTROLABE-Min / winner_matches_proxy_construct`: point estimate `0.417`, bootstrap mean `0.425`, 95% CI `[0.167, 0.750]`
- `ASTROLABE-Min / mean_abs_rank_diff_to_proxy_construct`: point estimate `0.767`, bootstrap mean `0.846`, 95% CI `[0.600, 1.100]`
- `ASTROLABE-Min / rank_corr_with_proxy_construct`: point estimate `0.717`, bootstrap mean `0.626`, 95% CI `[0.450, 0.783]`
- `MAE / winner_matches_proxy_construct`: point estimate `0.250`, bootstrap mean `0.333`, 95% CI `[0.083, 0.583]`
- `MAE / mean_abs_rank_diff_to_proxy_construct`: point estimate `1.367`, bootstrap mean `1.195`, 95% CI `[0.967, 1.433]`
- `MAE / rank_corr_with_proxy_construct`: point estimate `0.167`, bootstrap mean `0.321`, 95% CI `[0.133, 0.508]`
- `legacy_pointwise / winner_matches_proxy_construct`: point estimate `0.250`, bootstrap mean `0.335`, 95% CI `[0.083, 0.583]`
- `legacy_pointwise / mean_abs_rank_diff_to_proxy_construct`: point estimate `1.367`, bootstrap mean `1.194`, 95% CI `[0.967, 1.433]`
- `legacy_pointwise / rank_corr_with_proxy_construct`: point estimate `0.183`, bootstrap mean `0.322`, 95% CI `[0.142, 0.508]`
