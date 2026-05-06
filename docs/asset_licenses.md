# Asset and license notes

Access dates: 2026-05-06.

The artifact does not redistribute raw benchmark datasets, external model checkpoints, or third-party model source trees. Full reruns expect public raw CSV files under `data/raw/`.

| Asset | Source | License or terms status | Use in this artifact |
| --- | --- | --- | --- |
| ETTh1, ETTm1 | ETDataset public project repository | CC BY-ND 4.0 as listed in the repository license | Public benchmark inputs for full reruns; raw CSV files are not redistributed. |
| Weather | MPI-BGC Jena weather station: https://www.bgc-jena.mpg.de/wetter/weather_data.html | CC BY 4.0 as listed on the source page | Public benchmark input for full reruns; raw CSV file is not redistributed. |
| Electricity | UCI ElectricityLoadDiagrams20112014: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 | CC BY 4.0 as listed on the UCI dataset page | Public benchmark input for full reruns; raw CSV file is not redistributed. |
| Traffic | Caltrans PeMS / common LTSF Traffic CSV: https://dot.ca.gov/programs/traffic-operations/mpr/pems-source | Processed CSV license not fully confirmed; users should follow Caltrans PeMS and processed-source terms | Public benchmark input for full reruns; raw or processed CSV file is not redistributed. |
| Exchange | Multivariate time-series data public project repository | No explicit license found during submission check | Public benchmark input for full reruns; raw CSV file is not redistributed. |
| DLinear model family | LTSF-Linear public project repository | Apache-2.0 as listed on the official repository page | Used as model family and citation basis; this artifact contains a lightweight implementation released under the artifact MIT license. |
| PatchTST model family | PatchTST official public project repository | Apache-2.0 as listed in the repository license | Used as model family and citation basis; this artifact contains a lightweight implementation released under the artifact MIT license. |
| TimesFM | Google Research TimesFM and `google/timesfm-2.0-500m-pytorch` checkpoint | Apache-2.0 as listed on the code repository and checkpoint page | Used for deterministic model-scope experiments; checkpoints are not redistributed. |
| ASTROLABE artifact code, generated tables, and figures | This anonymous supplemental artifact | MIT license in `LICENSE` | New code and generated claim-check assets for reviewer use. |
