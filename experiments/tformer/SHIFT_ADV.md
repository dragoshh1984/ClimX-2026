# Adversarial validation of the forcing space (covariate-shift diagnostic, forcings only)

Classifier: L2 logistic on Ghat, dGhat/dt, lnCO2, gSO2, gBC, gOM per year. AUC 0.5 = target years look like training years; 1 = fully separable. ESS = effective number of training rows under the density-ratio weights (of 337). Distance = nearest training year in standardized feature space (training-row sd units).

| target | AUC | CV AUC | ESS α=0.5 | ESS α=1 | top-weighted training years (α=1) | NN distance median / max (year) |
|---|---|---|---|---|---|---|
| ssp126 | 0.844 | 0.425 | 239 | 135 | ssp585:2100 (7.7), ssp585:2099 (6.7), ssp585:2098 (5.8), ssp585:2097 (5.1), ssp585:2096 (4.4) | 2.78 / 3.58 (2049) |
| ssp370 | 1.000 | 0.991 | 63 | 24 | ssp585:2016 (23.5), ssp126:2015 (23.1), ssp585:2015 (23.1), hist:2014 (22.2), ssp126:2016 (20.4) | 3.37 / 5.88 (2100) |
| ssp585 | 0.986 | 0.915 | 214 | 89 | ssp126:2026 (13.3), ssp126:2025 (12.6), ssp126:2027 (11.6), ssp126:2024 (10.0), ssp126:2023 (8.8) | 4.65 / 8.27 (2100) |
| ssp245 (deployment) | 0.844 | 0.469 | 292 | 203 | ssp370:2100 (4.7), ssp370:2099 (4.5), ssp370:2098 (4.4), ssp370:2097 (4.2), ssp370:2096 (4.1) | 2.39 / 3.13 (2100) |
