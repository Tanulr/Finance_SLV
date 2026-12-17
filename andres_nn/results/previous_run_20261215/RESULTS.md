# Results of the automatic run

Data: 2007-05-01 to 2023-12-29 (4197 rows, 53 features). Sealed test (2024+) never downloaded.
Splits: train to 2016-12-31; validation 2017-01-01 to 2019-12-31; walk-forward 2020-01-01 to 2023-12-31.
Execution: decide at close t, fill at open t+1, earn open t+1 to open t+2. Costs: 5 bps on turnover; short borrow fee 0.5%/yr (assumption).
Frozen constants from training: {"spx_q05": -0.019663167532675208, "vix_q75": 23.209999084472656, "vix_q25": 13.960000038146973}
Trials counted (prior ~24 + this run): 56. Bonferroni bar for p_timing: 0.00089.
Device: cpu. Seeds per fit: 3. Models: ['dlinear', 'gru'].

## E1. Do the articles' claims hold in our data? (2007-2019 only)

### By VIX regime (cutoffs = training quartiles)

| regime | days | corr_SLV_SPX | corr_GLD_SPX | beta_SLV | beta_GLD | SLV_next_ann_mean | t_stat |
|---|---|---|---|---|---|---|---|
| low | 934 | 0.095 | 0.002 | 0.272 | 0.004 | -0.109 | -0.952 |
| mid | 1555 | 0.176 | 0.042 | 0.362 | 0.049 | 0.013 | 0.109 |
| high | 702 | 0.227 | 0.001 | 0.281 | 0.001 | 0.426 | 1.721 |
| ALL | 3191 | 0.190 | 0.010 | 0.298 | 0.009 | 0.068 | 0.785 |

### Baur-Lucey style tail test

| q | asset | b1 | z_b1 | b1_plus_b2 | z_total | verdict |
|---|---|---|---|---|---|---|
| 0.050 | SLV | 0.304 | 5.114 | 0.287 | 2.825 | no haven (total>0, significant) |
| 0.050 | GLD | 0.036 | 1.007 | -0.036 | -0.499 | total effect not different from zero |
| 0.010 | SLV | 0.336 | 6.671 | 0.146 | 0.855 | total effect not different from zero |
| 0.010 | GLD | 0.041 | 1.286 | -0.120 | -1.021 | total effect not different from zero |

## E2. Rule-based regime strategies

| period | strategy | ann_mean | ann_std | sharpe | cagr | max_dd | avg_abs_pos | p_timing | matched_bh_sharpe | beats_bh_sharpe | significant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | buy and hold | 0.042 | 0.169 | 0.247 | 0.028 | -0.251 | 1.000 |  |  | False | False |
| validation | S1 cash when VIX high | 0.003 | 0.165 | 0.016 | -0.011 | -0.297 | 0.960 | 0.956 | 0.248 | False | False |
| validation | S2 short when VIX high | -0.037 | 0.169 | -0.217 | -0.050 | -0.357 | 1.000 | 0.956 | 0.248 | False | False |
| validation | S3 long only when VIX high | 0.034 | 0.034 | 0.979 | 0.034 | -0.038 | 0.040 | 0.041 | 0.248 | True | False |
| validation | S4 cash 10d after bad S&P day | -0.010 | 0.152 | -0.065 | -0.021 | -0.273 | 0.832 | 0.882 | 0.248 | False | False |
| validation | S5 long only 10d after bad S&P day | 0.047 | 0.072 | 0.647 | 0.045 | -0.064 | 0.168 | 0.119 | 0.248 | True | False |
| walk_forward | buy and hold | 0.115 | 0.327 | 0.353 | 0.063 | -0.410 | 1.000 |  |  | False | False |
| walk_forward | S1 cash when VIX high | -0.007 | 0.214 | -0.030 | -0.029 | -0.302 | 0.620 | 0.835 | 0.353 | False | False |
| walk_forward | S2 short when VIX high | -0.130 | 0.327 | -0.398 | -0.168 | -0.710 | 1.000 | 0.835 | 0.353 | False | False |
| walk_forward | S3 long only when VIX high | 0.105 | 0.247 | 0.425 | 0.077 | -0.338 | 0.380 | 0.215 | 0.353 | True | False |
| walk_forward | S4 cash 10d after bad S&P day | 0.091 | 0.244 | 0.375 | 0.064 | -0.308 | 0.674 | 0.364 | 0.353 | True | False |
| walk_forward | S5 long only 10d after bad S&P day | 0.014 | 0.217 | 0.063 | -0.010 | -0.338 | 0.326 | 0.601 | 0.353 | False | False |

## E3. Feature groups x model x sizing (direction task)

| period | features | n_feat | model | sizing | auc | ann_mean | ann_std | sharpe | cagr | max_dd | avg_abs_pos | p_timing | matched_bh_sharpe | beats_bh_sharpe | significant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | A silver-only | 27 | dlinear | long-only | 0.499 | -0.002 | 0.008 | -0.269 | -0.002 | -0.019 | 0.006 | 0.664 | 0.248 | False | False |
| validation | A silver-only | 27 | dlinear | long/short | 0.499 | -0.012 | 0.028 | -0.437 | -0.013 | -0.067 | 0.139 | 0.619 | -0.248 | False | False |
| validation | A silver-only | 27 | gru | long-only | 0.450 | -0.007 | 0.008 | -0.898 | -0.008 | -0.028 | 0.025 | 0.951 | 0.248 | False | False |
| validation | A silver-only | 27 | gru | long/short | 0.450 | -0.014 | 0.012 | -1.221 | -0.014 | -0.047 | 0.051 | 0.942 | -0.248 | False | False |
| validation | B +gold | 36 | dlinear | long-only | 0.523 | 0.003 | 0.009 | 0.338 | 0.003 | -0.017 | 0.020 | 0.267 | 0.248 | True | False |
| validation | B +gold | 36 | dlinear | long/short | 0.523 | 0.003 | 0.017 | 0.170 | 0.003 | -0.024 | 0.074 | 0.229 | -0.248 | False | False |
| validation | B +gold | 36 | gru | long-only | 0.447 | -0.002 | 0.005 | -0.509 | -0.002 | -0.011 | 0.010 | 0.736 | 0.248 | False | False |
| validation | B +gold | 36 | gru | long/short | 0.447 | -0.017 | 0.022 | -0.775 | -0.017 | -0.063 | 0.096 | 0.787 | -0.248 | False | False |
| validation | C +VIX/stocks/USD/oil | 36 | dlinear | long-only | 0.588 | 0.003 | 0.014 | 0.177 | 0.002 | -0.022 | 0.031 | 0.358 | 0.248 | False | False |
| validation | C +VIX/stocks/USD/oil | 36 | dlinear | long/short | 0.588 | 0.007 | 0.022 | 0.338 | 0.007 | -0.029 | 0.099 | 0.131 | -0.248 | True | False |
| validation | C +VIX/stocks/USD/oil | 36 | gru | long-only | 0.475 | 0.001 | 0.004 | 0.348 | 0.001 | -0.007 | 0.006 | 0.211 | 0.248 | True | False |
| validation | C +VIX/stocks/USD/oil | 36 | gru | long/short | 0.475 | -0.007 | 0.018 | -0.385 | -0.007 | -0.040 | 0.097 | 0.386 | -0.248 | False | False |
| validation | D all | 48 | dlinear | long-only | 0.552 | -0.002 | 0.010 | -0.205 | -0.002 | -0.018 | 0.018 | 0.586 | 0.248 | False | False |
| validation | D all | 48 | dlinear | long/short | 0.552 | -0.012 | 0.032 | -0.365 | -0.012 | -0.077 | 0.156 | 0.522 | -0.248 | False | False |
| validation | D all | 48 | gru | long-only | 0.500 | 0.015 | 0.023 | 0.650 | 0.015 | -0.031 | 0.066 | 0.108 | 0.248 | True | False |
| validation | D all | 48 | gru | long/short | 0.500 | 0.005 | 0.033 | 0.153 | 0.004 | -0.048 | 0.165 | 0.199 | -0.248 | False | False |
| validation | E all + stress/VIX-regime | 53 | dlinear | long-only | 0.526 | -0.010 | 0.014 | -0.676 | -0.010 | -0.040 | 0.032 | 0.878 | 0.248 | False | False |
| validation | E all + stress/VIX-regime | 53 | dlinear | long/short | 0.526 | -0.014 | 0.031 | -0.438 | -0.014 | -0.082 | 0.149 | 0.608 | -0.248 | False | False |
| validation | E all + stress/VIX-regime | 53 | gru | long-only | 0.442 | -0.003 | 0.012 | -0.262 | -0.003 | -0.025 | 0.030 | 0.638 | 0.248 | False | False |
| validation | E all + stress/VIX-regime | 53 | gru | long/short | 0.442 | -0.016 | 0.032 | -0.511 | -0.017 | -0.066 | 0.159 | 0.624 | -0.248 | False | False |
| walk_forward | A silver-only | 27 | dlinear | long-only | 0.533 | 0.026 | 0.058 | 0.453 | 0.025 | -0.082 | 0.077 | 0.188 | 0.353 | True | False |
| walk_forward | A silver-only | 27 | dlinear | long/short | 0.533 | 0.006 | 0.072 | 0.079 | 0.003 | -0.096 | 0.148 | 0.345 | 0.353 | False | False |
| walk_forward | A silver-only | 27 | gru | long-only | 0.522 | 0.022 | 0.051 | 0.435 | 0.021 | -0.058 | 0.115 | 0.257 | 0.353 | True | False |
| walk_forward | A silver-only | 27 | gru | long/short | 0.522 | 0.013 | 0.056 | 0.224 | 0.011 | -0.058 | 0.147 | 0.377 | 0.353 | False | False |
| walk_forward | B +gold | 36 | dlinear | long-only | 0.533 | 0.040 | 0.066 | 0.611 | 0.039 | -0.084 | 0.116 | 0.125 | 0.353 | True | False |
| walk_forward | B +gold | 36 | dlinear | long/short | 0.533 | 0.025 | 0.071 | 0.348 | 0.022 | -0.090 | 0.152 | 0.241 | 0.353 | False | False |
| walk_forward | B +gold | 36 | gru | long-only | 0.527 | 0.024 | 0.041 | 0.590 | 0.024 | -0.046 | 0.084 | 0.144 | 0.353 | True | False |
| walk_forward | B +gold | 36 | gru | long/short | 0.527 | 0.002 | 0.052 | 0.038 | 0.001 | -0.108 | 0.121 | 0.493 | 0.353 | False | False |
| walk_forward | C +VIX/stocks/USD/oil | 36 | dlinear | long-only | 0.520 | 0.054 | 0.080 | 0.671 | 0.052 | -0.093 | 0.128 | 0.104 | 0.353 | True | False |
| walk_forward | C +VIX/stocks/USD/oil | 36 | dlinear | long/short | 0.520 | 0.021 | 0.092 | 0.232 | 0.017 | -0.143 | 0.185 | 0.313 | 0.353 | False | False |
| walk_forward | C +VIX/stocks/USD/oil | 36 | gru | long-only | 0.507 | 0.004 | 0.070 | 0.062 | 0.002 | -0.139 | 0.129 | 0.642 | 0.353 | False | False |
| walk_forward | C +VIX/stocks/USD/oil | 36 | gru | long/short | 0.507 | -0.007 | 0.072 | -0.097 | -0.010 | -0.145 | 0.155 | 0.679 | 0.353 | False | False |
| walk_forward | D all | 48 | dlinear | long-only | 0.518 | 0.060 | 0.084 | 0.711 | 0.058 | -0.090 | 0.113 | 0.096 | 0.353 | True | False |
| walk_forward | D all | 48 | dlinear | long/short | 0.518 | 0.026 | 0.097 | 0.269 | 0.022 | -0.157 | 0.187 | 0.227 | 0.353 | False | False |
| walk_forward | D all | 48 | gru | long-only | 0.524 | 0.014 | 0.107 | 0.133 | 0.008 | -0.180 | 0.192 | 0.568 | 0.353 | False | False |
| walk_forward | D all | 48 | gru | long/short | 0.524 | 0.006 | 0.116 | 0.055 | -0.000 | -0.186 | 0.241 | 0.542 | 0.353 | False | False |
| walk_forward | E all + stress/VIX-regime | 53 | dlinear | long-only | 0.516 | 0.063 | 0.089 | 0.705 | 0.060 | -0.101 | 0.133 | 0.096 | 0.353 | True | False |
| walk_forward | E all + stress/VIX-regime | 53 | dlinear | long/short | 0.516 | 0.042 | 0.094 | 0.442 | 0.038 | -0.132 | 0.185 | 0.193 | 0.353 | True | False |
| walk_forward | E all + stress/VIX-regime | 53 | gru | long-only | 0.530 | 0.047 | 0.098 | 0.482 | 0.044 | -0.132 | 0.204 | 0.203 | 0.353 | True | False |
| walk_forward | E all + stress/VIX-regime | 53 | gru | long/short | 0.530 | 0.035 | 0.103 | 0.343 | 0.031 | -0.131 | 0.236 | 0.296 | 0.353 | False | False |

Validation-selected configuration (highest validation Sharpe): ('D all', 'gru', 'long-only')

## E4. Volatility forecasts and sizing

### How well each forecast predicts the next 5-day realised volatility

| period | forecast | n | spearman_vs_next5d_vol | rmse_log |
|---|---|---|---|---|
| validation | realized21 | 754 | 0.027 | 0.487 |
| validation | ewma | 754 | 0.050 | 0.478 |
| validation | garch | 754 | 0.069 | 0.541 |
| walk_forward | realized21 | 1001 | 0.246 | 0.516 |
| walk_forward | ewma | 1001 | 0.276 | 0.502 |
| walk_forward | garch | 1001 | 0.261 | 0.502 |

### Strategies

| period | strategy | ann_mean | ann_std | sharpe | cagr | max_dd | avg_abs_pos | p_timing | beats_bh_sharpe | significant |
|---|---|---|---|---|---|---|---|---|---|---|
| validation | NN signal, no vol sizing | 0.017 | 0.090 | 0.190 | 0.013 | -0.179 | 0.304 | 0.315 | False | False |
| validation | buy and hold x vol-size (realized21) | 0.036 | 0.149 | 0.240 | 0.025 | -0.235 | 0.891 | 0.469 | False | False |
| validation | NN signal x vol-size (realized21) | 0.024 | 0.078 | 0.315 | 0.022 | -0.155 | 0.269 | 0.229 | True | False |
| validation | buy and hold x vol-size (ewma) | 0.038 | 0.148 | 0.256 | 0.027 | -0.237 | 0.889 | 0.381 | True | False |
| validation | NN signal x vol-size (ewma) | 0.023 | 0.078 | 0.290 | 0.020 | -0.156 | 0.270 | 0.246 | True | False |
| validation | buy and hold x vol-size (garch) | 0.037 | 0.127 | 0.291 | 0.029 | -0.196 | 0.768 | 0.209 | True | False |
| validation | NN signal x vol-size (garch) | 0.021 | 0.070 | 0.295 | 0.018 | -0.136 | 0.240 | 0.243 | True | False |
| walk_forward | NN signal, no vol sizing | 0.109 | 0.279 | 0.390 | 0.072 | -0.373 | 0.681 | 0.339 | True | False |
| walk_forward | buy and hold x vol-size (realized21) | 0.018 | 0.178 | 0.103 | 0.002 | -0.267 | 0.564 | 0.953 | False | False |
| walk_forward | NN signal x vol-size (realized21) | 0.060 | 0.146 | 0.411 | 0.051 | -0.206 | 0.376 | 0.268 | True | False |
| walk_forward | buy and hold x vol-size (ewma) | 0.016 | 0.171 | 0.096 | 0.002 | -0.266 | 0.548 | 0.977 | False | False |
| walk_forward | NN signal x vol-size (ewma) | 0.046 | 0.141 | 0.325 | 0.037 | -0.213 | 0.364 | 0.409 | False | False |
| walk_forward | buy and hold x vol-size (garch) | 0.022 | 0.166 | 0.131 | 0.008 | -0.255 | 0.531 | 0.969 | False | False |
| walk_forward | NN signal x vol-size (garch) | 0.048 | 0.138 | 0.350 | 0.040 | -0.204 | 0.355 | 0.375 | False | False |

## Notes
- `significant` uses the circular-shift timing test with a multiple-testing bar; `beats_bh_sharpe` compares with buy-and-hold in the same period.
- A result that beats buy-and-hold in one period but not the other is not evidence of an edge.
