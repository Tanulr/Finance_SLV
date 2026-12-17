# How `andres_nn` compares with the team's branches

Team repository https://github.com/Tanulr/Finance_SLV, read (never written) on 2026-12-17. Branch heads were unchanged since
2026-12-15: `slv-neural-network` @ ef99e8f, `hmm_model` @ 805f0e3, `pairs_algo` @ 223ff87. Earlier commits that hold some
of the numbers people quote: `hmm_model` @ 459833f, `pairs_algo` @ 7e15f4f. Read-only copies are in `reference/`
(each folder has a `SOURCE.md`); 2024+ daily data was not copied.

People: Nick = pairs trading; Andres + Thanushree (Thanu) = neural-network prediction (`slv-neural-network` stage 1, and
`andres_nn` stage 2); Jessica + Michael = HMM regime switching. (Git authors: `tanul` on slv-neural-network, `jessp60` on
hmm_model and on the latest pairs_algo commit, Nick Weda on earlier pairs_algo commits.)

## Design side by side (latest commits)

| | `andres_nn` (this folder) | `slv-neural-network` (Andres + Thanu) | `hmm_model` 805f0e3 (Jessica + Michael) | `pairs_algo` 223ff87 (Nick) |
|---|---|---|---|---|
| Train | 2007-05 to 2016-12-31 | 2007 to 2016-12-31 | 2006 to 2016-12-31 | 2015-01-01 to 2019-12-31 |
| Validation | 2017-2019 | 2017-2019 | 2017-2019 | none (fixed parameters) |
| Test | 2020-2023 walk-forward, refit every 63 days | 2020-2023 ("diagnostic"), one fit | from 2020, **no end date**: saved outputs run to 2026-12-11 | 2020-01-01 to 2023-12-29 |
| Sealed 2024+ | never downloaded | downloaded to 2026-12-04, cut before features | **downloaded and used** (`TEST_END` defined but unused) | not downloaded by the code; the committed CSV runs to 2026-11-18 |
| Execution | signal at close t, fill at open t+1 | same | position at close t earns close t to close t+1 (trades at the signal's own close) | close signal, open-to-open returns |
| Costs | 5 bps per unit of turnover; 0.5%/yr assumed borrow on shorts | 5 bps (sensitivity 0/5/10/25) | 5 bps per unit of position change | **none** |
| Models | DLinear, NLinear, GRU, LSTM (direction + meta-labeling); VIX/stress rules; realized/EWMA/GARCH sizing; gates and ensemble | zero, mean, momentum, ridge, boosted trees, MLP, LSTM (return regression) | Gaussian HMM + trend filter; trend + vol target | rolling-OLS SLV/GLD z-score pairs; 20/50 SMA trend |
| Selection | validation Sharpe, rules fixed in advance | validation MSE | validation Sharpe over grids | none |
| Multiple testing | circular-shift timing test + Bonferroni over 89 counted trials | block bootstrap CIs | none | none |

## Common window, same convention (Table A of `Andres_SLV_NN_final.ipynb`, section 9)

Walk-forward 2020-2023; signal at close t, fill at next open; 5 bps per unit of turnover; same metric code. Teammates'
pipelines were **re-run** from their own code at the pinned commits with every download capped before 2024
(`team_rerun.py`, outputs in `reference/team_rerun/`). HMM positions are re-priced with next-open execution; pairs returns
(already next-open) get 5 bps on both legs added by us. Full table: `results/team_common_window_A.csv`.

| Owner | Strategy | Ann. mean | Ann. vol | Sharpe | CAGR | Max DD | Avg exposure |
|---|---|---|---|---|---|---|---|
| Andres | Buy and hold SLV | 11.52% | 32.66% | 0.35 | 6.33% | -40.96% | 100% |
| Andres | Selected NN (D all / GRU / long-only) | 1.42% | 10.68% | 0.13 | 0.85% | -17.96% | 19.2% |
| Andres | Best rule on validation (S3 long only when VIX high) | 10.47% | 24.66% | 0.42 | 7.67% | -33.83% | 38.0% |
| Thanu + Andres | slv MLP, 1-session (validation-selected), re-run | -2.97% | 25.36% | -0.12 | -6.05% | -38.01% | 63.2% |
| Thanu + Andres | slv MLP, 5-session (validation-selected), re-run | 6.21% | 26.21% | 0.24 | 2.79% | -39.74% | 82.6% |
| Thanu + Andres | buy and hold (their ledger) | 12.45% | 32.70% | 0.38 | 7.31% | -40.96% | 100% |
| Jessica + Michael | HMM regime + trend, re-priced | -6.51% | 17.52% | -0.37 | -7.74% | -42.02% | 38.4% |
| Jessica + Michael | Trend + vol target, re-priced | -5.55% | 15.11% | -0.37 | -6.48% | -36.97% | 40.0% |
| Nick | SLV/GLD pairs (z = 2) + 5 bps | -3.15% | 10.05% | -0.31 | -3.60% | -23.42% | 59.4% (gross, both legs) |
| Nick | SMA 20/50 trend + 5 bps | 8.35% | 23.75% | 0.35 | 5.70% | -35.07% | 51.3% |

Same window in the teammates' **own** conventions (Table B, `results/team_own_conventions_B.csv`): HMM regime + trend
-1.90% mean / Sharpe -0.11 (close-to-close); pairs -2.96% / 10.04% vol / Sharpe -0.29 without costs (matches the
notebook's reported -2.96%, 10.04%, -12.93% cumulative, -23.28% max DD); SMA 20/50 trend without costs 8.64% / 23.75%.

## Numbers as reported in the team repository (different windows/definitions; Table C)

Full list with file and commit: `reference/reported_numbers.csv`. Check of the "known values": `reference/known_values_check.csv`.

| Known value | Where it comes from | Status |
|---|---|---|
| Thanu buy-and-hold 12.45% / 32.70% / CAGR 7.31% | slv-neural-network ef99e8f `reports/initial_comparison/metrics.csv` | confirmed; the re-run reproduces it exactly |
| Thanu selected MLP -5.34% (1-session), 4.56% (5-session) | same file | confirmed in the file; the re-run gives -2.97% / 6.21% (MLP training is not bit-reproducible across machines); same models selected |
| HMM split train to 2018, validation 2019-2021, test 2022+ | hmm_model 459833f | outdated: 805f0e3 uses train to 2016 / validation 2017-2019 |
| HMM best variants Sharpe ~0.93; buy-and-hold 21.49% / 38.55% | hmm_model 459833f `results/hmm_test_metrics.csv` (unchanged at 805f0e3) | confirmed in the file, **not valid**: test 2022-01-04 to 2026-12-04 includes the sealed period |
| Pairs: start 2015, test from 2023, cointegration p = 0.1764, pairs -8.63%, trend 73.48%, SLV 83.65% | pairs_algo 7e15f4f notebook outputs | confirmed for 7e15f4f, **not valid**: test 2023-01-03 to 2026-11-18 includes the sealed period. Latest 223ff87: p = 0.2912, test 2020-2023 |

## Points that matter for the joint report

1. **On the common window and convention, nothing in the team beats buy-and-hold's Sharpe (0.35) by much**, and nothing
   in `andres_nn` is significant after the multiple-testing correction. The highest teammate Sharpe in Table A is Nick's
   SMA 20/50 trend (0.35, equal to buy-and-hold) with half the exposure.
2. **`hmm_model`'s published numbers use the sealed period and trade at the signal's own close.** On 2020-2023 with
   next-open execution, HMM regime + trend has Sharpe -0.37; in its own convention -0.11. Its committed `results/*.csv`
   are from the older 459833f split and were not regenerated.
3. **`pairs_algo` has no costs**; adding 5 bps per unit of turnover moves the pairs Sharpe from -0.29 to -0.31. SLV and
   GLD are not cointegrated in its training window (p = 0.29).
4. **`slv-neural-network` and `andres_nn` share the same design**, so they are directly comparable; both find no
   reliable neural-network edge. Stage 2 adds a direction task, meta-labeling, DLinear/NLinear, long/short, volatility
   sizing, regime/stress features, purged walk-forward and significance testing.
5. `PRIOR_TRIALS = 24` in `andres_nn` is an estimate of earlier variants ("first notebook"); whether it equals the 24
   stage-1 experiments is unconfirmed.
