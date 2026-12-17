# How `andres_nn` compares with the team's branches

Snapshot of the team repository https://github.com/Tanulr/Finance_SLV as read on 2026-12-15.
Branches read (read-only, nothing was changed there): `main` (README only), `slv-neural-network` @ ef99e8f,
`hmm_model` @ 805f0e3, `pairs_algo` @ 223ff87. Re-check before writing the report, as the branches may have moved on.

## Design side by side

| | `andres_nn` (this folder) | `slv-neural-network` (Andres + Thanushree, per its README) | `hmm_model` (jessp60) | `pairs_algo` (Nick, jessp60) |
|---|---|---|---|---|
| Train | 2006/07 to 2016-12-31 | 2007 to 2016-12-31 | 2006 to 2016-12-31 | 2015-01-01 to 2019-12-31 |
| Validation | 2017-2019 | 2017-2019 | 2017-2019 | none |
| Test / walk-forward | 2020-2023 (walk-forward, refit every 63 days) | 2020-2023 ("diagnostic") | 2020 onward: **no end date applied** (see below) | 2020-01-01 to 2023-12-29 |
| Sealed 2024+ data | never downloaded | downloaded to 2026-12-04, then cut out before features (`lockbox_start`) | **downloaded and used** | not downloaded |
| Execution | signal at close t, fill open t+1, earn open t+1 to open t+2 | same | position at close t earns close t to close t+1 (trades at the signal's own close) | close-based signals, open-to-open returns |
| Trading cost | 5 bps per unit of turnover + 0.5%/yr short borrow fee (assumed) | 5 bps one-way (sensitivity 0/5/10/25) | 5 bps per unit of position change | none |
| Data | SLV + GLD, gold/silver/copper/platinum/palladium/oil futures, GDX, SIL, USD index, VIX, 10y yield, S&P 500 | SLV, GLD, SPY, UUP | SLV only | SLV, GLD |
| Models | DLinear, GRU (direction); VIX/stress rules; realized/EWMA/GARCH vol sizing | zero, mean, momentum, ridge, boosted trees, MLP, LSTM (return regression) | Gaussian HMM regimes + trend filter; trend + vol target | SLV/GLD rolling-OLS z-score pairs; 20/50 SMA trend |
| Selection | highest validation Sharpe (mechanical, fixed in advance) | lowest validation forecast MSE | highest validation Sharpe over grids | none (fixed parameters) |
| Multiple testing | Bonferroni over 56 counted trials + circular-shift timing test | block bootstrap | none | none |

## Points that matter for the joint report

1. **The `hmm_model` test results include the sealed period.** The notebook downloads SLV with no end date
   (`yf.download(ticker, start=START, ...)`) and defines `TEST_END = "2023-12-29"` but never uses it: the test index is
   `feat.loc[VAL_END:]`, i.e. everything after 2019. The committed `results/hmm_test_daily_returns.csv` runs to
   2026-12-04. Those result files were also committed on 2026-12-06, before the 2026-12-14 notebook update, so they may not
   match the current notebook. Its numbers are therefore not comparable with the 2020-2023 numbers here, and the 2024+
   data is no longer untouched for that strategy.
2. **`andres_nn` and `slv-neural-network` share the same design** (splits, open-to-open execution, 5 bps), so they can be
   compared directly. Buy-and-hold SLV 2020-2023 agrees across both: CAGR 6.3% here vs 7.31% there, annualized volatility
   32.7% in both (small differences come from data cleaning and the exact first/last day). This folder's Bonferroni bar
   counts `PRIOR_TRIALS = 24`, which the code describes as an estimate of the variants tried in "the first notebook"
   (`engine.py` says it was ported from a Colab notebook). That number matches the 24 experiments of `slv-neural-network`,
   but nothing in the code says they are the same experiments; confirm before writing so in the report.
3. **Both neural-network pipelines found no reliable edge.** There, the validation-selected MLP lost to buy-and-hold in
   2020-2023. Here, the validation-selected GRU had a walk-forward Sharpe of 0.13 against 0.35 for buy-and-hold, and no
   strategy passed the multiple-testing bar.
4. **The trend and volatility-target ideas overlap, but are not like-for-like.** `hmm_model`'s "Trend + vol target" is close
   to E4 here (vol-sized exposure), but it trades at the close it computes the signal from, chose a 0.20 target on
   validation, and its test includes 2024+. E4 here uses a 0.15 target fixed in advance and next-open execution.
5. **`pairs_algo` has no trading costs**, and has no validation period (its parameters are fixed, so that part is fine).
   Pairs trading rebalances often, so its net returns would be lower with costs.
