# REPORT BRIEF: Andres's part of the SLV project (self-contained)

> **For the AI (or person) writing the report from this file.** Everything needed for Andres's section (max. 2 pages, up
> to 2 models) is here: what was tested, why, against which articles and theory, the exact numbers, and which parts belong
> in the report. Rules:
> 1. Use only the numbers in this file or in the files it names (`results/SUMMARY.md`, `results/*.csv`). Do not round them
>    into stronger claims.
> 2. **Nothing is statistically significant after correcting for multiple testing** (89 counted trials, Bonferroni bar
>    0.00056; no walk-forward strategy even reaches p < 0.05 uncorrected). Do not call any strategy "profitable", "an edge"
>    or "outperforming" without saying that.
> 3. Section 3 lists the articles. Only two were read in full by the assistant (Baur & Lucey 2010; Boubaker et al. 2020);
>    for the others only Andres's summaries are available. Do not attribute findings to them beyond those summaries.
> 4. Never report anything from 2024-01-01 onward: that period is sealed for the final shared test.

Repository: https://github.com/ar2002columbia/Finance_SLV_andres (branch `andres-nn-experiments`). Main file:
**`Andres_SLV_NN_final.ipynb`** (executed; every table and figure, with the question each section answers). Companion
files: `results/SUMMARY.md` (final numbers), `TEAM_COMPARISON.md` (teammates, common-window table), `DEVIATIONS.md`
(every design choice and change). `REPORT_NOTEBOOK.ipynb` is the earlier (2026-12-15) results notebook, kept for reference.

---

## 1. Project and Andres's role

Finance-class group project: trading strategies on the iShares Silver Trust ETF (**SLV**). Team repository:
https://github.com/Tanulr/Finance_SLV. Each member explores a different family of strategies on a shared timeline:

| Branch | Members | Approach |
|---|---|---|
| `slv-neural-network` | Andres and Thanushree (Thanu) | Stage 1: forecast-model comparison, from baselines to neural networks (24 experiments, return regression) |
| `andres_nn/` (this folder) | Andres | Stage 2: E1 hedge/safe-haven claim check, E2 VIX/stress rules, E3 neural direction classifiers and meta-labeling, E4 volatility sizing, a combination layer |
| `hmm_model` | Jessica and Michael | Hidden Markov regime model + trend filter; trend + volatility target |
| `pairs_algo` | Nick | SLV/GLD cointegration pairs trade; moving-average trend |

**Research question:** *Can silver returns be timed using (a) the hedge/safe-haven behaviour the literature attributes to
precious metals, (b) market-stress signals such as the VIX, or (c) neural networks using silver, gold and macro variables,
after realistic costs and an honest out-of-sample test?*

## 2. Shared design

* **Data:** Yahoo Finance daily, adjusted, downloaded with `end = 2024-01-01`. SLV plus GLD, gold/silver/copper/platinum/
  palladium/crude futures, GDX, SIL, US dollar index (DX-Y.NYB), VIX, 10-year yield (^TNX; FRED was not reachable), S&P 500.
  53 features in 5 nested groups, 4,197 trading days, 2007-05-01 to 2023-12-29. Stage 1 used SLV, GLD, SPY, UUP.
* **Splits:** train to 2016-12-31; validation 2017-2019 (all selection); walk-forward 2020-2023 (reporting only);
  **2024+ sealed, never downloaded** (asserted in the notebook).
* **Execution:** features at the close of day t, fill at the open of t+1, earn open t+1 to open t+2.
* **Costs:** 5 bps per unit of turnover; shorts pay an *assumed* 0.5%/yr borrow fee (sensitivity at 0% and 2%: section 8 of
  the notebook; it changes Sharpe ratios by at most a few hundredths).
* **Walk-forward:** expanding window, refit every 63 trading days; labels overlapping the next chunk are purged; scalers fit
  on the past only; 3 seeds (0, 1, 2) averaged. Leakage test on real data: predictions before a date are unchanged when all
  later features/labels are corrupted; positive control passes. 6 unit tests pass.
* **Selection:** every "best" row is chosen by **validation** Sharpe with a rule fixed in advance.
* **Significance:** circular-shift timing test (slides positions against returns; keeps exposure and persistence, destroys
  timing), exposure-matched buy-and-hold Sharpe, and Bonferroni over **89 counted trials** (24 estimated earlier + 65 in
  this notebook): bar = 0.05 / 89 = **0.00056**.
* **Reproducibility:** the notebook re-ran from an empty cache in about an hour on CPU; the network predictions were
  bit-identical across two runs, and the DLinear/GRU cells match the 2026-12-15 run (max Sharpe difference 5e-5).

## 3. Articles chosen by Andres (evidence base)

Access checked 2026-12-17 from the assistant's environment. "Read" = full text read; otherwise only Andres's summary is used.

| # | Article | Access | Claim used | Hypothesis / experiment it motivates | Does our evidence agree? |
|---|---|---|---|---|---|
| 1 | *Regime-contingent safe haven properties: Gold versus Silver during financial crises* (2026), Finance Research Letters, https://doi.org/10.1016/j.frl.2026.110765 (the class-presentation article) | **not readable** (HTTP 403) | Silver and gold vs the S&P 500 (6,611 daily obs.) behave differently by regime; in low-VIX recessions silver correlates positively and gold negatively with the market | **H1**: E1 regime table + interaction test; E2 VIX rules S1-S3 | Partly. In low VIX (2007-2019) silver's correlation with the S&P is +0.095 (z = 2.91), gold's is 0.002 (z = 0.07), i.e. about zero, not negative. No recession indicator was used, so the recession part is untested |
| 2 | *Hedging geopolitical risks with diverse commodities* (2025), Int. Review of Financial Analysis, https://doi.org/10.1016/j.irfa.2025.104129 | **not readable** (403) | Geopolitical-risk effects on 14 commodities (2000-2023) are short, a few days | **H2**: stress-event windows (bad S&P day within 5/10/20 days); rules S4/S5. The GPR index itself is **not** used | Not supported as a trading signal: S4/S5 walk-forward Sharpe 0.38 / 0.06 vs 0.35 for buy-and-hold, p = 0.36 / 0.60 |
| 3 | Boubaker, Cunado, Gil-Alana & Gupta (2020), *Global crises and gold as a safe haven: evidence from over seven and a half centuries of data*, Physica A, https://repository.up.ac.za/bitstream/handle/2263/73850/Boubaker_Global_2020.pdf | **read** | "Silver does not seem to possess the safe haven property over the period 1688-2018"; gold is a hedge against crises | Prior that silver should not be assumed to act like gold (E1) | **Yes**: silver's 5%-tail beta is +0.29 (z = 2.82): it falls with stocks |
| 4 | *Did precious metals serve as hedge and safe-haven alternatives to equity during COVID-19?*, https://doi.org/10.1177/09726527241251515 | **not readable** (SAGE 403) | Copula study: gold the best hedge/haven, silver next | Hedge-vs-haven framing; test tails separately (E1) | Gold yes; silver fails the 5% tail test, inconclusive at 1% |
| 5 | Baur & Lucey (2010), *Is gold a hedge or a safe haven? An analysis of stocks, bonds and gold*, Financial Review 45, 217-229, https://brianmlucey.com/wp-content/uploads/2011/05/gold_safehavenorhedge_fr.pdf | **read** | Hedge = uncorrelated/negative on average; safe haven = the same in extreme stress. Regression with 5%/2.5%/1% tail dummies; haven effect lasts about 15 trading days | E1 tail regression (5% and 1%); 5/10/20-day stress windows; 10-day rules | Gold: hedge and safe haven (b1 = 0.036, z = 1.01; tail beta -0.04 / -0.12). Silver: neither |
| 6-9 | Gold & crypto in wartime (FRL 2025, https://doi.org/10.1016/j.frl.2025.107230); Gold vs "digital gold" in Trump 2.0 (FRL 2026, https://doi.org/10.1016/j.frl.2025.109189); Bitcoin, gold and the USD, replication (FRL 2018, https://doi.org/10.1016/j.frl.2017.10.012); Bitcoin in the COVID-19 bear market (2020, https://pmc.ncbi.nlm.nih.gov/articles/PMC7246008/) | **not readable** (403 / captcha) | Methods context: event windows, volatility, correlation shifts, role of the USD | Stress windows; USD and volatility features (group C). Bitcoin is not modelled | Not tested directly |

Variable choices agreed with Andres: GLD -> group B; gold/silver ratio only as a stationary z-score; VIX -> regimes,
rules and group C; S&P 500 -> stress windows; USD index -> group C; Geopolitical Risk Index -> not used.

## 4. Theory and literature behind each model

These are standard references, added while preparing this brief, for the method each model uses.
**Check each against the original before citing.** Prefer Andres's articles (section 3) wherever they cover the same point.

| Hypothesis / model | Principle | Reference(s) |
|---|---|---|
| Null / benchmarks | Prices reflect available information, so simple forecasts should not beat the historical mean | Fama (1970), "Efficient Capital Markets: A Review of Theory and Empirical Work", *Journal of Finance*; Welch & Goyal (2008), "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction", *Review of Financial Studies* |
| Momentum baseline (stage 1) | Past returns predict future returns of the same asset | Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum", *Journal of Financial Economics* |
| Ridge / AR ridge (stage 1) | Shrinkage reduces overfitting with many weak predictors | Hoerl & Kennard (1970), "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics* |
| Boosted trees, MLP (stage 1) | Non-linear ML for return prediction; trees and shallow networks did best in a large study | Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics*; Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning", *Review of Financial Studies* |
| LSTM (stage 1, E3), GRU (E3) | Recurrent networks keep memory of a sequence; LSTMs applied to daily stock prediction; GRU is a lighter gated variant | Hochreiter & Schmidhuber (1997), "Long Short-Term Memory", *Neural Computation*; Fischer & Krauss (2018), "Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions", *European Journal of Operational Research*; Cho et al. (2014), "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation", *EMNLP* |
| DLinear, NLinear (E3) | A trend/remainder decomposition (DLinear) or last-value normalisation (NLinear) followed by linear layers matched or beat Transformers on long-horizon forecasting; strong, simple, modern benchmarks | Zeng, Chen, Zhang & Xu (2023), "Are Transformers Effective for Time Series Forecasting?", *AAAI* |
| Meta-labeling, triple-barrier labels (E3) | A secondary model decides whether to act on a primary rule's side (here SMA 50/200); labels from profit-take / stop-loss / time barriers | Lopez de Prado (2018), *Advances in Financial Machine Learning*, Wiley, ch. 3 |
| E1 hedge / safe-haven test | A *hedge* is uncorrelated or negatively correlated with stocks on average; a *safe haven* is so in extreme down markets. Tested with a regression including a tail-dummy slope | Baur & Lucey (2010), "Is Gold a Hedge or a Safe Haven? An Analysis of Stocks, Bonds and Gold", *Financial Review*; Baur & McDermott (2010), "Is Gold a Safe Haven? International Evidence", *Journal of Banking & Finance*; Hood & Malik (2013), "Is Gold the Best Hedge and a Safe Haven under Changing Stock Market Volatility?", *Review of Financial Economics* (also compares precious metals with the VIX) |
| E1/E2 VIX regimes | The VIX measures expected stock volatility, a "fear gauge" for market stress | Whaley (2000), "The Investor Fear Gauge", *Journal of Portfolio Management* |
| E3 feature groups | Cross-asset information (gold, USD, rates, oil, equities) may carry information about silver | Gu, Kelly & Xiu (2020); plus Andres's articles if they argue for specific drivers |
| E4 volatility sizing | Scaling exposure by inverse forecast volatility improves risk-adjusted returns in many assets | Moreira & Muir (2017), "Volatility-Managed Portfolios", *Journal of Finance*; Harvey, Hoyle, Korgaonkar, Rattray, Sargaison & Van Hemert (2018), "The Impact of Volatility Targeting", *Journal of Portfolio Management* |
| E4 EWMA / GARCH | Volatility clusters; EWMA with lambda = 0.94 is the industry standard; GARCH(1,1) models the persistence | J.P. Morgan/Reuters (1996), *RiskMetrics Technical Document*; Engle (1982), ARCH, *Econometrica*; Bollerslev (1986), "Generalized Autoregressive Conditional Heteroskedasticity", *Journal of Econometrics* |
| Testing methodology | Many back-tests produce false discoveries unless corrected; purging prevents label leakage; HAC standard errors handle autocorrelation | Harvey, Liu & Zhu (2016), "... and the Cross-Section of Expected Returns", *Review of Financial Studies*; White (2000), "A Reality Check for Data Snooping", *Econometrica*; Lopez de Prado (2018), *Advances in Financial Machine Learning*, Wiley; Newey & West (1987), *Econometrica* |
| Teammates (context only) | Regime switching; pairs / cointegration | Hamilton (1989), *Econometrica*; Gatev, Goetzmann & Rouwenhorst (2006), "Pairs Trading", *Review of Financial Studies*; Engle & Granger (1987), *Econometrica* |

## 5. Stage 1 results: forecast-model comparison (`slv-neural-network`)

Targets: 1- and 5-session open-to-open SLV returns. Features: SLV-only, or cross-asset (adds GLD, SPY, UUP). Long/cash
trading on the forecast sign, 2020-2023, after 5 bps costs. Source: `reference/slv_neural_network_initial/metrics.csv`.

| Model (validation-selected in **bold**) | Horizon | Features | Out-of-sample R^2 vs training mean | Direction accuracy | Sharpe | CAGR | Max drawdown |
|---|---|---|---|---|---|---|---|
| Buy-and-hold | | | | | 0.38 | 7.31% | -40.96% |
| **MLP** | 1 | SLV | -0.0035 | 48.3% | -0.22 | -8.12% | -38.07% |
| **MLP** | 5 | SLV | -0.0061 | 50.9% | 0.19 | 1.79% | -38.03% |
| Ridge (best diagnostic; *not* selected) | 5 | cross-asset | 0.0039 | 54.6% | 0.42 | 8.06% | -31.83% |
| LSTM | 1 | cross-asset | 0.0000 | 52.9% | 0.36 | 5.85% | -23.13% |
| Boosted trees | 5 | cross-asset | -0.0963 | 51.6% | 0.25 | 3.21% | -35.25% |

* Only 3 of 24 experiments have a positive out-of-sample R^2, and all are tiny (at most 0.007). Direction accuracy is 47-55%.
* The model chosen on validation (SLV-only MLP) lost to buy-and-hold at both horizons.
* Our re-run of this pipeline on pre-2024 data (`reference/team_rerun/`) reproduces buy-and-hold exactly but not the MLP
  rows (annual mean -2.97% / 6.21% vs -5.34% / 4.56%): neural training is not bit-reproducible across machines. The same
  models are selected. Quote the committed numbers above and mention this.
* **Conclusion:** return regression with standard ML models shows no usable predictability for SLV. This is the starting
  point that motivated stage 2.

## 6. Stage 2 results (`Andres_SLV_NN_final.ipynb`)

All performance numbers are net of costs, next-open execution. "Walk-forward" = 2020-01-01 to 2023-12-31.
Buy-and-hold SLV in the walk-forward: annual mean 11.52%, volatility 32.66%, Sharpe 0.35, CAGR 6.33%, max drawdown -40.96%.

### E1. Do the hedge / safe-haven claims hold? (2007-2019, descriptive)

| VIX regime | Days | Corr(SLV, S&P) | Corr(GLD, S&P) | Beta SLV | Beta GLD | SLV next-day mean (ann.) | t |
|---|---|---|---|---|---|---|---|
| Low (VIX <= 13.96) | 934 | 0.095 | 0.002 | 0.27 | 0.00 | -10.9% | -0.95 |
| Mid | 1555 | 0.176 | 0.042 | 0.36 | 0.05 | 1.3% | 0.11 |
| High (VIX >= 23.21) | 702 | 0.227 | 0.001 | 0.28 | 0.00 | 42.6% | 1.72 |

Baur-Lucey regression `r_asset = a + b1 r_SPX + b2 r_SPX x 1[S&P return in its worst q] + e`, Newey-West (5 lags):

| Tail | Asset | b1 (z) | b1 + b2 = tail beta (z) | Verdict |
|---|---|---|---|---|
| worst 5% | SLV | 0.304 (5.11) | 0.287 (2.82) | not a hedge; **not a safe haven** (falls with stocks) |
| worst 5% | GLD | 0.036 (1.01) | -0.036 (-0.50) | hedge and safe haven (uncorrelated) |
| worst 1% | SLV | 0.336 (6.67) | 0.146 (0.86) | inconclusive (not significantly positive; about 32 days) |
| worst 1% | GLD | 0.041 (1.29) | -0.120 (-1.02) | safe haven |

Plain verdicts (`results/e1_claim_verdicts.csv`): gold hedge **holds**; gold safe haven **holds**; silver hedge **does not
hold**; silver safe haven at 5% **does not hold**, at 1% **inconclusive**; "silver's link to stocks changes with the VIX"
**inconclusive** (correlation rises 0.10 -> 0.18 -> 0.23 from low to high VIX, but the interaction betas are not
significant: z = -0.84 high, -0.98 low); "silver does not behave like gold in stress" **holds**; FRL 2026 low-VIX claim:
**silver part holds, gold part does not** (gold's correlation is about zero, not negative); recession part untested.
Event study (20 days after a worst-5% S&P day): SLV -0.99% on the day, +0.63% after 20 days; GLD +0.04% then +1.50%;
S&P -3.11% then -1.77% (`results/e1_event_study.csv`, figure `fig_e1_event_study.png`).

### E2. VIX / stress rules (H1, H2)

| Rule | Validation Sharpe | Walk-forward Sharpe | Avg exposure (walk-forward) | p_timing (walk-forward) |
|---|---|---|---|---|
| Buy-and-hold | 0.25 | 0.35 | 100% | |
| S1 cash when VIX high | 0.02 | -0.03 | 62% | 0.83 |
| S2 short when VIX high | -0.22 | -0.40 | 100% (long or short) | 0.83 |
| **S3 long only when VIX high** (validation choice) | 0.98 | **0.42** | 38% | 0.22 |
| S4 cash 10 days after a bad S&P day | -0.06 | 0.38 | 67% | 0.36 |
| S5 long only 10 days after a bad S&P day | 0.65 | 0.06 | 33% | 0.60 |

S3's validation Sharpe came from 4% exposure; in the walk-forward it held SLV 38% of the time and beat buy-and-hold's
Sharpe (0.42 vs 0.35) but p = 0.22, far from the 0.00056 bar. Leaving silver in stress (S1, S2) hurt in both periods,
consistent with E1 and with high-VIX days being followed by rebounds (high-VIX next-day mean 42.6% annualised, t = 1.72).

### E3. Neural direction classifiers (the "NN" model)

Task: will SLV's open be higher in 5 sessions? Models **DLinear, NLinear, GRU, LSTM** on 60-day windows. Feature groups
(nested): A silver-only (27), B + gold (36), C + VIX/stocks/USD/oil (36), D all (48), E all + stress/VIX-regime flags (53).
Sizing long-only or long/short, position = clip((p - 0.5) x 4). **40 configurations**, all reported.

* Validation AUC 0.42-0.59 (mean by model: DLinear 0.538, NLinear 0.524, LSTM 0.474, GRU 0.463); walk-forward AUC 0.50-0.54
  (all four models 0.52). Probabilities stay near 0.5, so validation exposure is tiny (3% long-only, 12% long/short).
* **Validation-selected configuration: D all / GRU / long-only** (validation Sharpe 0.65 at 6.6% exposure). Walk-forward:
  annual mean 1.42%, volatility 10.68%, **Sharpe 0.13** vs 0.35 for buy-and-hold and 0.35 for exposure-matched
  buy-and-hold, average exposure 19%, max drawdown -17.96%, p = 0.57. Same selection and numbers as the 2026-12-15 run.
* **Rank correlation of validation vs walk-forward Sharpe across the 40 configurations: -0.07.** Validation ranking says
  nothing about later ranking.
* The highest walk-forward Sharpes are DLinear long-only (0.71 for D and E) at 11-13% exposure, p >= 0.096. They were not
  selected and are not significant. Do **not** present them as findings.
* Leave-one-block-out ablation of the selected configuration: removing any block lowers validation Sharpe (to -0.35 without
  gold, -0.25 without industrial metals, -0.28 without macro), but in the walk-forward removing gold or macro *raises* it
  (0.56, 0.46) and removing industrial metals lowers it (0.02). No consistent contribution from any block.
* **Meta-labeling** of SMA 50/200 (triple barrier, 10 days, +/- 1 sigma; 4 models on group E): validation choice DLinear
  (validation Sharpe 0.19). Walk-forward Sharpe 0.34 vs -0.12 for the SMA rule itself and 0.35 for buy-and-hold, 40%
  exposure, p = 0.37. It filters out much of the trend rule's 2020-2023 losses but does not beat buy-and-hold.
* Borrow-fee sensitivity for every long/short strategy: Sharpe changes by at most 0.02 between 0% and 2% a year.

### E4. Volatility-forecast sizing (15% target, fixed in advance)

| Strategy (walk-forward) | Sharpe | Ann. volatility | Max drawdown | Avg exposure | p |
|---|---|---|---|---|---|
| Buy-and-hold | 0.35 | 32.7% | -41.0% | 100% | |
| Buy-and-hold x vol-size (realized 21d / EWMA / GARCH) | 0.10 / 0.10 / 0.13 | 17.8% / 17.1% / 16.6% | -26.7% / -26.6% / -25.5% | 53-56% | >= 0.95 |
| NN on/off signal (selected GRU, 1[p > 0.5]), no sizing | 0.39 | 27.9% | -37.3% | 68% | 0.34 |
| **NN signal x vol-size (realized 21d)** (validation choice) | **0.41** | 14.6% | -20.6% | 38% | 0.27 |
| NN signal x vol-size (EWMA / GARCH) | 0.33 / 0.35 | 14.1% / 13.8% | -21.3% / -20.4% | 36% | 0.41 / 0.38 |

Forecast quality (Spearman with next 5-day realised volatility): 0.03-0.07 in validation, 0.25-0.28 in walk-forward; EWMA
best, GARCH adds nothing. Vol sizing roughly halves volatility and drawdowns; it lowers buy-and-hold's Sharpe and leaves
the NN signal's about unchanged. Note: E4's NN signal is on/off (the package's definition), not the graded E3 position.

### Combination layer (on the selected NN)

| Combination | Validation Sharpe | Walk-forward Sharpe | Avg exposure (wf) | p (wf) |
|---|---|---|---|---|
| C1 NN x VIX gate (flat when VIX high) | -0.28 | 0.29 | 35% | 0.39 |
| C2 NN x stress-window gate | -0.10 | 0.57 | 40% | 0.18 |
| C3 NN x GARCH vol sizing | 0.29 | 0.35 | 36% | 0.38 |
| C4 best two on validation (C3 + C2) | -0.03 | 0.56 | 22% | 0.17 |
| **C5 equal-weight ensemble of the 4 models** (validation choice) | 0.71 | **0.36** | 12% | 0.28 |

C5's validation Sharpe came from 2.3% average exposure.

### Overall

68 walk-forward strategy results (66 with a timing test); 26 beat buy-and-hold's Sharpe before correction; **none has
p < 0.05 even uncorrected** (smallest 0.096), and none passes the Bonferroni bar of 0.00056 over 89 trials. Together with
stage 1: *no exploitable timing edge in SLV in 2017-2023 after costs*. The robust findings are descriptive (E1: silver is
not a safe haven, gold is) and about risk (E4: vol sizing halves volatility and drawdowns).

### Main table for the report (walk-forward 2020-2023; `results/MAIN_results_table.csv`)

| Strategy | Ann. mean | Ann. vol | Sharpe | CAGR | Max DD | Avg exposure | p_timing |
|---|---|---|---|---|---|---|---|
| Buy and hold SLV | 11.52% | 32.66% | 0.35 | 6.33% | -40.96% | 100% | |
| Exposure-matched buy and hold (at the NN's 19% exposure) | 2.21% | 6.26% | 0.35 | | | 19.17% | |
| SMA 50/200 trend | -3.29% | 26.87% | -0.12 | -6.72% | -43.25% | 56.76% | 0.90 |
| Selected NN: D all / GRU / long-only | 1.42% | 10.68% | 0.13 | 0.85% | -17.96% | 19.17% | 0.57 |
| Best rule (validation): S3 long only when VIX high | 10.47% | 24.66% | 0.42 | 7.67% | -33.83% | 37.97% | 0.22 |
| Best vol-sized (validation): NN signal x vol-size (realized 21d) | 6.02% | 14.65% | 0.41 | 5.07% | -20.58% | 37.61% | 0.27 |
| Best combination (validation): C5 ensemble of 4 models | 2.78% | 7.78% | 0.36 | 2.51% | -8.94% | 12.40% | 0.28 |
| Thanu + Andres stage 1: SLV MLP, 1-session (re-run) | -2.97% | 25.36% | -0.12 | -6.05% | -38.01% | 63.20% | |
| Thanu + Andres stage 1: SLV MLP, 5-session (re-run) | 6.21% | 26.21% | 0.24 | 2.79% | -39.74% | 82.60% | |
| Jessica + Michael: HMM regime + trend (re-priced) | -6.51% | 17.52% | -0.37 | -7.74% | -42.02% | 38.37% | 0.92 |
| Nick: SLV/GLD pairs + 5 bps | -3.15% | 10.05% | -0.31 | -3.60% | -23.42% | 59.40% | |

Figures: `results/fig_main_equity_drawdown.png` (equity, log scale, + drawdowns) and `results/fig_vix_regimes.png`.

## 7. What to put in the report (2 pages, up to 2 models)

| Component | Recommendation | Why (relevance / innovation / result) | Relation to teammates |
|---|---|---|---|
| **Model 1: neural direction classifier (E3)**: 4 architectures x 5 feature groups, purged walk-forward, validation-selected GRU | **Include** (main table row, one paragraph, the rank-correlation diagnostic) | Andres's assigned NN role; modern models (DLinear/NLinear 2023) and a classification design; honest negative result with a clear diagnostic (validation vs walk-forward rank correlation -0.07) | **Builds on** stage 1 with Thanu (same splits/costs) and **differs** from it: direction classification vs return regression; 53 cross-asset/stress features vs 4 tickers; walk-forward vs one fit |
| **Model 2: VIX-regime / safe-haven strategy (E1 + E2, S3)** | **Include** (one table or the VIX figure, the claim verdicts, the S3 row) | Directly tests the class-presentation article (FRL 2026) and Baur-Lucey; the clearest, most interpretable result (gold yes, silver no); S3 is the best rule chosen in advance | **Unique** in the team; observable VIX thresholds contrast with the HMM's latent regimes |
| E4 volatility sizing | One or two sentences + the main-table row | Risk control: halves volatility and drawdowns, Sharpe 0.41 vs 0.35, not significant | Complements the HMM branch's trend + vol target (which has no forecast scoring and uses the sealed period) |
| Meta-labeling, combinations (C1-C5), ablation | One sentence or appendix | Show the protocol was thorough; nothing significant | |
| Stage 1 model ladder | Short mention as the foundation, coordinated with Thanu | Clear negative: no model beats the mean | Shared work; avoid writing it twice |
| DLinear walk-forward "winners" (Sharpe 0.71) | Appendix only, labelled "not selected" | Selecting them would be look-ahead | |

**Suggested narrative:** (1) the literature says gold is a hedge/safe haven, and some say silver is too -> (2) E1: true for
gold, false for silver; silver co-moves *more* with stocks as the VIX rises -> (3) so leaving silver in stress (S1/S2)
fails; only "buy silver in high-VIX rebounds" (S3) beats buy-and-hold on Sharpe, not significantly -> (4) neural
classifiers with gold, macro and stress features do no better than chance out of sample (AUC 0.52) and validation rankings
do not carry over -> (5) volatility sizing changes the risk profile, not the risk-adjusted return. **Methodological point:**
the protocol (validation-only selection, purged walk-forward, next-open fills, costs, timing test, Bonferroni over all 89
trials, sealed 2024+) is what turns attractive numbers (validation Sharpe 0.98, walk-forward 0.71) into the correct
conclusion: no evidence of an edge.

## 8. Relationship to teammates (common window; details in `TEAM_COMPARISON.md`)

* Same window 2020-2023, same next-open execution and 5 bps costs: Thanu's validation-selected MLPs (re-run) Sharpe -0.12
  (1-session) and 0.24 (5-session); HMM regime + trend -0.37; pairs + 5 bps -0.31; Nick's SMA 20/50 trend 0.35;
  buy-and-hold 0.35. Nobody in the team beats buy-and-hold by a meaningful margin.
* **Do not quote** the HMM Sharpe of ~0.93 or the pairs/trend cumulative returns -8.63% / 73.48% / 83.65%: they come from
  older commits whose test windows include the sealed 2024+ period (`reference/known_values_check.csv`).
* `hmm_model` trades at the signal's own close; `pairs_algo` has no costs. Both are fixed in Table A.

## 9. Limitations (state them)

4-year walk-forward (about 1,000 days) with a few distinct episodes; regime dependence (validation rankings did not carry
over); the 0.5%/yr borrow fee is assumed (0-2% changes Sharpe by at most 0.02); many trials (89, of which 24 are an
estimate of earlier variants); single asset, Yahoo data, ^TNX instead of FRED; 3 seeds, CPU; tiny validation exposures make
validation Sharpes noisy; 7 of the 9 articles could not be read in full; teammates' numbers were re-run under one
convention and differ from what they published. The sealed 2024+ test has not been run: run it **once**, on a strategy
fixed in advance, and do not use it to choose between strategies.

## 10. File map

| File | Content |
|---|---|
| `Andres_SLV_NN_final.ipynb` | The definitive executed notebook (sections 0-11) |
| `results/SUMMARY.md`, `results/MAIN_results_table.csv` | Final numbers and the report table |
| `results/*.csv`, `results/*.png` | Every table (E1-E4, grid, ablation, meta-labeling, combinations, significance, team tables) and figure |
| `results/run_manifest_final.json` | Versions, seeds, hyperparameters, data hash, run time |
| `results/previous_run_20261215/` | The earlier package run, kept for the reproduction check |
| `reference/` | Read-only team snapshots (`SOURCE.md` each), re-run outputs, `reported_numbers.csv`, `known_values_check.csv` |
| `team_rerun.py` | Re-runs teammates' code on pre-2024 data |
| `TEAM_COMPARISON.md`, `DEVIATIONS.md` | Team comparison; every choice and change |
| `REPORT_NOTEBOOK.ipynb` | Earlier results notebook (2026-12-15), kept |
| `data.py`, `engine.py`, `experiments.py`, `volatility.py`, `run.py`, `tests/` | The package (unchanged) |
