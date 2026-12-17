# REPORT BRIEF: Andres's part of the SLV project (self-contained)

> **For the AI (or person) writing the report from this file.** Everything needed for Andres's section is here: what was
> tested, why, against which theory, the exact numbers, and which parts belong in the report. Rules:
> 1. Use only the numbers in this file (or the files it names). Do not round them into stronger claims.
> 2. Nothing here is statistically significant after correcting for multiple testing. Do not describe any strategy as
>    "profitable", "an edge" or "outperforming" without saying that.
> 3. Cite only the references in section 4. **Section 3 is empty: the articles Andres chose were not available when this
>    file was written.** Ask Andres for them before writing the literature part, and map each one to the hypothesis it
>    motivates (section 3 has the table to fill in).
> 4. Never report anything from 2024-01-01 onward: that period is sealed for the final shared test.

Repository: https://github.com/ar2002columbia/Finance_SLV_andres (branch `andres-nn-experiments`). Companion files:
`REPORT_NOTEBOOK.ipynb` (all tables and figures with interpretation), `results/RESULTS.md` (raw numbers),
`TEAM_COMPARISON.md` (teammates' designs), `DEVIATIONS.md` (what had to change to run: nothing in the code).

---

## 1. Project and Andres's role

Finance-class group project: trading strategies on the iShares Silver Trust ETF (**SLV**). The team repository is
https://github.com/Tanulr/Finance_SLV. Each member explores a different family of strategies on a shared timeline:

| Branch | Members | Approach |
|---|---|---|
| `slv-neural-network` | Andres and Thanushree (credited in its README; committed by GitHub user `tanul`) | Stage 1: forecast-model comparison, from baselines to neural networks (24 experiments) |
| `andres_nn/` (this folder) | Andres | Stage 2: four experiments E1-E4: hedge/safe-haven tests, VIX/stress rules, neural direction classifiers with feature groups, volatility sizing |
| `hmm_model` | jessp60 | Hidden Markov regime model + trend filter; trend + volatility target |
| `pairs_algo` | Nick Weda, jessp60 | SLV/GLD cointegration pairs trade; moving-average trend |

**Andres's research question:** *Can silver returns be timed using (a) the hedge/safe-haven behaviour that the literature
attributes to precious metals, (b) market-stress signals such as the VIX, or (c) neural networks using silver, gold and
macro variables, after realistic costs and an honest out-of-sample test?*

## 2. Shared design (identical in both stages unless stated)

* **Data:** Yahoo Finance daily prices, adjusted. Stage 2 uses SLV plus GLD, gold/silver/copper/platinum/palladium/crude futures,
  GDX, SIL, the US dollar index, VIX, the 10-year Treasury yield and the S&P 500 (53 features, 4,197 trading days,
  2007-05-01 to 2023-12-29). Stage 1 uses SLV, GLD, SPY and UUP.
* **Splits:** train to 2016-12-31; validation 2017-2019; out-of-sample 2020-2023 ("walk-forward" in stage 2, "diagnostic" in
  stage 1); **2024 onward sealed** and never downloaded in stage 2 (stage 1 cut it off before building features).
* **Execution:** signal at the close of day t, fill at the open of t+1, earn open t+1 to open t+2, so there is no look-ahead.
* **Costs:** 5 bps per unit of turnover; shorts pay an *assumed* 0.5%/yr borrow fee (stage 2). Stage 1 also reports 0/10/25 bps.
* **Model choice is mechanical and made on validation only:** lowest validation MSE (stage 1), highest validation
  Sharpe (stage 2, rule fixed before seeing 2020-2023).
* **Stage 2 walk-forward:** expanding window, refit every 63 trading days; training labels that overlap the next chunk are
  purged; the scaler is fit only on past rows; 3 seeds averaged.
* **Significance (stage 2):** a circular-shift timing test slides each strategy's positions against the returns. This keeps
  the same exposure and persistence but destroys the timing; p is the share of shifts doing at least as well. It is compared
  with a **Bonferroni bar of 0.05 / 56 = 0.00089**, where 56 counts every trial, including an estimated 24 earlier variants
  (`PRIOR_TRIALS`). Each strategy is also compared with buy-and-hold and with an exposure-matched buy-and-hold.
* **Integrity checks:** 6 unit tests pass (features are causal, no walk-forward leakage, GARCH/EWMA are causal, costs and
  shorts are correct, the sealed period is never loaded, model shapes are correct). The real run needed **no code changes**
  (`DEVIATIONS.md`). Full run: 20.6 minutes on CPU, 3 seeds, models DLinear and GRU.

## 3. Articles chosen by Andres: TO BE FILLED IN

These were not available in the session that produced this file. The code refers to "the articles' claims" in E1
(gold/silver vs the S&P 500 by VIX regime, and the Baur-Lucey test), so at least one is likely about precious metals as
hedges or safe havens. Fill in this table and use it in the literature review:

| # | Article (authors, year, title, journal) | Claim it makes | Which hypothesis / model it motivates (E1-E4, stage 1) | Does our evidence agree? |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

## 4. Theory and literature behind each model

These are standard references, added while preparing this brief, for the method each model uses.
**Check each against the original before citing.** Prefer Andres's own articles (section 3) wherever they cover the same point.

| Hypothesis / model | Principle | Reference(s) |
|---|---|---|
| Null / benchmarks | Prices reflect available information, so simple forecasts should not beat the historical mean | Fama (1970), "Efficient Capital Markets: A Review of Theory and Empirical Work", *Journal of Finance*; Welch & Goyal (2008), "A Comprehensive Look at the Empirical Performance of Equity Premium Prediction", *Review of Financial Studies* |
| Momentum baseline (stage 1) | Past returns predict future returns of the same asset | Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum", *Journal of Financial Economics* |
| Ridge / AR ridge (stage 1) | Shrinkage reduces overfitting with many weak predictors | Hoerl & Kennard (1970), "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics* |
| Boosted trees, MLP (stage 1) | Non-linear ML for return prediction; trees and shallow networks did best in a large study | Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics*; Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning", *Review of Financial Studies* |
| LSTM (stage 1), GRU (E3) | Recurrent networks keep memory of a sequence; LSTMs applied to daily stock prediction; GRU is a lighter gated variant | Hochreiter & Schmidhuber (1997), "Long Short-Term Memory", *Neural Computation*; Fischer & Krauss (2018), "Deep Learning with Long Short-Term Memory Networks for Financial Market Predictions", *European Journal of Operational Research*; Cho et al. (2014), "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation", *EMNLP* |
| DLinear (E3) | A trend/remainder decomposition followed by linear layers matched or beat Transformers on long-horizon forecasting; a strong, simple, modern benchmark | Zeng, Chen, Zhang & Xu (2023), "Are Transformers Effective for Time Series Forecasting?", *AAAI* |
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
* **Conclusion:** return regression with standard ML models shows no usable predictability for SLV. This is the starting
  point that motivated stage 2.

## 6. Stage 2 results (`andres_nn`, E1-E4)

### E1. Do the hedge / safe-haven claims hold? (2007-2019)

| VIX regime | Days | Corr(SLV, S&P) | Corr(GLD, S&P) | Beta SLV | Beta GLD | SLV next-day mean (ann.) | t |
|---|---|---|---|---|---|---|---|
| Low (VIX <= 13.96) | 934 | 0.095 | 0.002 | 0.27 | 0.00 | -10.9% | -0.95 |
| Mid | 1555 | 0.176 | 0.042 | 0.36 | 0.05 | 1.3% | 0.11 |
| High (VIX >= 23.21) | 702 | 0.227 | 0.001 | 0.28 | 0.00 | 42.6% | 1.72 |

Baur-Lucey regression `r_asset = a + b1 r_SPX + b2 r_SPX x 1[tail] + e` (Newey-West errors):

| Tail | Asset | b1 (z) | b1 + b2, tail beta (z) | Verdict |
|---|---|---|---|---|
| worst 5% | SLV | 0.304 (5.1) | 0.287 (2.8) | not a hedge; **not a safe haven** (falls with stocks) |
| worst 5% | GLD | 0.036 (1.0) | -0.036 (-0.5) | uncorrelated: weak hedge and weak safe haven |
| worst 1% | SLV | 0.336 (6.7) | 0.146 (0.9) | at most a weak safe haven in extreme crashes (about 32 days) |
| worst 1% | GLD | 0.041 (1.3) | -0.120 (-1.0) | weak safe haven |

**Finding:** gold behaves as the hedge/safe-haven literature says; **silver does not**. Its correlation with stocks rises
with the VIX. Silver behaves partly like a risk asset, not like "poor man's gold" (a plausible reason, not tested here, is its industrial demand).

### E2. VIX / stress rules (H1, H2): not supported

| Rule | Validation Sharpe | Walk-forward Sharpe | Time in SLV (walk-forward) | p_timing (walk-forward) |
|---|---|---|---|---|
| Buy-and-hold | 0.25 | 0.35 | 100% | |
| S1 cash when VIX high | 0.02 | -0.03 | 62% | 0.84 |
| S2 short when VIX high | -0.22 | -0.40 | 100% (long or short) | 0.84 |
| S3 long only when VIX high | 0.98 | 0.43 | 38% | 0.22 |
| S4 cash 10 days after a bad S&P day | -0.07 | 0.38 | 67% | 0.36 |
| S5 long only 10 days after a bad S&P day | 0.65 | 0.06 | 33% | 0.60 |

Leaving silver in stress (S1, S2) hurts in both periods, consistent with E1 and with high-VIX days being followed by
rebounds. The "only in stress" rules look good in validation on very little exposure (4% and 17% of days) and fade
afterwards. The smallest p-value is 0.041 (S3, validation), far from the 0.00089 bar.

### E3. Neural direction classifiers: do more variables help? Not supported

Task: predict whether SLV's open rises over the next 5 sessions. Models: **DLinear** and **GRU**, 60-day input windows. Feature
groups: A silver-only (27), B + gold (36), C + VIX/stocks/USD/oil (36), D all (48), E all + stress/VIX-regime flags (53).
Sizing: long-only or long/short, position = clip((p - 0.5) x 4).

* Mean AUC 0.46-0.54 (best single value 0.588). The GRU's average validation AUC is below 0.5.
* Exposure is tiny in validation (2.4% long-only, 12% long/short) because probabilities stay near 0.5.
* **Validation-selected configuration: D all / GRU / long-only.** Validation Sharpe 0.65; walk-forward Sharpe **0.13**
  against 0.35 for buy-and-hold (p = 0.57).
* **The rank correlation between validation Sharpe and walk-forward Sharpe across the 20 configurations is 0.003**:
  validation performance says nothing about later performance, which is the signature of noise.
* Some DLinear long-only configurations reach walk-forward Sharpes of 0.67-0.71, but they were not selected on validation and
  are not significant (smallest p = 0.096). Do **not** present them as findings.
* Adding gold, macro or stress/VIX features gives no consistent improvement.

### E4. Volatility-forecast sizing (15% target, fixed in advance): risk control, not alpha

| Strategy (walk-forward 2020-2023) | Sharpe | Ann. volatility | Max drawdown | Avg exposure |
|---|---|---|---|---|
| Buy-and-hold | 0.35 | 32.7% | -41.0% | 100% |
| Buy-and-hold x vol-size (EWMA) | 0.10 | 17.1% | -26.6% | 55% |
| Buy-and-hold x vol-size (GARCH) | 0.13 | 16.6% | -25.5% | 53% |
| NN signal (selected GRU, on/off), no sizing | 0.39 | 27.9% | -37.3% | 68% |
| NN signal x vol-size (realized 21d) | 0.41 | 14.6% | -20.6% | 38% |
| NN signal x vol-size (GARCH) | 0.35 | 13.8% | -20.4% | 36% |

Forecast quality (Spearman with the next 5-day realised volatility): 0.03-0.07 in validation and 0.25-0.28 in
walk-forward. EWMA is best or tied; GARCH adds nothing. Volatility sizing halves volatility and cuts drawdowns but lowers
or keeps Sharpe. None of it is significant (smallest p = 0.21).

### Overall

66 strategy-period results were tested in stage 2. **None passes the multiple-testing bar**, and only one passes an
uncorrected 5% test (S3, validation only). Together with stage 1, the evidence is: *no exploitable timing edge in SLV in
2017-2023 after costs*. The positive findings are descriptive (E1) and about risk control (E4).

## 7. What to put in the report (recommendation)

| Component | Recommendation | Relevance | Innovation | Result | Relation to teammates |
|---|---|---|---|---|---|
| **E1 hedge / safe-haven test** | **Include (headline)** | Directly tests the claims in the articles | Applies the Baur-Lucey framework to *silver* and splits by VIX regime | Clear, interpretable: gold yes, silver no | **Unique**: no teammate tests it; it explains why stress-based strategies fail for SLV |
| **Stage 1 model ladder** | **Include (short, as the foundation)** | Shows the standard ML approach was tried properly | Low | Clear negative: nothing beats the mean | **Shared foundation** with `slv-neural-network` (co-authored with Thanushree; coordinate so it is not written twice) |
| **E3 DLinear vs GRU, feature groups** | **Include** | Answers "do neural networks / more data help?" | DLinear (2023), direction classification, feature-group ablation, purged walk-forward, multiple-testing control | Negative, with an instructive diagnostic (validation/out-of-sample rank correlation of 0.003) | **Builds on** stage 1 and **differs** from it (classification vs regression; 53 macro/stress features vs 4 tickers; walk-forward vs one fixed split) |
| **E4 volatility sizing** | **Include (short)** | Practical risk management | Compares realized vs EWMA vs GARCH under one execution model | Lower risk, no better Sharpe | **Complements** `hmm_model`'s trend + vol target; adds forecast-quality scoring that the HMM branch lacks |
| **E2 VIX / stress rules** | **Include briefly, tied to E1** | Turns the E1 claims into trading rules | Low | Negative; consistent with E1 | **Differs** from `hmm_model`: observable VIX thresholds vs latent HMM regimes; a useful contrast |
| Individual E3 cells, DLinear walk-forward "winners" | Appendix only | | | Not selected, not significant | |
| NLinear, LSTM in stage 2, meta-labeling | **Leave out** | Defined in the code but never run | | No results | |

**Suggested narrative:** (1) The literature says gold is a hedge/safe haven, and some say silver is too → (2) E1: true for
gold, false for silver. Silver co-moves *more* with stocks under stress → (3) so VIX-based timing (E2) fails and stress
features add nothing to the networks (E3) → (4) a model ladder from baselines to neural networks (stage 1, E3) finds no
predictability beyond the mean once tested honestly → (5) volatility sizing (E4) is the one tool that changes the risk profile,
lowering volatility and drawdowns, but not risk-adjusted return.

**Methodological contribution worth stating:** the strict protocol (pre-registered hypotheses, validation-only selection,
purged walk-forward, next-open execution, costs, timing permutation test, Bonferroni over all trials, and a sealed test
period never downloaded) is what turns attractive-looking numbers (validation Sharpe 0.98, walk-forward Sharpe 0.71) into
the correct conclusion: no evidence.

## 8. Relationship to teammates (for the joint discussion)

* `slv-neural-network` and `andres_nn` use the same splits, timing and costs, so their numbers are directly comparable.
  Buy-and-hold 2020-2023 agrees: volatility 32.7% in both; CAGR 7.31% vs 6.3% (slightly different first/last day and cleaning).
* `hmm_model`: regime idea related to E1/E2, and a vol-target idea related to E4. **Caution:** its committed test results run to
  2026-12-04 (no end date applied), so they use the sealed period and trade at the signal's own close. Do not compare its
  numbers with ours without saying so (details in `TEAM_COMPARISON.md`).
* `pairs_algo`: SLV/GLD relative value. Complements E1, which also finds silver and gold behave differently under stress.
  It has no trading costs.

## 9. Limitations (state them)

One run per configuration (3 seeds); CPU; Yahoo Finance data; the borrow fee is assumed; `PRIOR_TRIALS = 24` is an estimate
(the code says "first notebook"; whether that equals the 24 stage-1 experiments is unconfirmed); 2020-2023 is a single,
eventful window of about 1,000 days; with tiny exposures in validation, Sharpe ratios are noisy; the sealed 2024+ test has
not been run. It should be run **once**, on a strategy fixed in advance, and not used to choose between strategies.

## 10. File map

| File | Content |
|---|---|
| `REPORT_NOTEBOOK.ipynb` | Every table and figure (stage 1 and E1-E4) with interpretation; runs from committed files only |
| `results/RESULTS.md`, `results/*.csv`, `results/*.png` | Raw outputs of the full run |
| `results/run_manifest.json` | Versions, data hash, arguments, run time |
| `reference/slv_neural_network_initial/` | Read-only copy of the stage-1 outputs from the team repo |
| `TEAM_COMPARISON.md`, `DEVIATIONS.md` | Team designs compared; changes needed to run (none in code) |
| `experiments.py`, `engine.py`, `data.py`, `volatility.py`, `run.py`, `tests/` | The code |
