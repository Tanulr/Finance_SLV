# Finance_SLV: Trading Strategies for Silver (SLV)

Final project for *Finance and Structuring for DS*. We develop and back-test four trading strategies for the
iShares Silver Trust (SLV), each using a different analytical technique, and compare their expected returns,
standard deviations, cumulative returns, maximum drawdowns and Sharpe ratios with a buy-and-hold investment in SLV.

| # | Strategy | Technique | Branch |
|---|---|---|---|
| 1 | Gold–silver pairs trading (+ 20/50-day moving-average trend comparison) | Statistical (cointegration, rolling regression) | `pairs_algo` |
| 2 | Neural-network return forecasts (MLP, LSTM) vs. simple, ridge and boosted-tree benchmarks | Machine learning | `slv-neural-network` |
| 3 | Safe-haven tests, VIX rules, GRU/DLinear/NLinear/LSTM direction models, volatility sizing | Statistical tests + machine learning | `andres-nn-experiments` |
| 4 | Hidden Markov Model (HMM) regime strategy | Statistical model (regime switching) | `hmm_model` |

The `main` branch contains only this README. Each strategy's code and data are on its own branch.

## Shared design

All strategies use daily Yahoo Finance data and the same out-of-sample test period.

| Period | Dates | Use |
|---|---|---|
| Training | up to 2016 (pairs: 2015–2019) | Fit models / estimate relationships |
| Validation | 2017–2019 (not used by pairs, whose rules are fixed in advance) | Choose settings and model versions |
| **Test** | **2020–2023** | Report results; evaluated once |
| Sealed | 2024 onward | Not used in any reported result |

Common rules:

* **No look-ahead bias:** every signal uses only data available at that day's close and is applied to later returns.
  Scaling and model fitting use training-period data only.
* **Long-or-cash** for strategies 2–4 (no leverage); the pairs strategy goes long one ETF and short the other.
* **Benchmark:** buy-and-hold SLV over the same test period.

Differences between branches (worth knowing when comparing numbers):

| | Pairs | Neural network (S2) | VIX / GRU (S3) | HMM |
|---|---|---|---|---|
| Signal → trade | close → next open | close → next open | close → next open | close → same close (close-to-close returns) |
| Transaction costs | none | 5 bps one way | 5 bps + 0.5%/yr short fee | 5 bps per position change |
| Model refitting | rolling 252-day regression | fitted once | every 63 trading days | fitted once |

Because of these differences, buy-and-hold returns differ slightly between branches (about 11.5%–12.5% a year).

## What is on each branch

### `pairs_algo` (Strategy 1)
* `pairs.ipynb`: data loading, Engle–Granger cointegration test (2015–2019), rolling-regression hedge ratio and
  z-score, pairs back-test, 20/50-day moving-average trend comparison, metrics and charts.
* `historical_prices.csv`: SLV and GLD daily adjusted open/close prices (from 2015-01-02). The notebook uses data
  up to 2023-12-29.

### `slv-neural-network` (Strategy 2)
* `slv_research/`: Python package (data download and validation, features, models, evaluation).
* `scripts/project.py`: command-line runner (`setup`, `test`, `download`, `prepare`, `run`, `reproduce`).
* `config/experiment.json`: tickers (SLV, GLD, SPY, UUP), dates and model list.
* `reports/initial_comparison/`: preserved results (`metrics.csv`, `README.md`, `report.html`, figures,
  `model_selection.json`, `raw_data_manifest.json` with the SHA-256 hashes of the original data files).
* `tests/`: integrity tests (including look-ahead checks).

### `andres-nn-experiments` (Strategy 3)
* `andres_nn/Andres_SLV_NN_final.ipynb`: main notebook with every table and figure.
* `andres_nn/*.py`: data pipeline (`data.py`), back-test engine, experiments, runner.
* `andres_nn/data/processed/slv_daily_dev.csv`: the processed dataset used by the models (2007-05-01 to 2023-12-29,
  53 features).
* `andres_nn/results/`: result tables (`MAIN_results_table.csv`, `SUMMARY.md`, …) and figures.
* `andres_nn/TEAM_COMPARISON.md`, `REPORT_BRIEF.md`, `DEVIATIONS.md`: cross-team comparison and documentation.

### `hmm_model` (Strategy 4)
* `HMM.ipynb`: data loading and cleaning, features (daily log return, 20-day volatility, 60-day return),
  Gaussian HMM fitting (Baum–Welch, 5 random starts), look-ahead check of the filtered probabilities, rule selection
  on validation, test-period back-test, comparison strategies, charts. Saved **with outputs**.
* `slv_daily.csv`: SLV daily adjusted prices from 2006-05-01, the exact file used for the reported results. The file
  runs to December 2026; the notebook uses data only up to 2023-12-29.

## How to run

### Strategy 1: pairs (`pairs_algo`)
Google Colab (no installation):
```python
!git clone -q -b pairs_algo https://github.com/Tanulr/Finance_SLV.git
%cd Finance_SLV
!pip install -q yfinance statsmodels
```
Then open `pairs.ipynb` and choose **Runtime → Run all**. Locally: `pip install pandas numpy matplotlib statsmodels yfinance`
and run the notebook from the branch folder.

### Strategy 2: neural network (`slv-neural-network`)
Requires Python 3.14 (tested). From the branch folder:
```bash
python3.14 scripts/project.py setup --torch cpu      # creates .venv and installs pinned packages
python3.14 scripts/project.py test                   # integrity tests, no internet needed
python3.14 scripts/project.py reproduce --device cpu # download data, build features, run all models
```
On Windows use `py -3.14` instead of `python3.14`. See the branch README for individual commands and GPU options.

### Strategy 3: VIX / GRU (`andres-nn-experiments`)
From the branch folder:
```bash
pip install -r andres_nn/requirements.txt
python -m pytest -q andres_nn/tests                 # tests
python -m andres_nn.run --skip-nn                   # safe-haven tests and VIX rules only (no PyTorch needed)
python -m andres_nn.run --device auto --seeds 3     # full run (about an hour on CPU)
```
Or open `andres_nn/Andres_SLV_NN_final.ipynb` and run all cells. Outputs go to `andres_nn/results/`.

### Strategy 4: HMM (`hmm_model`)
Google Colab:
```python
!git clone -q -b hmm_model https://github.com/Tanulr/Finance_SLV.git
%cd Finance_SLV
```
Then open `HMM.ipynb` and choose **Runtime → Run all** (about 2–3 minutes; the first cell installs `hmmlearn` and
`yfinance`). Running from the cloned folder makes the notebook use the saved `slv_daily.csv`.

## Reproducibility and data

| Branch | Data included? | If missing or to regenerate |
|---|---|---|
| `pairs_algo` | Yes: `historical_prices.csv` | Set `REFRESH_DATA = True` in the settings cell to download again from Yahoo Finance. |
| `hmm_model` | Yes: `slv_daily.csv` | Delete the file; the notebook downloads SLV from 2006-05-01 with `yfinance` and saves it again. |
| `andres-nn-experiments` | Processed data yes; raw prices no | The pipeline downloads raw prices automatically (ending before 2024) into `andres_nn/data/raw/` when they are missing. |
| `slv-neural-network` | No (kept out of Git on purpose) | `scripts/project.py download` downloads SLV, GLD, SPY and UUP and records SHA-256 hashes in `data/raw/manifest.json`. The loader removes 2024+ data before use. |

Important notes:

* **Downloads are not guaranteed to be identical.** Yahoo Finance occasionally revises historical prices, so a new
  download can differ slightly from the files used for the report, and results may change by small amounts.
  Use the included data files to reproduce the reported numbers exactly. For Strategy 2, compare a new download's
  hashes with `reports/initial_comparison/raw_data_manifest.json`; matching hashes mean identical data.
* **Randomness:** HMM fitting uses fixed seeds (`random_state` 0–4) and is deterministic. Neural-network training
  uses fixed seeds, but results can still differ slightly across machines and PyTorch versions (a rerun of
  Strategy 2 on another machine gave different MLP numbers but selected the same models).
* **The 2024+ period** is excluded from all reported results. Some downloads may contain later dates; every
  notebook and pipeline cuts the data at 2023-12-29 (or 2024-01-01) before building features.

## Headline results (test period 2020–2023)

| Strategy | Annual return | Annual std | Sharpe | Max drawdown | Buy-and-hold Sharpe (same setup) |
|---|---|---|---|---|---|
| Pairs trading (no costs) | −2.96% | 10.04% | −0.29 | −23.28% | 0.36 |
| 20/50-day MA trend (no costs) | 8.64% | 23.75% | 0.36 | −34.61% | 0.36 |
| MLP, 5-day forecast | 4.56% | 23.56% | 0.19 | −38.03% | 0.38 |
| VIX rule | 10.5% | 24.7% | 0.42 | −33.8% | 0.35 |
| GRU + volatility sizing | 6.0% | 14.7% | 0.41 | −20.6% | 0.35 |
| HMM Rule A (main) | −1.51% | 20.68% | −0.07 | −41.38% | 0.36 |

No strategy clearly beat buy-and-hold on a risk-adjusted basis, and none of the differences is statistically
significant. Several strategies reduced volatility and drawdowns. Full results, including daily values and
cumulative returns, are in the final report and in each branch.
