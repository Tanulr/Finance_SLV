# SLV return prediction and trading back-tests

Andres and Thanushree's **Neural Network Prediction** contribution to the Finance
and Structuring for DS project. We compare simple forecasts, regression, boosted
trees and neural networks for SLV. Gold, equities and the dollar are predictors;
only SLV is traded. This repository does not implement pairs trading.

**Start with the [preserved results](reports/initial_comparison/README.md).**
The initial 24 experiments did not establish a reliable neural trading advantage.
The original tables, plots, HTML report, model-selection details and research
provenance are included. Raw downloads and complete regenerated runs stay local.

## Initial findings

Validation forecast MSE selected an SLV-only feed-forward network for both horizons.
Its subsequent 2020-2023 diagnostic performance, after assumed trading costs, was:

| Method | Annualized arithmetic mean | Annualized volatility | CAGR |
|---|---:|---:|---:|
| Buy-and-hold | 12.45% | 32.70% | 7.31% |
| Selected MLP, 1-session forecast | -5.34% | 24.77% | -8.12% |
| Selected MLP, 5-session forecast | 4.56% | 23.56% | 1.79% |

All experiments, including weaker models, appear in
[metrics.csv](reports/initial_comparison/metrics.csv). Selection uses validation
error, not diagnostic returns. A model that happens to score better on a
diagnostic metric is not a retrospectively valid final selection.

![Diagnostic wealth and drawdowns](reports/initial_comparison/diagnostic_performance.png)

Open [report.html](reports/initial_comparison/report.html) locally after cloning.
GitHub displays HTML source; the Markdown summary and PNGs render directly on GitHub.

## Requirements

- **Python 3.14** is tested; the original installation used Python 3.14.3 on Windows.
- Internet access is needed for initial packages and Yahoo downloads. Afterward,
  preparation, tests and training operate on local data without network requests.
- A CPU is sufficient. CUDA is optional; the reference run used an NVIDIA RTX 3050
  Laptop GPU (4 GB), PyTorch 2.11.0 and CUDA runtime 12.8.
- CUDA requires an already compatible driver. Setup installs project-local Python
  libraries; it does not install drivers or change system settings.

Windows is locally tested. The Python runner handles Windows/Linux/macOS environment
paths. A Linux CPU integrity-test workflow is supplied for GitHub Actions; it has
not yet been observed running on a hosted GitHub repository.

## Quick start

Clone your repository or extract the source ZIP, then open a terminal at its root.
Replace `<repository-url>` with your actual repository URL:

```powershell
git clone <repository-url>
cd SLV_Project

# Create .venv and install pinned packages plus CPU PyTorch.
py -3.14 scripts/project.py setup --torch cpu

# Synthetic integrity tests; no market-data requests or GPU needed.
py -3.14 scripts/project.py test

# Download raw prices, export feature/label tables, and run all models.
py -3.14 scripts/project.py reproduce --device cpu
```

Linux/macOS: replace `py -3.14` with `python3.14`. Install/select Python 3.14 before
setup: the launching interpreter creates `.venv`. All subsequent subprocesses use
that project's environment. Activation and PowerShell execution-policy changes
are unnecessary.

For a new NVIDIA environment, use:

```powershell
py -3.14 scripts/project.py setup --torch cu128
py -3.14 scripts/project.py hardware
py -3.14 scripts/project.py reproduce --device cuda
```

Setup preserves an existing `.venv` and PyTorch installation. Running setup with
`--torch cpu` later does not replace an existing CUDA build; `--device cpu` still
executes models on CPU. Dependency consistency is checked with `pip check`.

`requirements.txt` pins direct dependencies. `constraints.txt` records the original
resolved package versions without imposing a CUDA-specific torch wheel. Setup
installs `torch==2.11.0` separately from the selected official wheel index.
`requirements-lock.txt` is the original Windows CUDA environment record; do not
install it blindly into a CPU environment.

## Individual commands

```powershell
# Existing verified snapshots are reused; interrupted downloads can resume.
py scripts/project.py download

# Export both feature matrices, labels and split membership without fitting.
py scripts/project.py prepare

# Run all models against already-downloaded inputs.
py scripts/project.py run --device cpu

# Smaller experiment; explicit output directories must be new.
py scripts/project.py run --device cpu --models historical_mean ridge mlp --output results/my_experiment

# Use a copied/edited configuration for a new experiment.
py scripts/project.py reproduce --config config/experiment.json --device auto
```

`auto` selects CUDA when available, otherwise CPU. Default result/export directories
have UTC timestamps. `--output` selects a new output directory; existing runs are
never overwritten. During `reproduce`, this option applies to the final results
directory while feature exports receive a separate timestamped directory.

The original Windows shortcut is also supported:

```powershell
& .\scripts\python.cmd -m pip check
& .\scripts\python.cmd -m slv_research run --device cpu
```

Launchers place configurable pip/Python/plotting/CUDA/notebook caches under `.cache/`
and temporary files under `.tmp/`. Packages live in `.venv`, and user-site packages
are disabled. A virtual environment isolates dependencies, not filesystem access;
retain workspace-restricted permissions when using an agent. Configured data and
output directories must remain inside the project.

## Data and features

yfinance downloads daily OHLCV/actions for **SLV, GLD, SPY and UUP**. The default
request covers April 28, 2006 to December 4, 2026 exclusive: a fixed reference
cutoff, not a moving "today" value. UUP begins in 2007, so common-asset alignment
and warm-up place the initial feature sample in June 2007.

`data/raw/manifest.json` records retrieval provenance, date coverage and SHA-256
hashes. CSVs are validated and never silently overwritten. To refresh, copy the
configuration and specify a new project-relative `data_dir`, such as
`data/raw_refresh`. Also ignore that custom directory before committing.
See [data instructions](data/README.md) for verification and resumption behavior.

The original raw snapshot is only **1.85 MiB**. It is excluded from Git because it
is downloadable and data rights remain with the provider; see
[yfinance's upstream guidance](https://github.com/ranaroussi/yfinance#readme).
The reference archive preserves the original metadata and hashes. Yahoo can revise
historical data: fixed dates and seeds do not guarantee an identical new snapshot.
A local hash verifies the downloaded file, not its economic accuracy.

OHLC prices are adjusted using adjusted-close/close factors; volume is used as
supplied. Dates are intersected across assets without filling missing observations.
Missing internal SLV sessions in auxiliary assets cause an error.

| Feature set | Contents | Count |
|---|---|---:|
| SLV-only | Latest return plus nine lags; momentum, volatility and moving-average distance at 5/10/20/60 sessions; intraday and overnight returns, range, close location, volume change and relative volume | 28 |
| Cross-asset | All SLV features; GLD/SPY/UUP returns at 1/5/20 sessions, 20-session volatility, 60-session correlation with SLV; silver-minus-gold 20-session return | 44 |

`prepare` exports both feature sets and one label table per horizon, including
train/validation/diagnostic/purged membership. `run` rebuilds features directly
from verified raw inputs; exported feature CSVs are not required for training.

## Models and training

| Model | Description |
|---|---|
| Zero | Constant zero-return benchmark |
| Historical mean | Constant training-sample mean |
| Return persistence | Most recent return over the matching horizon |
| Autoregressive ridge | Ten recent SLV returns, L2-regularized linear regression |
| Full-feature ridge | Regularized regression over 28/44 features |
| Boosted trees | Histogram gradient boosting: 7/15 leaves, 150 iterations |
| MLP | Latest feature vector; hidden width 16/32 followed by 16; dropout 0.2 |
| LSTM | Twenty feature sessions; one recurrent layer of width 16/32; dropout 0.2 |

The first four models run once per horizon. The last four use both feature sets:
`(8 + 4) x 2 horizons = 24 forecast experiments`, plus two buy-and-hold table
entries. No ARIMA, Transformer or news model is included in this initial version.

Ridge alpha candidates are 1/100/1000. Settings minimize validation MSE. Neural
models use AdamW, batch size 256, maximum 60 epochs, patience 8, gradient clipping
and seeds 7/23. Neural forecasts average both seeds. Selection fits preprocessing
only on training observations. Neural refit epochs come from validation stopping;
final fits use the purged training/validation union and stay frozen in diagnostics.

## Chronological evaluation and trading

| Partition | Period | Purpose |
|---|---|---|
| Training | Before 2017 | Fit candidates and preprocessing |
| Validation | 2017-2019 | Select settings and stopping epochs |
| Diagnostic | 2020-2023 | Compare frozen models; now development evidence |
| Reserved lockbox | 2024 onward | Excluded from this workflow's modeling/evaluation |

Features use information available **after close t**. Entry is **open t+1**. The
target is `adjusted_open[t+1+h] / adjusted_open[t+1] - 1`, for h=1/5 sessions.
Labels ending across a split boundary are purged. Lockbox dates are removed before
feature construction or correlation analysis. No lockbox-evaluation command is
implemented in the initial workflow.

A forecast above zero produces a long signal; otherwise hold cash. The threshold
is fixed. Five-session signals receive one-fifth capital per daily sleeve, with
daily rebalancing and an initial ramp-up. Daily P&L is open-to-next-open: overlapping
five-session labels are never compounded as daily returns. Remaining sleeves are
sold at the final reporting open, potentially before their forecast horizon ends.

One-way cost is 5 bps on net traded notional, including entry, weight-drift
rebalancing and terminal liquidation. Cost scenarios cover 0/5/10/25 bps.
Buy-and-hold includes entry/exit costs. There is no leverage, shorting, cash
interest, taxation, measured market impact or capacity estimate.

## Metrics and generated outputs

Forecast metrics include MSE/RMSE/MAE, direction accuracy, Spearman information
coefficient and R-squared against a final-training-sample mean forecast. Trading
metrics include daily/annualized arithmetic mean and sample standard deviation,
CAGR, cumulative return, maximum drawdown, zero-reference Sharpe, exposure and
turnover. Annualization uses 252 sessions; CAGR and arithmetic mean are distinct.

Descriptive 95% circular moving-block bootstrap intervals use 20-session blocks
and 400 resamples. They acknowledge dependence but do not correct for multiple
testing or model selection. Five-session targets overlap.

```text
config/experiment.json        Experiment assumptions and training limits
scripts/project.py           Local setup, download, prepare, run, test
scripts/python.cmd           Windows environment shortcut
scripts/repository.py        Upload inventory and compact ZIP builder
slv_research/                Maintained feature/model/back-test/report code
tests/                       Synthetic integrity and download tests
reports/initial_comparison/   Committed reference results and original source
data/raw/                    Downloaded prices/manifests (ignored)
data/processed/              Exported features/labels (ignored)
results/<new-run>/           Complete regenerated experiments (ignored)
.venv/ .cache/ .tmp/         Local dependencies and runtime files (ignored)
```

Each full run saves predictions, trading ledgers, model weights/preprocessing,
epoch histories, selection metadata, plots, metrics, environment versions, source
hashes and split/data audits. Only load serialized models from trusted sources.
The complete original local runs are retained on disk. The compact GitHub archive
contains reports and reproducibility evidence; binaries and row-level generated
outputs can be regenerated. See [archive documentation](reports/initial_comparison/README.md).

## Tests and GitHub Actions

```powershell
py scripts/project.py test
```

Synthetic tests check feature causality, executable horizons, split purging,
positions, costs including weight drift, drawdown, diagnostic-label independence,
and safe download reuse/resumption. Actual reported results use Yahoo data.
GitHub Actions runs integrity tests without downloading prices or training neural
networks, avoiding rate-limit and hardware dependence.

## Folder size and uploading

Before preparation, the local folder was about **7.34 GiB**: 4.41 GiB of installed
environment files, 2.91 GiB of caches, 1.85 MiB of prices, and 16.04 MiB of results.
The GitHub upload is approximately **1.1 MiB**, mostly plots. Measure the exact
current size and create an allowlisted upload ZIP:

```powershell
& .\scripts\python.cmd scripts/repository.py --zip
```

Linux/macOS: `.venv/bin/python scripts/repository.py --zip`.
Outputs are `dist/SLV_Project-github.zip` and `dist/repository_manifest.json`.
Existing ZIPs are never overwritten. The bundle excludes local data, full runs,
environments, caches and Git metadata. `.gitignore` excludes those files during
normal Git use too. GitHub's file-size guidance is
[here](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

To publish this working directory after reviewing the files:

```powershell
git init -b main
git add .
git status --short
git commit -m "Add reproducible SLV prediction experiments and reference results"
git remote add origin <repository-url>
git push -u origin main
```

No repository is created or published on GitHub by these scripts. If using an
existing repository, `.gitignore` does not remove files already in its history.

## Limitations and next work

Diagnostic results are now development evidence. Future work should emphasize
expanding-window validation, more seeds, and feature/target sensitivity before
opening the final lockbox under a prespecified evaluation. Historical news
sentiment requires reliable publication timestamps and archive coverage. Longer
training alone does not establish a predictive edge.

Vendor revisions, CPU/GPU kernels and platform differences can change results.
CUDA determinism is requested on a best-effort basis with warnings; bitwise
equality across machines is not promised. Retrospective assumed costs do not
establish actual live fills.

References: [yfinance API](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html),
[chronological validation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html),
[official PyTorch setup](https://pytorch.org/get-started/locally/).
