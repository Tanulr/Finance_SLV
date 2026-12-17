# Preserved initial SLV experiment

This directory is the compact reference archive committed with the project.
The original full local run remains in the ignored `results/initial_comparison/`.
No original local result was deleted or overwritten during repository preparation.

Open [report.html](report.html) after cloning/downloading the repository. GitHub's
file viewer shows HTML source; it does not execute/render this report as a website.
The tables and images below are directly viewable on GitHub.

## Main finding

The SLV-only feed-forward network had the lowest validation forecast MSE for both
horizons. Its subsequent diagnostic trading results did not beat buy-and-hold.
These are small initial experiments, not a final validated trading strategy.

| Validation-selected method | Annualized arithmetic mean | Annualized standard deviation | CAGR | Maximum drawdown |
|---|---:|---:|---:|---:|
| Buy-and-hold | 12.45% | 32.70% | 7.31% | -40.96% |
| SLV-only MLP, 1-session forecast | -5.34% | 24.77% | -8.12% | -38.07% |
| SLV-only MLP, 5-session forecast | 4.56% | 23.56% | 1.79% | -38.03% |

The initial comparison includes all 24 forecast experiments in [metrics.csv](metrics.csv)
and cost scenarios in [cost_sensitivity.csv](cost_sensitivity.csv), including weaker
models. Selection uses validation forecast error, not diagnostic trading returns.

![Diagnostic wealth and drawdown curves](diagnostic_performance.png)

## Periods, timing and costs

- Feature sample begins June 22, 2007, after common-asset alignment and warm-up.
- Train: before 2017. Validation: 2017-2019. Diagnostic signals: January 2, 2020
  through December 20, 2023. There are 1,000 common diagnostic trading intervals,
  from the January 3, 2020 open through the December 22, 2023 open.
- Five-session forecast labels can end as late as December 29, 2023. This is later
  than the final daily trading-report interval; open sleeves are liquidated at the
  reporting boundary. See [split_audit.json](split_audit.json).
- Features known after close t; fill open t+1. Targets are executable open-to-open
  returns at horizons 1/5. Labels crossing split boundaries are purged.
- Long/cash, zero cash yield, no leverage. One-way trading cost is 5 bps, including
  drift rebalancing, entry and final liquidation. Cost scenarios cover 0/5/10/25 bps.
- Final models refit on the purged train/validation union and remain frozen through
  the diagnostic period. Two seeds are averaged for each neural forecast.
- 2024 onward is excluded from all modeling/evaluation here. Treat diagnostic
  performance as development evidence once inspected; reserve the lockbox for a
  prespecified final evaluation.

![Training-period asset-return correlations](training_correlations.png)

## Archive contents and provenance

| File | Purpose |
|---|---|
| `report.html` and PNGs | Original report and plots |
| `metrics.csv` | Forecast errors, trading statistics and descriptive bootstrap intervals |
| `cost_sensitivity.csv` | Trading performance at four cost assumptions |
| `model_selection.json` | Validation grids, chosen settings, epochs and timing for all models |
| `config.json` | Original experiment settings |
| `split_audit.json`, `data_audit.json` | Sample dates, purging and asset alignment |
| `training_return_correlations.csv` | Training-only return correlations |
| `environment.json` | Original dependency versions/hardware; personal executable path removed |
| `raw_data_manifest.json` | Original vendor retrieval dates, coverage and snapshot hashes |
| `source_hashes.json`, `original_source/` | Original training source and its verified hashes |
| `completion.json` | Original completion receipt; its report path identifies the original local run |

`original_source/` is a historical code record, not a second supported entry point.
Use the maintained root-level runner to reproduce the analysis. Repository-readiness
changes improve download resumption, feature export and setup; they do not rewrite
the archived forecasts or claim that a newly downloaded dataset will reproduce
every original number bit for bit.

Full forecasts, daily ledgers, model binaries and epoch-by-epoch histories are
regenerated in `results/<new-run>/`. They are omitted from Git because they are
derived artifacts. The original complete local runs are retained on disk.

## Limitations and next stage

One asset, one chronological split and two neural seeds provide limited evidence.
Yahoo is a retrospective snapshot; costs are assumed rather than historical fills.
The 400-sample moving-block bootstrap intervals are descriptive and do not correct
for model selection or multiple comparisons. Longer training alone cannot establish
an edge. Next work should emphasize expanding-window validation, seed stability,
feature/target design and a final locked evaluation. News sentiment is deferred
until a suitable timestamped historical archive is available.
