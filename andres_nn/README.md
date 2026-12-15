# andres_nn - Andres's neural-network experiments on SLV (Finance_SLV project)

Self-contained folder. It does NOT touch Thanu's code. It uses the team split:
train < 2017, validation 2017-2019, walk-forward 2020-2023, sealed 2024+ (never downloaded or used).

## What it tests (the options chosen)
| id | question | idea in plain words |
|---|---|---|
| E1 | Do the articles' claims hold on our data? | Compare SLV/GLD vs S&P in low/mid/high VIX; Baur-Lucey tail regression (is silver a hedge/haven?). Data up to 2019 only. |
| E2 | Do simple VIX / stress rules help? | S1-S5: go to cash, short, or long-only depending on VIX level or recent bad S&P days. |
| E3 | Do more variables help? | Feature groups A (silver only) ... E (everything + stress/VIX-regime flags), x models x long-only / long-short. The config is chosen on validation only. |
| E4 | Does sizing by forecast volatility help? | Realized, EWMA and GARCH(1,1) volatility forecasts used to size positions. |

Execution: signal at close t, fill at open t+1, earn open t+1 -> open t+2. Cost 5 bps per unit of turnover. Shorts pay an ASSUMED 0.5%/yr borrow fee.
Significance: circular-shift timing test + exposure-matched buy-and-hold + Bonferroni over counted trials.

## Run
    pip install -r andres_nn/requirements.txt
    python -m pytest -q andres_nn/tests
    python -m andres_nn.run --device auto --seeds 1 --max-epochs 10 --models dlinear   # quick check
    python -m andres_nn.run --device auto --seeds 3                                   # full run
    python -m andres_nn.run --skip-nn                                                  # E1/E2 only (no torch needed)

Outputs go to `andres_nn/results/` (RESULTS.md = numbers only, CSVs, 2 figures, run_manifest.json).
