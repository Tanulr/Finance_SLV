# DEVIATIONS

Changes made to the `andres_nn/` package as received, while running it for real for the first time
(real yfinance download + real PyTorch training).

## Code changes
None. All 6 unit tests passed unchanged on real torch, and both the quick run and the full run ran without crashes.
No hypotheses, parameters, splits, feature definitions, cost assumptions or selection rules were changed.

## Non-code changes
1. `andres_nn/.gitignore`: the rule `data/` was narrowed to `data/raw/`, so that `andres_nn/data/processed/`
   (the cleaned dataset and `dataset_meta.json`) can be committed, as requested. `data/raw/` is still not committed.

## Environment notes (no effect on the code or the results)
- The first quick-run attempt failed because the cloud sandbox's network blocked Yahoo Finance
  (`query2.finance.yahoo.com`, `guce.yahoo.com`). The Yahoo hosts were then allowed in the sandbox network settings and the
  run was repeated with no code changes. Nothing was written to disk by the failed attempt.
- No GPU was available: `--device auto` resolved to `cpu`.
- torch was installed from PyPI (the default wheel). Versions are in `results/run_manifest.json`.
- Sealed-test check: the raw downloads (`slv.csv`, `cross.csv`) and the processed dataset all end on 2023-12-29.
  Nothing from 2024-01-01 onward was downloaded or used.
- The committed `results/` come from the full run (`--device auto --seeds 3`, default models dlinear + gru). The quick run's
  outputs (`--seeds 1 --max-epochs 10 --models dlinear`) were overwritten by the full run, because both write to the same folder.

---

# Additions for `Andres_SLV_NN_final.ipynb` (2026-12-17)

Every choice below was made **before** looking at walk-forward results. None of them changes the package code
(`data.py`, `engine.py`, `experiments.py`, `volatility.py` are embedded verbatim in the notebook, and a cell checks the
copies are byte-identical to the package files).

## Scope / design decisions taken by the assistant (not in the original package)
1. **Model grid widened to 4 networks** (DLinear, GRU, NLinear, LSTM), as the task asked; the original full run used
   DLinear + GRU. So the validation-selected configuration can differ from the 2026-12-15 run (D all / gru / long-only).
   The reproduction check (appendix) compares the DLinear and GRU cells, which use the same code, seeds and data.
2. **Meta-labeling grid**: the 4 networks on feature group E (all + stress/VIX-regime flags), triple-barrier labels with
   VB = 10, PT = SL = 1 sigma (the package defaults); position = SMA 50/200 side x 1[p > 0.5]. Model chosen by validation Sharpe.
3. **Leave-one-block-out ablation** is run only for the validation-selected configuration (feature blocks: gold,
   industrial metals, macro, stress/VIX-regime; the silver core is never removed).
4. **Selection rules for the summary rows**, all on **validation** Sharpe: best E2 rule; best E4 vol-sized strategy;
   best two of C1-C3 combined (C4); C5 = equal-weight ensemble of the 4 networks' positions in the selected config.
5. **Trial count**: every configuration evaluated is counted (table in section 8) plus the 24 "prior" trials assumed by
   the package (`PRIOR_TRIALS = 24`; its origin is not documented, so it is kept as an estimate). Bonferroni bar =
   0.05 / total.
6. **Buy-and-hold and always-cash get no timing p-value** (a constant position has no timing to shuffle). In the package's
   `timing_test` they would get 1.0 / 0.0.
7. **E1 tail regression** uses the 5% and 1% quantiles; Baur & Lucey (2010) also use 2.5%. E1 adds an interaction HAC test
   and a 20-day event study, both descriptive.
8. **US 10-year yield**: the package uses Yahoo `^TNX`; FRED `DGS10` was not used (the package has no FRED path and
   fred.stlouisfed.org is not reachable from this environment). The ticker list is otherwise the package's
   (`DX-Y.NYB` for the dollar; `UUP` not used).

## Teammates' code (re-run for the common-window table; `team_rerun.py`)
The team repository was only **read** (cloned into a temporary folder at pinned commits slv-neural-network ef99e8f,
hmm_model 805f0e3, pairs_algo 223ff87; no newer commits on 2026-12-17). Nothing was pushed to it.
- **All teammates**: `yfinance.download` is wrapped so that `end` is capped at 2024-01-01 and the result is asserted to end
  before 2024. Notebook magics (`%`, `!`) are dropped. Saved CSV snapshots in their branches are not used (they contain
  2024-2026 rows).
- **slv-neural-network**: a copy of `config/experiment.json` with `end_exclusive` changed from 2026-12-04 to 2024-01-01
  and `data_dir` = `data/raw_pre2024`; everything else unchanged. Buy-and-hold reproduces the committed numbers exactly;
  the MLP rows do not (committed -5.34% / 4.56% annual mean at 1 / 5 sessions vs re-run -2.97% / 6.21%), because neural
  training is not bit-reproducible across torch versions / machines. The same models are selected by validation MSE.
- **hmm_model**: notebook code executed unchanged in an empty folder. The notebook defines `TEST_END = "2023-12-29"` but
  never uses it; with the download cap the test runs 2020-01-02 to 2023-12-29. Its positions (decided at close t) are
  saved and, for Table A, re-priced with our next-open convention and 5 bps costs; Table B keeps its own convention
  (close-to-close, trades at the signal close).
- **pairs_algo**: notebook code executed unchanged, split at the "# Trading Frequency" cell only to save the pairs
  returns before the trend section reuses the variable `daily`. It has no trading costs; Table A adds 5 bps per unit of
  turnover on both legs (and, in one row, the assumed 0.5%/yr borrow fee on the short leg).

## Reference snapshots (`reference/`)
Read-only copies with a `SOURCE.md` each. Notebook outputs were stripped where they contained tables over the sealed
period, and two output blocks of `hmm_model_805f0e3/reported_outputs.txt` that list 2024+ daily rows were omitted.
`hmm_test_daily_returns.csv` (hmm_model) and `historical_prices.csv` (pairs_algo) were deliberately not copied.

## Articles
Only Baur & Lucey (2010) and Boubaker et al. (2020) could be read in full. The other seven returned HTTP 403 or a captcha
from this environment; the notebook uses Andres's summaries for them and says so.

## File moves
- The 2026-12-15 full-run outputs were moved, unchanged, from `results/` to `results/previous_run_20261215/` (git mv), so the
  new notebook can write `results/` and still check reproduction against them.
- `REPORT_NOTEBOOK.ipynb` (kept, not re-executed) reads `results/`; its saved outputs are from the 2026-12-15 run. To re-run
  it, point it at `results/previous_run_20261215/`.
- `.gitignore`: added `_cache/`, `_cache_quick/`, `_nbcore/` (notebook working folders) and `results_quick/`.

## Run notes for the final notebook
- Executed top to bottom with `jupyter nbconvert --execute` from an empty `_cache/` (equivalent to Restart & Run All):
  54 walk-forward fits trained, 54.8 min on CPU, 0 errors, no empty cells. A first full execution earlier the same day
  gave bit-identical network predictions; it was repeated only to add the cache/timing report to the appendix and to
  move the figure legend.
- After execution, two markdown cells were edited (no code, no outputs): "ten links" corrected to "nine articles" in the
  evidence-base cell, and a note in section 6 that E4's NN signal is on/off (1[p > 0.5]) rather than E3's graded position.
- Reproduction check vs `results/previous_run_20261215/`: 40 of 40 shared E3 rows match (max |diff| Sharpe 4.9e-05, AUC
  4.9e-05); E2 max |diff| Sharpe 3.6e-05; same validation-selected configuration (D all / gru / long-only).
- FRED (`fred.stlouisfed.org`) is blocked by this environment's network policy; it was not requested because the package
  already uses ^TNX for the 10-year yield.

## 2026-12-21 - three figures added to the final notebook
- Added three static figures (presentation only, no new analysis): `results/fig_e3_validation_vs_test.png`, `results/fig_e4_rolling_volatility.png`, `results/fig_team_sharpe_common_window.png`.
- The notebook was re-executed using the cached walk-forward predictions in `_cache/` from the clean 54.8-minute run (0 fits retrained, 54 loaded). Every result CSV is byte-identical to the previous commit; only the notebook outputs and `run_manifest_final.json` changed. No hypothesis, parameter, split or selection rule changed.

## 2026-12-23 - raw data committed, single seed, fresh-clone reproduction check
- `data/raw/slv.csv` and `data/raw/cross.csv` (both end 2023-12-29) are now committed; before, they were git-ignored and a fresh clone re-downloaded from Yahoo.
- The setup cell seeds Python, NumPy and PyTorch with `SEED = 0` and requests deterministic PyTorch kernels. The per-fit seeds (0, 1, 2) are unchanged, so no result changed.
- Check: a fresh clone of the branch with no `_cache/` retrained all 54 walk-forward fits from scratch (55.6 min, CPU). All 23 CSVs in `results/` and all 54 cached predictions were byte-identical to the committed ones.
