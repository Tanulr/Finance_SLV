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
