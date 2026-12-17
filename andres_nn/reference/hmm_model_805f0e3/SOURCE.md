# Source of this snapshot (read-only)

* Repository: https://github.com/Tanulr/Finance_SLV (team repo, read-only for us)
* Branch: `hmm_model`
* Commit: `805f0e37c1ac41e31f4fdb6196e231d6923a75b6` (author jessp60, Mon Dec 14 22:05:34 2026 -0500)
* Copied on 2026-12-17 by Claude Code for Andres. Do not edit; these files are reference copies.

## Files
* `HMM_code_only.ipynb`: HMM.ipynb with every code cell's outputs removed (source cells verbatim).
* `README.md`: verbatim.
* `reported_outputs.txt`: the notebook's saved text outputs, verbatim, for the 'as reported' table.

## Notes
* The code sets TRAIN_END 2016-12-31, VAL_END 2019-12-31 and defines `TEST_END = "2023-12-29"`, but `TEST_END` is never used and `yf.download` has no `end=`, so the saved outputs run the test to 2026-12-11 (includes the sealed period).
* The branch's `results/*.csv` at this commit are byte-identical to 459833f (older split); they were not regenerated. Not copied here (see `hmm_model_459833f/`).
* `results/hmm_test_daily_returns.csv` contains 2024-2026 rows and is deliberately NOT copied.
* Notebook outputs were stripped because they include tables/plots over the sealed period.
