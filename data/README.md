# Market-data downloads and generated features

Raw Yahoo prices and generated feature tables are intentionally excluded from Git.
The original raw snapshot was only about 1.85 MiB; avoiding vendor-data duplication
and keeping inputs separate from source code are more useful here than size savings.

From the repository root, after setup:

```powershell
py scripts/project.py download
py scripts/project.py prepare
```

On Linux/macOS, replace `py` with `python3`. The commands dispatch to `.venv`.

`download` retrieves daily SLV, GLD, SPY and UUP OHLCV/actions for the dates in
`config/experiment.json` and creates `data/raw/manifest.json`. The end date is
exclusive. Each CSV is validated and SHA-256 hashed. An existing verified snapshot
is reused without rewriting it. An interrupted download resumes missing tickers;
modified, unrecorded, or missing previously recorded files raise an error instead
of silently mixing snapshots. To refresh intentionally, copy the configuration,
set a new project-relative `data_dir`, and use `--config path/to/new_config.json`.

`prepare` derives both feature sets and purged labels, writing a new timestamped
`data/processed/` directory. It includes SLV-only features (28 columns), cross-asset
features (44 columns), 1/5-session labels, split membership, configuration and a
data-alignment audit. No 2024-onward observations appear in these derived tables.

The original snapshot's retrieval metadata, date coverage and hashes are preserved
in `reports/initial_comparison/raw_data_manifest.json`. A new download can differ
because Yahoo revises data. A local manifest verifies the new snapshot itself;
matching the original reference hashes is a separate comparison, not guaranteed.

Downloaded financial data remains subject to the provider's terms. yfinance is
intended for research/educational use and directs users to Yahoo's data-use terms:
[upstream guidance](https://github.com/ranaroussi/yfinance#readme).
