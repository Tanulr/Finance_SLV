"""Network-free tests for immutable snapshots and interrupted download recovery."""
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from slv_research import data


@pytest.fixture
def yahoo(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    index = pd.bdate_range("2010-01-01", periods=1001, name="Date")
    close = np.linspace(100, 120, len(index))
    frame = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                          "Close": close, "Adj Close": close, "Volume": 1000}, index=index)
    calls = []

    def fetch(ticker, **kwargs):
        calls.append(ticker)
        return frame.copy()

    fake = SimpleNamespace(__version__="test", set_tz_cache_location=lambda p: None, download=fetch)
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    config = {"tickers": ["SLV", "GLD"], "start": "2010-01-01", "end_exclusive": "2015-01-01"}
    return tmp_path, config, fake, calls, frame


def test_verified_download_is_idempotent(yahoo):
    root, config, _, calls, _ = yahoo
    first = data.download(config)
    original = (root / "data/raw/manifest.json").read_bytes()
    assert data.download(config) == first
    assert calls == ["SLV", "GLD"]
    assert (root / "data/raw/manifest.json").read_bytes() == original


def test_interrupted_download_resumes_without_overwriting(yahoo):
    root, config, fake, calls, frame = yahoo

    def interrupted(ticker, **kwargs):
        calls.append(ticker)
        if ticker == "GLD":
            raise RuntimeError("simulated network failure")
        return frame.copy()

    fake.download = interrupted
    with pytest.raises(RuntimeError, match="simulated"):
        data.download(config)
    manifest = json.loads((root / "data/raw/manifest.json").read_text())
    assert set(manifest["files"]) == {"SLV"}
    slv_hash = hashlib.sha256((root / "data/raw/SLV.csv").read_bytes()).hexdigest()
    fake.download = lambda ticker, **kwargs: frame.copy()
    resumed = data.download(config)
    assert set(resumed["files"]) == {"SLV", "GLD"}
    assert hashlib.sha256((root / "data/raw/SLV.csv").read_bytes()).hexdigest() == slv_hash


def test_modified_snapshot_is_rejected(yahoo):
    root, config, _, _, _ = yahoo
    data.download(config)
    path = root / "data/raw/SLV.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Unverified"):
        data.download(config)


def test_different_dates_require_a_new_snapshot_folder(yahoo):
    _, config, _, _, _ = yahoo
    data.download(config)
    with pytest.raises(ValueError, match="different dates"):
        data.download({**config, "end_exclusive": "2016-01-01"})


def test_data_folder_cannot_escape_project(yahoo):
    _, config, _, _, _ = yahoo
    with pytest.raises(ValueError, match="inside the project"):
        data.download({**config, "data_dir": "../outside"})
