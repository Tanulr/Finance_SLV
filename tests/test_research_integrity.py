"""Tests target temporal leakage and accounting, not just model implementation."""
import numpy as np
import pandas as pd
import pytest

from slv_research.data import make_features, make_labels, split_masks
from slv_research.evaluation import backtest, performance


def prices_fixture(n=250):
    index = pd.bdate_range("2018-01-01", periods=n)
    rng = np.random.default_rng(42)
    frames = {}
    for ticker in ["SLV", "GLD", "SPY", "UUP"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        opening = close * np.exp(rng.normal(0, 0.003, n))
        frames[ticker] = pd.DataFrame({"Open": opening, "Close": close,
            "High": np.maximum(opening, close) * 1.01,
            "Low": np.minimum(opening, close) * 0.99,
            "Volume": rng.integers(1000, 10000, n)}, index=index)
    return frames


def test_features_do_not_change_when_future_prices_change():
    prices = prices_fixture()
    before = make_features(prices)
    cutoff = before.index[150]
    changed = {k: v.copy() for k, v in prices.items()}
    for frame in changed.values():
        frame.loc[frame.index > cutoff, ["Open", "High", "Low", "Close"]] *= 3
        frame.loc[frame.index > cutoff, "Volume"] *= 5
    after = make_features(changed)
    pd.testing.assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff])


@pytest.mark.parametrize("horizon", [1, 5])
def test_targets_begin_at_next_open_and_span_exact_horizon(horizon):
    frame = prices_fixture()["SLV"]
    labels = make_labels(frame, horizon)
    row = 90
    assert labels.iloc[row].entry_date == frame.index[row + 1]
    assert labels.iloc[row].exit_date == frame.index[row + horizon + 1]
    assert labels.iloc[row].target == pytest.approx(frame.Open.iloc[row + horizon + 1] / frame.Open.iloc[row + 1] - 1)
    legs = labels.daily_return.iloc[row:row + horizon]
    assert np.prod(1 + legs) - 1 == pytest.approx(labels.target.iloc[row])


def test_labels_crossing_split_boundaries_are_purged():
    frame = prices_fixture()["SLV"]
    labels = make_labels(frame, 5)
    config = {"validation_start": "2018-05-01", "diagnostic_start": "2018-09-01", "lockbox_start": "2019-01-01"}
    masks = split_masks(frame.index, labels, config)
    assert (labels.loc[masks["train"], "exit_date"] < pd.Timestamp(config["validation_start"])).all()
    assert (labels.loc[masks["validation"], "exit_date"] < pd.Timestamp(config["diagnostic_start"])).all()
    boundary_signal = pd.Timestamp("2018-04-30")
    assert not masks["train"][frame.index.get_loc(boundary_signal)]


def sample_labels(returns):
    index = pd.bdate_range("2020-01-01", periods=len(returns) + 2)
    return pd.DataFrame({"daily_return": returns, "entry_date": index[1:-1],
                         "daily_exit_date": index[2:]}, index=index[:-2])


def test_buyhold_matches_price_growth_and_two_sided_cost():
    returns = np.array([0.1, -0.05, 0.02])
    cost = 0.001
    ledger = backtest(sample_labels(returns), np.ones(3), 1, cost * 10000)
    expected = np.prod(1 + returns) * (1 - cost) / (1 + cost)
    assert np.prod(1 + ledger.net_return) == pytest.approx(expected)
    assert ledger.turnover.iloc[1] == pytest.approx(0)


def test_five_session_positions_are_unlevered_signal_sleeves():
    labels = sample_labels(np.zeros(8))
    prediction = np.array([1, 1, -1, -1, -1, -1, -1, -1])
    ledger = backtest(labels, prediction, 5, 0)
    np.testing.assert_allclose(ledger.position, [0.2, 0.4, 0.4, 0.4, 0.4, 0.2, 0, 0])
    assert ledger.position.between(0, 1).all()
    assert ledger.net_return.eq(0).all()


def test_transaction_costs_include_weight_drift_rebalancing():
    labels = sample_labels(np.array([0.5, 0.0]))
    ledger = backtest(labels, [1, -1], 2, 10)
    np.testing.assert_allclose(ledger.position, [0.5, 0.5])
    # After a 50% asset gain, the risky weight drifts from 0.5 to 0.6.
    assert ledger.turnover.iloc[1] > 0.59  # Rebalance ~0.1 plus final sale ~0.5.
    assert ledger.net_return.iloc[1] < 0


def test_cash_and_initial_loss_drawdown_are_handled():
    labels = sample_labels(np.array([-0.1, 0.0, 0.0]))
    cash = backtest(labels, np.zeros(3), 1, 5)
    assert performance(cash)["cumulative_return"] == 0
    risky = backtest(labels, np.ones(3), 1, 0)
    assert performance(risky)["maximum_drawdown"] == pytest.approx(-0.1)


def test_increasing_cost_cannot_increase_terminal_wealth():
    labels = sample_labels(np.array([0.01, -0.02, 0.03, -0.01, 0.01, 0.03]))
    prediction = [1, -1, 1, -1, 1, 1]
    wealth = [np.prod(1 + backtest(labels, prediction, 5, cost).net_return) for cost in [0, 5, 10, 25]]
    assert np.all(np.diff(wealth) <= 0)


def test_ridge_selection_and_predictions_ignore_diagnostic_labels(tmp_path):
    from slv_research.models import fit_predict
    rng = np.random.default_rng(51)
    n = 160
    X = pd.DataFrame({"slv_return_lag_0": rng.normal(size=n), "slv_momentum_5": rng.normal(size=n)})
    y = rng.normal(size=n) * 0.01
    masks = {"train": np.arange(n) < 80,
             "validation": (np.arange(n) >= 80) & (np.arange(n) < 120),
             "diagnostic": np.arange(n) >= 120}
    changed_y = y.copy()
    changed_y[masks["diagnostic"]] += 100
    first = fit_predict("ridge", X, None, y, masks, 1, {}, tmp_path / "first")
    second = fit_predict("ridge", X, None, changed_y, masks, 1, {}, tmp_path / "second")
    np.testing.assert_allclose(first[0], second[0])
    np.testing.assert_allclose(first[1], second[1])
    assert first[2]["chosen"] == second[2]["chosen"]
