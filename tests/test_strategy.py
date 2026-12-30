from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from btm.config import Config
from btm.market import NY, features, schedule, synthetic
from btm.report import summarize
from btm.strategy import Fill, backtest, leverage, order_times, signals, target


@pytest.fixture
def sample():
    cfg = Config(start_date=date(2024, 3, 8), end_date=date(2024, 3, 12), lookback=2)
    days = schedule(cfg)
    bars = synthetic(days)
    return cfg, days, bars


def test_calendar_and_prior_only_bands(sample):
    cfg, days, bars = sample
    points = features(bars, days, cfg)
    assert len(points) == 26
    assert points.index[0].isoformat() == "2024-03-08T10:00:00-05:00"
    assert points.index[13].isoformat() == "2024-03-11T10:00:00-04:00"
    moves = [
        abs(bars.loc[t : t + pd.Timedelta(minutes=29)].close.iloc[-1] / bars.at[t, "open"] - 1)
        for t in days.open.iloc[1:3]
    ]
    prior = [bars.loc[t - pd.Timedelta(minutes=1), "close"] for t in days.close.iloc[:3]]
    p = points.iloc[0]
    assert p.sigma == pytest.approx(np.mean(moves))
    assert p.upper == pytest.approx(max(p.opening, prior[-1]) * (1 + np.mean(moves)))
    assert p.lower == pytest.approx(min(p.opening, prior[-1]) * (1 - np.mean(moves)))
    assert p.daily_vol == pytest.approx(np.std(np.diff(prior) / prior[:-1], ddof=1))
    first = bars.loc[days.open.iloc[3] :].head(30)
    expected = np.average(first[["high", "low", "close"]].mean(axis=1), weights=first.volume)
    assert p.vwap == pytest.approx(expected)
    assert p.price == first.close.iloc[-1]
    assert p.next_open == bars.at[points.index[0], "open"]


def test_future_mutation_cannot_change_signal(sample):
    cfg, days, bars = sample
    before = signals(features(bars, days, cfg))
    bars.loc[before.index[0] :, ["open", "high", "low", "close"]] *= 1.3
    after = signals(features(bars, days, cfg))
    assert before.iloc[0].next_open != after.iloc[0].next_open
    pd.testing.assert_series_equal(
        before.iloc[0].drop("next_open"), after.iloc[0].drop("next_open")
    )


def test_early_close_and_holiday():
    cfg = Config(start_date=date(2024, 11, 28), end_date=date(2024, 12, 3), lookback=2)
    days = schedule(cfg)
    bars = synthetic(days)
    plan = signals(features(bars, days, cfg))
    assert list(plan.groupby("day").size()) == [7, 13]
    assert plan.index[6].isoformat() == "2024-11-29T13:00:00-05:00"
    assert plan.iloc[6].session_end
    assert plan.iloc[6].dynamic == 0
    assert np.isfinite(plan.iloc[-1].sigma)


def test_corrupt_data_rejected(sample):
    cfg, days, bars = sample
    with pytest.raises(ValueError, match="missing 1 regular minutes"):
        features(bars.iloc[1:], days, cfg)
    with pytest.raises(ValueError, match="Duplicate"):
        features(pd.concat([bars, bars.head(1)]), days, cfg)
    bars.iloc[0, 1] = 0
    with pytest.raises(ValueError, match="OHLCV"):
        features(bars, days, cfg)


@pytest.mark.parametrize(
    ("price", "vwap", "old", "base", "tight"),
    [
        (101, 100, 0, 0, 0),
        (102, 103, 1, 1, 0),
        (98, 97, -1, -1, 0),
        (100, 101, 1, 1, 0),
        (98, 100, 1, -1, -1),
        (102, 100, -1, 1, 1),
    ],
)
def test_exit_and_reversal_rules(price, vwap, old, base, tight):
    row = SimpleNamespace(upper=101, lower=99, price=price, vwap=vwap, session_end=False)
    assert target(row, old, "opposite") == base
    assert target(row, old, "dynamic") == tight
    assert target(row, old, "band_vwap") == tight


def test_leverage():
    cfg = Config()
    assert leverage(0, cfg) == 4
    assert leverage(0.001, cfg) == 4
    assert leverage(0.01, cfg) == 2
    assert leverage(0.04, cfg) == 0.5


def example():
    index = pd.DatetimeIndex(["2024-01-02 10:00", "2024-01-02 10:30", "2024-01-02 16:00"], tz=NY)
    return signals(
        pd.DataFrame(
            {
                "price": [102, 98, 97],
                "next_open": [103, 99, np.nan],
                "opening": 100,
                "day": pd.Timestamp("2024-01-02"),
                "daily_vol": 0.01,
                "upper": 101,
                "lower": 99,
                "vwap": 100,
                "session_end": [False, False, True],
            },
            index=index,
        )
    )


def test_accounting_and_drawdown():
    cfg = Config(initial_capital=1000, commission_per_share=0.02, slippage_per_share=0.01)
    plan = example()
    daily, trades = backtest(plan, cfg)
    dyn = trades[trades.variant == "dynamic"]
    assert list(dyn.shares) == [20, 20]
    assert list(dyn.reason) == ["reverse", "close"]
    assert list(dyn.entry_price) == pytest.approx([103.01, 98.99])
    assert list(dyn.exit_price) == pytest.approx([98.99, 97.01])
    assert dyn.net_pnl.sum() == pytest.approx(20 * (-4.02 + 1.98) - 1.60)
    for key, subset in trades.groupby("variant"):
        assert daily.loc[daily.variant == key, "equity"].iloc[0] == pytest.approx(
            1000 + subset.net_pnl.sum()
        )
    summary = summarize(daily, trades, cfg.initial_capital)
    assert summary.at["buy_hold", "max_drawdown"] == pytest.approx(-0.03)
    assert summary.at["dynamic", "max_drawdown"] == pytest.approx(-0.0424)


def test_reversal_sweeps_once_and_close_uses_last_print():
    orders = []

    def fill(time, delta):
        orders.append(delta)
        return Fill(time, 100, "test")

    plan = example()
    assert list(order_times(plan)) == list(plan.index[:2])
    _, trades = backtest(plan, Config(initial_capital=1000), fill)
    assert orders == [10, -20, 10, -20, 20, -40]
    assert trades.iloc[-1].exit_price == pytest.approx(97.001)


def test_no_trades(sample):
    cfg, days, bars = sample
    plan = features(bars, days, cfg)
    plan["upper"], plan["lower"] = np.inf, 0
    daily, trades = backtest(signals(plan), cfg)
    assert trades.empty
    assert daily.loc[daily.variant == "dynamic", "equity"].eq(cfg.initial_capital).all()
    assert np.isnan(summarize(daily, trades, cfg.initial_capital).at["dynamic", "sharpe"])
