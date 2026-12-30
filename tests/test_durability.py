import numpy as np
import pandas as pd
import pytest

from btm.config import Config
from btm.decay import block_sums, markouts, persistence, regression, scan_break, simultaneous_means
from btm.frequency import order_flows, portfolio
from btm.tick_study import micro_moves


def test_first_book_and_asof_no_future_quote():
    start = pd.Timestamp("2024-05-13 14:00:00Z")
    df = pd.DataFrame(
        {"bid_px_00": [99.0, 100.0, 103.0], "ask_px_00": [101.0, 102.0, 105.0]},
        index=start + pd.to_timedelta([110, 250, 1001], unit="ms"),
    )
    mid, net, count, first = micro_moves(df, start, 1, 0.01)
    assert count == 3 and first == pytest.approx(110)
    assert np.isnan(mid[100])
    assert mid[250] == mid[1000] == 100
    assert mid[2000] == 400
    assert net[250] == pytest.approx(-1.02 / 101 * 1e4)
    short, _, _, _ = micro_moves(df, start, -1, 0.01)
    assert short[2000] == -400


def test_block_inference_and_weights():
    assert block_sums(np.array([[1], [2], [5]]), 2).ravel().tolist() == [3, 7, 6]
    dates = pd.bdate_range("2024-01-01", periods=20)
    events = pd.DataFrame({1: [2] * 20 + [10]}, index=dates.append(dates[:1]))
    stats = simultaneous_means(events, dates, 1000, np.random.default_rng(42), 5)
    assert stats.mean_bp.iloc[0] == pytest.approx(50 / 21)
    assert stats.entries.iloc[0] == 21
    assert stats.lo_bp.iloc[0] < stats.mean_bp.iloc[0] < stats.hi_bp.iloc[0]


def test_direct_difference_is_post_minus_early():
    dates = pd.bdate_range("2024-03-01", periods=100)
    events = pd.DataFrame({5: np.where(dates < "2024-05-13", 2.0, -0.5)}, index=dates)
    stats = simultaneous_means(events, dates, 250, np.random.default_rng(3), change=True)
    assert stats.mean_bp.iloc[0] == pytest.approx(-2.5)
    assert stats.entries.iloc[0] == 100


def test_alpha_change_separates_shift_in_beta():
    n = 600
    d = pd.bdate_range("2020-01-01", periods=n)
    x = np.random.default_rng(98).normal(0, 0.01, n)
    y = np.where(np.arange(n) < 300, 0.001 + 0.5 * x, -0.001 - 0.2 * x)
    frame = pd.DataFrame({"market": x, "strategy": y}, index=d)
    change = regression(frame, d[300])
    assert change["alpha"] == pytest.approx(-0.002 * 252)
    assert change["beta"] == pytest.approx(-0.7)
    assert regression(frame.iloc[:300])["alpha"] == pytest.approx(0.001 * 252)
    scan = scan_break(
        frame.assign(strategy=np.repeat([0.002, -0.002], 300)), 100, 5, np.random.default_rng(33)
    )
    assert abs((scan["first_session_after"] - d[300]).days) < 4
    assert scan["search_p"] < 0.05


def test_forward_windows_are_disjoint():
    idx = pd.bdate_range("2023-01-01", periods=378)
    df = pd.DataFrame({"market": 0.0005, "strategy": 0.001}, index=idx)
    a = persistence(df)
    assert list(a["first"]) == [idx[252], idx[315]]
    assert a["last"].iloc[0] == idx[314]
    df.iloc[252:315, 1] = -0.01
    b = persistence(df)
    assert a.trailing.iloc[0] == b.trailing.iloc[0]
    assert b.forward.iloc[0] < 0


def test_minute_clock_cashflow_reversal_delay():
    op = np.arange(100.0, 135.0)[None, :]
    state = np.zeros_like(op)
    state[0, 29:31] = 1
    state[0, 31:] = -1
    cfg = Config(initial_capital=100.0, commission_per_share=0.01, slippage_per_share=0.01)
    for delay in [0, 1]:
        delta, px = order_flows(op, state, np.array([137.0]), np.array([35]), 1, delay)
        assert delta.sum() == 0
        assert list(px[delta != 0]) == [130 + delay, 132 + delay, 137]
        r, n = portfolio(op, delta, px, np.ones(1), cfg, 0)
        assert n[0] == 2
        assert r[0] == pytest.approx((-3 + delay - 0.08) / 100)


def test_markouts_never_use_next_session_or_overrun_close():
    day = pd.Timestamp("2024-01-02")
    close = pd.Timestamp("2024-01-02T21:00:00Z")
    bars = pd.DataFrame(
        {"open": 100, "close": 101},
        index=pd.date_range(close - pd.Timedelta(minutes=30), periods=200, freq="min"),
    )
    days = pd.DataFrame({"close": [close]}, index=[day])
    trades = pd.DataFrame(
        {"entry_decision": ["2024-01-02T20:30:00Z"], "entry_price": [100.1], "side": ["short"]},
        index=[day],
    )
    raw, net = markouts(trades, bars, days, Config())
    assert raw[30].iloc[0] == -100
    assert np.isnan(raw[60].iloc[0])
    assert net[30].iloc[0] == pytest.approx((-0.9 - 0.008) / 100.1 * 1e4)
