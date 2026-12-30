from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from btm.config import Config
from btm.market import features, schedule, synthetic
from btm.vendor import InsufficientDepth, sweep_updates


def test_replay_respects_changes():
    start = pd.Timestamp("2025-07-01T14:00:00Z")
    end = start + pd.Timedelta(seconds=2)

    def row(offset, size):
        data = {"ts_recv": start + pd.Timedelta(milliseconds=offset), "bid_px_00": 99.99}
        for i in range(10):
            data[f"ask_px_{i:02}"] = 100 + i * 0.01
            data[f"ask_sz_{i:02}"] = size if i == 0 else 10
        return data

    rows = [row(0, 10), row(5, 10), row(8, 5), row(10, 15)]
    with pytest.raises(InsufficientDepth):
        sweep_updates(rows[:3], 110, start, end)
    fill = sweep_updates(rows, 110, start, end)
    assert fill.model == "mbp-10-replay"
    assert fill.time == rows[-1]["ts_recv"]
    assert fill.price == pytest.approx(100 + 4.5 / 110)
    with pytest.raises(ValueError, match="outside"):
        sweep_updates([row(2010, 20)], 10, start, end)


def test_gaps_preserve_wall_clock_and_protect_fills():
    cfg = Config(start_date=date(2024, 1, 2), end_date=date(2024, 1, 4))
    days = schedule(cfg)
    bars = synthetic(days)
    start = days.open.iloc[-1]
    original = features(bars, days, cfg)
    cfg = replace(cfg, max_missing_minutes=14)
    gap = pd.date_range(start + pd.Timedelta(minutes=27), periods=14, freq="min")
    reduced = features(bars.drop(gap), days, cfg)
    assert len(original) == len(reduced) + 1
    assert reduced.index[-12].strftime("%H:%M") == "10:30"
    assert reduced.missing_minutes.iloc[-1] == 14
    assert reduced.price.iloc[-12] == original.price.iloc[-12]
    with pytest.raises(ValueError, match="execution minute"):
        features(bars.drop(start + pd.Timedelta(minutes=30)), days, cfg)
    with pytest.raises(ValueError, match="regular minutes"):
        features(bars.drop(start), days, cfg)
