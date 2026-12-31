"""Run independent SPY windows without splicing feeds or filling missing prints."""

from datetime import date
from pathlib import Path

import pandas as pd

from btm.config import Config
from btm.market import features, schedule
from btm.strategy import backtest, signals

root = Path("results/replication")
for feed, intervals in [
    ("sync", [("2016-01-26", "2019-08-12"), ("2019-09-04", "2026-10-24")]),
    (
        "early",
        [("2008-02-12", "2009-07-27"), ("2009-08-18", "2013-12-23"), ("2014-01-17", "2021-05-07")],
    ),
]:
    if feed == "sync":
        x = pd.read_parquet("data/alternate.parquet").set_index("ts")
    else:
        x = (
            pd.read_csv("data/early.zip", parse_dates=["date"])
            .drop_duplicates()
            .set_index("date")
            .sort_index()
        )
        assert x.index.is_unique
        x.index = (
            (x.index + pd.Timedelta(hours=2)).tz_localize("America/New_York").tz_convert("UTC")
        )
        x = x[x.volume > 0]
    for i, (a, b) in enumerate(intervals):
        cfg = Config(
            start_date=date.fromisoformat(a), end_date=date.fromisoformat(b), max_missing_minutes=14
        )
        days = schedule(cfg)
        print(feed, i, days.index[0], days.index[-1], flush=True)
        s = signals(features(x, days, cfg))
        d, t = backtest(s, cfg)
        dest = root / f"{feed}{i}"
        dest.mkdir(exist_ok=True)
        s.to_csv(dest / "signals.csv")
        d.to_csv(dest / "daily.csv", index=False)
        t.to_csv(dest / "trades.csv", index=False)
