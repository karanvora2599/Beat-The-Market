"""Independent verification of ledgers, exposures, reversals and historical examples."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from btm.config import Config
from btm.market import schedule
from btm.vendor import bar_requests, load_bars

R = Path("results/replication")
EVIDENCE = R / "evidence"


def read(k, n):
    return pd.read_csv(R / k / (n + ".csv"), parse_dates=["day"])


cfg = Config(start_date=date(2018, 5, 22), end_date=date(2026, 12, 30), max_missing_minutes=14)
days = schedule(cfg)
bars = load_bars(bar_requests(days, cfg)).sort_index()
z = pd.read_csv(R / "ohlc.csv", index_col=0, parse_dates=True)
a = read("bars", "daily").query('variant=="dynamic"').set_index("day")
m = read("bars", "daily").query('variant=="buy_hold"').set_index("day")
depth_daily = read("l2", "daily").query('variant=="dynamic"').set_index("day")
s = read("bars", "signals")
rows = []
for k in ["bars", "l2", "early0", "early1", "early2", "sync0", "sync1"]:
    d = read(k, "daily")
    tr = read(k, "trades")
    sig = read(k, "signals")
    for v in ["opposite", "band_vwap", "dynamic"]:
        g = d[d.variant == v].set_index("day")
        t = tr[tr.variant == v].set_index("day")
        side = np.where(t.side == "long", 1, -1)
        inputs = sig.groupby("day").first()
        lev = np.minimum(4, 0.02 / inputs.daily_vol) if v == "dynamic" else 1
        size = np.floor((g.equity - g.net_pnl) * lev / inputs.opening)
        assert (size == g.shares).all() and (t.shares == size.loc[t.index]).all()
        entry = t.entry_decision.map(sig.set_index("decision").next_open) + side * 0.001
        exit_ref = sig.set_index("decision").next_open.fillna(sig.set_index("decision").price)
        exit_price = t.exit_decision.map(exit_ref) - side * 0.001
        if k != "l2":
            assert np.allclose(entry, t.entry_price, atol=1e-8, rtol=0)
            assert np.allclose(exit_price, t.exit_price, atol=1e-8, rtol=0)
        pnl = ((t.exit_price - t.entry_price) * side - 0.007) * t.shares
        assert np.allclose(pnl, t.net_pnl)
        error = (
            (100000 + pnl.groupby(level=0).sum().reindex(g.index, fill_value=0).cumsum() - g.equity)
            .abs()
            .max()
        )
        assert error < 0.0001
        rows.append(
            {
                "feed": k,
                "variant": v,
                "days": len(g),
                "round_trips": len(t),
                "max_equity_error": error,
            }
        )
pd.DataFrame(rows).to_csv(EVIDENCE / "checks.csv", index=False)


def utc(x):
    return pd.Timestamp(x).tz_convert("UTC")


detail = []
for day, op, cl in days.loc[a.index].itertuples():
    x = bars.loc[op : cl - pd.Timedelta(minutes=1)]
    h = x.high.max()
    b = x.low.min()
    p = x.open.iloc[0]
    end = x.close.iloc[-1]
    # Require both a move away from the open and a move back before close.
    rev = max(min(h - p, h - end), min(p - b, end - b)) / p
    exposure = a.at[day, "shares"] * p / (a.at[day, "equity"] - a.at[day, "net_pnl"])
    detail.append(
        {"day": day, "reversal": rev, "leverage": exposure, "minutes": (cl - op).seconds / 60}
    )
q = pd.DataFrame(detail).set_index("day")
t = read("bars", "trades").query('variant=="dynamic"')
t["time"] = [
    (utc(b) - utc(a)).seconds / 60 for a, b in zip(t.entry_decision, t.exit_decision, strict=False)
]
q["time"] = t.groupby("day").time.sum().reindex(q.index, fill_value=0)
q["effective"] = q.leverage * q.time / q.minutes
print("realized", q.leverage[q.time > 0].mean(), q.effective.mean(), q.time.sum() / q.minutes.sum())
ix = q.reversal.nlargest(25).index
print("reversals", [(1 + y.loc[ix, "return"]).prod() - 1 for y in [m, a, depth_daily]])
q["market"] = m["return"]
q["bars"] = a["return"]
q["depth"] = depth_daily["return"]
q.to_csv(EVIDENCE / "exposure.csv")
hist = []
for k, dates in [
    ("early0", ["2008-10-13", "2008-10-15", "2008-11-13"]),
    ("early1", ["2013-07-31"]),
]:
    g = read(k, "signals")
    for _, row in g[g.day.isin(pd.to_datetime(dates))].iterrows():
        ref = g[(g.day < row.day) & (g.decision.str[11:16] == row.decision[11:16])].tail(14)
        assert np.isclose(ref.move.mean(), row.sigma)
        hist.extend([(row.decision, j.day, j.move) for j in ref.itertuples()])
pd.DataFrame(hist, columns=["decision", "input_day", "absolute_move"]).to_csv(
    EVIDENCE / "early_history.csv", index=False
)
print(pd.read_csv(EVIDENCE / "checks.csv").max_equity_error.max())
