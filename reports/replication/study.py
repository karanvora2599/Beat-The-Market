"""SPY paper validation. Run at the repository root with PYTHONPATH=."""

import csv
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

from btm.config import Config
from btm.decay import growth, profile, regression, scan_break
from btm.market import schedule
from btm.vendor import bar_requests, load_bars

R = Path("results/replication")
EVIDENCE = R / "evidence"
EVIDENCE.mkdir(exist_ok=True)
rng = np.random.default_rng(20261231)


def put(name, x):
    if isinstance(x, list):
        x = pd.DataFrame(x)
    x.to_csv(EVIDENCE / (name + ".csv"), index=False, float_format="%.10g")
    return x


def load(k, n):
    return pd.read_csv(R / k / (n + ".csv"), parse_dates=["day"])


def group(x, v="dynamic"):
    return x[x.variant == v].copy().set_index("day")


models = ["bars", "l2", "early0", "early1", "early2", "sync0", "sync1"]
D = {k: load(k, "daily") for k in models}
T = {k: load(k, "trades") for k in models}
S = {k: load(k, "signals").set_index("decision") for k in models}
assert S["bars"].equals(S["l2"])
for k, j in [("bars", "bars"), ("l2", "l2_replay")]:
    for name in ["daily", "trades", "signals"]:
        previous = Path("results/SPY_2018-05-22_2026-12-30_" + j + "/" + name + ".csv")
        if not previous.exists():
            print("Prior-run comparison unavailable for", previous)
            continue
        old = pd.read_csv(previous)
        pd.testing.assert_frame_equal(old, pd.read_csv(R / k / (name + ".csv")))
d = group(D["bars"])
r = d["return"]
m = group(D["bars"], "buy_hold")["return"]
f = group(D["bars"], "band_vwap")["return"]
depth_returns = group(D["l2"])["return"]
dt = r.index
post = "2024-05-13"
ranges = {
    "all": ("2000", "2030"),
    "paper": ("2007-05", "2024-05"),
    "update": ("2024-05", "2025-09"),
    "later": ("2025-09", "2030"),
    "post": (post, "2030"),
    "pre": ("2007", post),
}


def cut(x, p):
    a, b = ranges[p]
    return x[(x.index >= a) & (x.index < b)]


def pf(v):
    return v[v > 0].sum() / (-v[v < 0].sum()) if (v < 0).any() else np.nan


def ddinfo(x):
    eq = (1 + x).cumprod()
    dd = eq / eq.cummax().clip(lower=1) - 1
    dur = (dd < 0).groupby((dd == 0).cumsum()).cumsum()
    trough = dd.idxmin()
    rest = dd.loc[trough:]
    return {
        "trough": trough,
        "recovery": rest[rest == 0].first_valid_index(),
        "max_under": dur.max(),
        "ongoing": dur.iloc[-1],
    }


rows = []
for k in models:
    for v in D[k].variant.unique():
        daily = group(D[k], v)
        for p in ranges:
            a = cut(daily, p)
            if len(a) < 2:
                continue
            y = a["return"]
            b = group(D[k], "buy_hold")["return"].loc[a.index]
            g = pd.DataFrame({"market": b, "strategy": y})
            tr = cut(group(T[k], v), p)
            z = profile(g)
            rows.append(
                dict(
                    feed=k,
                    variant=v,
                    period=p,
                    start=y.index[0],
                    end=y.index[-1],
                    **z,
                    **(regression(g) if v != "buy_hold" else {}),
                    **ddinfo(y),
                    vol=y.std() * np.sqrt(252),
                    sortino=y.mean() * np.sqrt(252) / np.sqrt(np.mean(np.minimum(y, 0) ** 2)),
                    calmar=-z["cagr"] / z["drawdown"],
                    hit=(y > 0).mean(),
                    active_hit=(y[y != 0] > 0).mean(),
                    skew=y.skew(),
                    worst=y.min(),
                    best=y.max(),
                    trades=len(tr),
                    win=(tr.net_pnl > 0).mean(),
                    pf=pf(tr.net_pnl),
                    expectancy=tr.net_pnl.mean(),
                    gross=tr.gross_pnl.sum(),
                    net=tr.net_pnl.sum(),
                    fees=tr.commission.sum(),
                    per_share=(tr.net_pnl / tr.shares).mean(),
                )
            )
put("portfolio", rows)
# PDF FAQ 24. Parse only the stated monthly cells, ignoring the annual column.
vals = {}
for line in PdfReader("Beat_the.pdf").pages[41].extract_text(extraction_mode="layout").splitlines():
    w = line.split()
    if w and w[0].isdigit() and 2007 <= int(w[0]) <= 2025:
        yr = int(w[0])
        for j, val in enumerate(w[1:-1], 5 if yr == 2007 else 1):
            vals[pd.Period(f"{yr}-{j:02}", freq="M")] = float(val) / 100
paper = pd.Series(vals)
assert len(paper) == 220 and np.isclose(paper.iloc[-1], -0.029)


def months(y):
    return (y + 1).groupby(y.index.to_period("M")).prod() - 1


mm = pd.DataFrame({"paper": paper})
rec = []
for k in models:
    y = group(D[k])["return"]
    x = months(y)
    x = x[(x.index > y.index[0].to_period("M")) & (x.index < y.index[-1].to_period("M"))]
    mm[k] = x
    both = mm[["paper", k]].dropna()
    for label, q in [
        ("all", both),
        ("original", both[both.index < "2024-05"]),
        ("update", both[both.index >= "2024-05"]),
    ]:
        if len(q) < 2:
            continue
        e = q[k] - q.paper
        rec.append(
            {
                "feed": k,
                "period": label,
                "n": len(e),
                "first": e.index[0],
                "last": e.index[-1],
                "corr": q[k].corr(q.paper),
                "mae": e.abs().mean(),
                "rmse": np.sqrt(np.mean(e**2)),
                "bias": e.mean(),
                "signs": (q[k] * q.paper > 0).sum(),
                "match": (e.abs() <= 0.0005).sum(),
                "published": growth(q.paper),
                "ours": growth(q[k]),
                "drift": np.polyfit(np.arange(len(e)), e.abs(), 1)[0] * 12,
            }
        )
mm["difference"] = mm.bars - mm.paper
put("monthly", mm.rename_axis("month").reset_index())
put("agreement", rec)
assert mm.difference.count() == 87
# Independently reconstruct every signal from minute data, retaining the prior slots.
cfg = Config(start_date=date(2018, 5, 22), end_date=date(2026, 12, 30), max_missing_minutes=14)
days = schedule(cfg)
bars = load_bars(bar_requests(days, cfg)).sort_index()
bars.index = bars.index.tz_convert("America/New_York")
cases = [
    "2008-10-13",
    "2008-10-15",
    "2008-11-13",
    "2013-07-31",
    "2018-10-10",
    "2020-03-18",
    "2022-01-20",
    "2022-01-31",
    "2022-04-29",
]
s = S["bars"]
h = {}
daily = []
checks = []
audits = []
minutes = []
history = []
for day, op, cl in days.itertuples():
    b = bars.loc[op : cl - pd.Timedelta(minutes=1)]
    o = b.open.iloc[0]
    daily.append([day, o, b.high.max(), b.low.min(), b.close.iloc[-1]])
    vol = b.volume.cumsum()
    vw = ((b.high + b.low + b.close) * b.volume).cumsum() / vol / 3
    if str(day.date()) in cases:
        minutes.append(b.assign(vwap=vw))
    cp = np.array([a[-1] for a in daily[-16:-1]])
    astate = 0
    for stamp in pd.date_range(op, cl, freq="30min")[1:].tz_convert(bars.index.tz):
        minute = stamp - pd.Timedelta(minutes=1)
        if minute not in b.index:
            continue
        key = stamp.strftime("%H:%M")
        price = b.at[minute, "close"]
        ref = h.setdefault(key, [])
        if day >= dt[0]:
            sigma = np.mean([v for _, v in ref[-14:]])
            u = max(o, cp[-1]) * (1 + sigma)
            lo = min(o, cp[-1]) * (1 - sigma)
            v = vw.at[minute]
            astate = 0 if stamp == cl else (1 if price > u else -1 if price < lo else astate)
            target = (
                0 if stamp == cl else (1 if price > max(u, v) else -1 if price < min(lo, v) else 0)
            )
            checks.append(
                [
                    str(stamp),
                    sigma,
                    u,
                    lo,
                    v,
                    np.std(np.diff(cp) / cp[:-1], ddof=1),
                    astate,
                    target,
                    target,
                ]
            )
            if str(day.date()) in cases:
                history.extend([(str(stamp), str(j.date()), val) for j, val in ref[-14:]])
        ref.append((day, abs(price / o - 1)))
check = pd.DataFrame(
    checks, columns="decision sigma upper lower vwap daily_vol opposite band_vwap dynamic".split()
).set_index("decision")
assert check.index.equals(s.index)
for col in check:
    err = (s[col] - check[col]).abs()
    audits.append([col, len(err), err.max(), (err > 1e-8).sum()])
    assert err.max() < 1e-8
put("reconstruction", pd.DataFrame(audits, columns=["field", "rows", "max_error", "exceptions"]))
put("example_history", pd.DataFrame(history, columns=["decision", "input_day", "absolute_move"]))
pd.concat(minutes).to_csv(R / "example_minutes.csv")
put(
    "examples",
    pd.concat(
        [
            S[k].loc[S[k].day.isin(pd.to_datetime(cases))].reset_index().assign(feed=k)
            for k in models
        ]
    ),
)
examples = []
for k in models:
    for variant in ["opposite", "band_vwap", "dynamic"]:
        a = group(D[k], variant)
        tr = group(T[k], variant)
        tr["fraction"] = tr.net_pnl / (a.equity - a.net_pnl).reindex(tr.index)
        examples.append(tr[tr.index.isin(pd.to_datetime(cases))].reset_index().assign(feed=k))
put("example_trades", pd.concat(examples))
z = pd.DataFrame(daily, columns="day open high low close".split()).set_index("day")
z.to_csv(R / "ohlc.csv")
print("reconstruction passed", len(s), flush=True)

# All P&L diagnostics use day-start equity unless labelled as dollar quantities.
t = group(T["bars"])
tl = group(T["l2"])
assert t[["side", "entry_decision", "exit_decision"]].equals(
    tl[["side", "entry_decision", "exit_decision"]]
)
base = d.equity - d.net_pnl
t["bp"] = t.net_pnl / base.reindex(t.index) * 1e4
t["per_share"] = t.net_pnl / t.shares
t["time"] = t.entry_decision.str[11:16]
t["kind"] = np.where(
    t.entry_decision == t.exit_decision.shift(),
    "Reverse",
    np.where(t.index.duplicated(), "Re-entry", "First"),
)
assert np.allclose(t.bp.groupby(level=0).sum().reindex(dt, fill_value=0), r * 1e4)


def ts(x):
    return pd.Timestamp(x).tz_convert(bars.index.tz)


exc = []
matching = []
for day, a in t.iterrows():
    start = ts(a.entry_decision)
    stop = ts(a.exit_decision)
    b = bars.loc[start : stop - pd.Timedelta(minutes=1)]
    side = 1 if a.side == "long" else -1
    up = max(b.high.max(), a.exit_price, a.entry_price)
    low = min(b.low.min(), a.exit_price, a.entry_price)
    excursion = (np.array([up, low]) / a.entry_price - 1) * side * 1e4
    exc.append([excursion.max(), excursion.min(), (stop - start).seconds // 60])
    # Feasible individual trades: preserve day, direction, duration, shares and costs.
    plan = s.loc[s.day.eq(day)]
    prices = dict(zip(plan.index, plan.next_open, strict=False))
    prices[plan.index[-1]] = plan.price.iloc[-1]
    choices = []
    for stamp, price in prices.items():
        end = str(ts(stamp) + (stop - start))
        if end in prices:
            choices.append(((prices[end] - price) * side - 0.009) * a.shares / base.at[day] * 1e4)
    assert np.isclose(a.bp, choices).any()
    matching.append(choices)
t[["mfe", "mae", "minutes"]] = exc


def tradesum(g):
    x = g.net_pnl
    return {
        "n": len(x),
        "win": (x > 0).mean(),
        "avg": x.mean(),
        "pnl": x.sum(),
        "pf": pf(x),
        "bp": g.bp.mean(),
        "avg_win": x[x > 0].mean(),
        "med_win": x[x > 0].median(),
        "avg_loss": x[x < 0].mean(),
        "med_loss": x[x < 0].median(),
        "payoff": -x[x > 0].mean() / x[x < 0].mean(),
        "per_share": g.per_share.mean(),
        "mfe": g.mfe.median(),
        "mae": g.mae.median(),
        "hold": g.minutes.median(),
        "win_run": (x > 0).groupby((x <= 0).cumsum()).cumsum().max(),
        "loss_run": (x < 0).groupby((x >= 0).cumsum()).cumsum().max(),
    }


put(
    "trade_groups",
    [
        dict(group=c, key=k, **tradesum(a))
        for c in ["time", "kind", "side", "reason", "minutes", "period", "year"]
        for k, a in t.assign(
            period=np.where(t.index >= post, "Post", "Pre"), year=t.index.year
        ).groupby(c)
    ]
    + [dict(group="all", key="All", **tradesum(t))],
)
put("trade_detail", t.reset_index())
# Conditional characteristics, using only prior completed price patterns.
hi, lo, co, op = z.high, z.low, z.close, z.open
span = hi - lo
u = (op - lo) / span
w = (co - lo) / span
pat = {
    "NR4": span == span.rolling(4).min(),
    "NR7": span == span.rolling(7).min(),
    "Inside": (hi < hi.shift()) & (lo > lo.shift()),
    "Outside": (hi > hi.shift()) & (lo < lo.shift()),
    "Triangle": (hi < hi.shift().rolling(2).min()) & (lo > lo.shift().rolling(2).max()),
    "Trend": (((u < 0.15) & (w > 0.85)) | ((u > 0.85) & (w < 0.15)))
    & (span > span.shift().rolling(14).mean()),
    "Big tail": ((u > 0.75) & (w > 0.75)) | ((u < 0.25) & (w < 0.25)),
    "Extreme close": (w > 0.9) | (w < 0.1),
}
vix = (
    pd.read_csv("data/VIX_History.csv", parse_dates=["DATE"], date_format="%m/%d/%Y")
    .set_index("DATE")
    .OPEN.reindex(dt)
)
print("VIX missing", vix.isna().sum())
gap = (op / co.shift() - 1).loc[dt]
delta = co.diff()
up = delta.clip(lower=0).ewm(alpha=0.2, adjust=False).mean()
dn = (-delta).clip(lower=0).ewm(alpha=0.2, adjust=False).mean()
rsi = (100 * up / (up + dn)).shift().loc[dt]
mask = {k: x.shift().loc[dt].astype(bool) for k, x in pat.items()}
mask.update(
    {
        k: dt.day_of_week == i
        for i, k in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    }
)
mask.update(
    {"Gap below -1": gap < -0.01, "Gap above 1": gap > 0.01, "Small gap": gap.abs() <= 0.01}
)
ma = co.rolling(200).mean().shift().loc[dt]
mask.update({"Above MA200": co.shift().loc[dt] > ma, "Below MA200": co.shift().loc[dt] <= ma})
mask.update({f"VIX above {j}": vix > j for j in [6, 10, 15, 20, 25, 30, 35, 40, 45, 50]})


def fit(y, x):
    return OLS(np.array(y), np.column_stack([np.ones(len(y)), x])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 10, "use_correction": True}
    )


regs = []
for key, flag in mask.items():
    valid = ma.notna() if "MA" in key else (vix.notna() if "VIX" in key else np.ones(len(r), bool))
    a = r[valid]
    q = np.asarray(flag)[valid]
    g = a[q]
    if q.all() or not q.any():
        continue
    mod = fit(a * 1e4, q)
    low, high = mod.conf_int()[1]
    regs.append(
        {
            "name": key,
            "n": len(g),
            "mean": g.mean() * 1e4,
            "win": (g > 0).mean(),
            "sharpe": g.mean() / g.std() * np.sqrt(252),
            "diff": mod.params[1],
            "low": low,
            "high": high,
            "p": mod.pvalues[1],
            "t": mod.tvalues[1],
        }
    )
mod = fit(r * 1e4, rsi)
regs.append(
    {
        "name": "RSI5",
        "n": len(r),
        "diff": mod.params[1],
        "low": mod.conf_int()[1, 0],
        "high": mod.conf_int()[1, 1],
        "p": mod.pvalues[1],
        "t": mod.tvalues[1],
    }
)
reg = pd.DataFrame(regs)
reg["holm"] = multipletests(reg.p, method="holm")[1]
put("regimes", reg)
qrows = []
for quarter, val in {
    "2008Q4": 16,
    "2020Q1": 7,
    "2022Q2": 12,
    "2011Q3": 7,
    "2018Q4": 31,
    "2010Q2": 2,
    "2009Q1": 8,
    "2008Q1": 6,
    "2008Q3": 19,
    "2015Q3": 9,
}.items():
    for k in models:
        y = group(D[k])["return"]
        g = y[y.index.to_period("Q") == quarter]
        if not len(g):
            continue
        q = pd.Period(quarter)
        qrows.append(
            {
                "q": quarter,
                "paper": val,
                "feed": k,
                "n": len(g),
                "first": g.index[0],
                "last": g.index[-1],
                "ret": growth(g),
                "market": growth(group(D[k], "buy_hold")["return"].loc[g.index]),
                "partial": q.start_time < y.index[0] or q.end_time > y.index[-1],
            }
        )
put("quarters", qrows)
draw = m.add(1).cumprod()
draw = draw / draw.cummax().clip(lower=1) - 1

# Reversal size = largest move against closing direction from an intraday extreme back to close.
reversal = (
    pd.concat([np.minimum(hi - co, hi - op), np.minimum(co - lo, op - lo)], axis=1).max(axis=1) / op
)
stress = {f"Worst {j}": m.nsmallest(j).index for j in [10, 25, 50]}
stress.update(
    {
        "Largest gaps": gap.abs().nlargest(25).index,
        "Reversals": reversal.loc[dt].nlargest(25).index,
        "Widest range": (span / op).loc[dt].nlargest(25).index,
        "High VIX": vix.nlargest(25).index,
        "March halts": pd.to_datetime(["2020-03-09", "2020-03-12", "2020-03-16", "2020-03-18"]),
        "DD 10": dt[draw <= -0.1],
        "DD 20": dt[draw <= -0.2],
    }
)
put(
    "stress",
    [
        {
            "key": k,
            "n": len(ix),
            "market": growth(m.loc[ix]),
            "bars": growth(r.loc[ix]),
            "l2": growth(depth_returns.loc[ix]),
            "win": (r.loc[ix] > 0).mean(),
            "mean": r.loc[ix].mean() * 1e4,
        }
        for k, ix in stress.items()
    ],
)
put(
    "stress_dates",
    [
        {"key": k, "day": i, "market": m.at[i], "bars": r.at[i], "l2": depth_returns.at[i]}
        for k, ix in stress.items()
        for i in ix
    ],
)
con = []
for n in [1, 5, 10, 20, 50]:
    top = t.nlargest(n, "net_pnl")
    con.append((f"Top {n} trades", top.net_pnl.sum(), top.bp.groupby(level=0).sum() / 1e4))
for pct in [0.01, 0.05]:
    ix = d.net_pnl.nlargest(int(np.ceil(len(d) * pct))).index
    con.append((f"Top {int(pct * 100)} pct days", d.net_pnl.loc[ix].sum(), r.loc[ix]))
for freq in ["M", "Y"]:
    key = d.net_pnl.groupby(dt.to_period(freq)).sum().idxmax()
    ix = dt[dt.to_period(freq) == key]
    con.append((str(key), d.net_pnl.loc[ix].sum(), r.loc[ix]))
for name, ix in [("COVID 2020", dt[dt.year == 2020]), ("VIX above 30", dt[vix > 30])]:
    con.append((name, d.net_pnl.loc[ix].sum(), r.loc[ix]))
put(
    "concentration",
    [
        {
            "group": k,
            "usd": v,
            "share": v / d.net_pnl.sum(),
            "remaining": growth(r - x.reindex(dt, fill_value=0)),
        }
        for k, v, x in con
    ],
)
lev = d.leverage
bucket = pd.cut(lev, [0, 1, 2, 3, 3.99999999, 4], labels=["0-1", "1-2", "2-3", "3-4", "cap"])
jump = (co.pct_change().rolling(14).std().pct_change() > 0.25).loc[dt]
put(
    "leverage",
    [
        {
            "group": k,
            "n": len(ix),
            "lev": lev.loc[ix].mean(),
            "active": (d.trades.loc[ix] > 0).mean(),
            "fixed": growth(f.loc[ix]),
            "dyn": growth(r.loc[ix]),
            "bp": r.loc[ix].mean() * 1e4,
            "net": d.net_pnl.loc[ix].sum(),
            "l2": growth(depth_returns.loc[ix]),
            "downside": r.loc[ix].min(),
        }
        for k, ix in [(str(k), a.index) for k, a in r.groupby(bucket, observed=True)]
        + [
            ("All", dt),
            ("Vol jump", dt[jump]),
            (
                "Peak-trough",
                dt[
                    (dt > d.equity.loc[: d.drawdown.idxmin()].idxmax())
                    & (dt <= d.drawdown.idxmin())
                ],
            ),
        ]
    ],
)
rows2 = []
for k in ["early2", "sync0", "sync1"]:
    a = S[k]
    common = s.index.intersection(a.index)
    q = a.loc[common]
    b = s.loc[common]
    ix = dt.intersection(group(D[k]).index)
    print(k, len(common), len(ix))

    rows2.append(
        {
            "feed": k,
            "n": len(ix),
            "checkpoints": len(common),
            "price_cents": 100 * (q.price - b.price).abs().mean(),
            "vwap_cents": 100 * (q.vwap - b.vwap).abs().mean(),
            "changes": (q.dynamic != b.dynamic).sum(),
            "sessions": q.day[q.dynamic != b.dynamic].nunique(),
            "corr": r.loc[ix].corr(group(D[k])["return"].loc[ix]),
            "nasdaq": growth(r.loc[ix]),
            "other": growth(group(D[k])["return"].loc[ix]),
        }
    )
put("data_sources", rows2)
print("groups done")
# Intraday signed cost bridge at L2 quantities, grouping reversal legs.
orders = {}
for (_, a), (_, b) in zip(t.iterrows(), tl.iterrows(), strict=False):
    for leg, sign in [("entry", 1), ("exit", -1)]:
        side = sign * (1 if b.side == "long" else -1)
        time = b[leg + "_decision"]
        if leg == "exit" and b.reason == "close":
            continue
        it = orders.setdefault(
            time,
            {
                "decision": time,
                "day": b.name,
                "qty": 0,
                "side": side,
                "price": b[leg + "_price"],
                "ref": a[leg + "_price"] - 0.001 * side,
                "model": b[leg + "_model"],
                "delay": (ts(b[leg + "_time"]) - ts(time)).total_seconds() * 1000,
            },
        )
        assert side == it["side"]
        it["qty"] += b.shares
for time, a in orders.items():
    stamp = ts(time).tz_convert("UTC") + pd.Timedelta(milliseconds=50)
    file = Path("data/XNAS.ITCH/SPY/mbp-10") / stamp.strftime("%Y%m%dT%H%M%S%fZ.csv")
    with file.open() as fp:
        book = next(csv.DictReader(fp))
    bid = float(book["bid_px_00"])
    ask = float(book["ask_px_00"])
    side = a["side"]
    touch = ask if side > 0 else bid
    size = sum(int(book[("ask" if side > 0 else "bid") + f"_sz_{i:02}"]) for i in range(10))
    a.update(
        spread=ask - bid,
        mid=side * ((ask + bid) / 2 - a["ref"]),
        walk=side * (a["price"] - touch),
        cost=side * (a["price"] - a["ref"]),
        book=size,
        replay=int(a["qty"] > size),
        clock=time[11:16],
        regime="High vol" if vix.at[a["day"]] > 25 else "Other",
    )
o = put("orders", list(orders.values()))


def cost(g):
    return dict(
        n=len(g),
        shares=g.qty.sum(),
        replay=g.replay.sum(),
        delay=g.delay.median(),
        p95=g.delay.quantile(0.95),
        worse=(g.cost > 0.001).mean(),
        dollars=((g.cost - 0.001) * g.qty).sum(),
        **{k: np.average(g[k], weights=g.qty) * 100 for k in ["spread", "mid", "walk", "cost"]},
    )


put(
    "execution",
    [
        dict(group=k, **cost(g))
        for k, g in [
            ("All", o),
            *o.groupby("clock"),
            *o.groupby("regime"),
            *o.groupby(
                np.where(
                    o.decision.isin(t.entry_decision[t.kind == "Reverse"]), "Reverse", "Single"
                )
            ),
        ]
    ],
)
bridge = ((o.cost - 0.001) * o.qty).sum()
sizing = ((t.per_share.to_numpy()) * (t.shares.to_numpy() - tl.shares.to_numpy())).sum()
assert np.isclose(bridge + sizing, t.net_pnl.sum() - tl.net_pnl.sum())
ending = t[t.reason == "close"]
cross = 0
for row in ending.itertuples():
    b = bars.loc[ts(row.exit_decision) - pd.Timedelta(minutes=1)]
    cross += (b.high - b.low) * row.shares
put(
    "bridge",
    [
        {
            "price": bridge,
            "size": sizing,
            "close_range": cross,
            "close_shares": ending.shares.sum(),
            "commission": t.commission.sum(),
            "slip": 0.002 * t.shares.sum(),
            "gross_raw": t.gross_pnl.sum() + 0.002 * t.shares.sum(),
        }
    ],
)
# Simulation and tests. Resample whole daily returns in consecutive circular ten-day blocks.
sim = []
contrasts = []
roll = []
tests = []
random = []
N = 10000
for key, y in [("bars", r), ("l2", depth_returns)]:
    frame = pd.DataFrame({"market": m, "strategy": y})
    contrasts.append(dict(model=key, **regression(frame, post), **scan_break(frame, N, 10, rng)))
    for j in [5, 21, 63, 252, 504]:
        g = np.expm1(np.log1p(y).rolling(j).sum()).dropna()
        roll.append(
            {
                "model": key,
                "n": j,
                "worst": g.min(),
                "end": g.idxmin(),
                "best": g.max(),
                "latest": g.iloc[-1],
                "positive": (g > 0).mean(),
            }
        )
    for p in ["all", "pre", "post", "later"]:
        a = cut(y, p)
        n = len(a)
        samples = []
        for _ in range(N // 100):
            starts = rng.integers(n, size=(100, (n + 9) // 10, 1))
            idx = ((starts + np.arange(10)) % n).reshape(100, -1)[:, :n]
            q = a.to_numpy()[idx]
            path = np.cumprod(q + 1, axis=1)
            dd = np.min(path / np.maximum(1, np.maximum.accumulate(path, axis=1)) - 1, axis=1)
            samples.append(
                np.column_stack(
                    [
                        path[:, -1] - 1,
                        path[:, -1] ** (252 / n) - 1,
                        np.sqrt(252) * q.mean(1) / q.std(1, ddof=1),
                        dd,
                    ]
                )
            )
        mat = np.vstack(samples)
        for vals, name in zip(mat.T, ["total", "cagr", "sharpe", "dd"], strict=False):
            sim.append(
                dict(
                    model=key,
                    period=p,
                    metric=name,
                    loss=(vals < 0).mean(),
                    **dict(
                        zip(
                            ["lo", "median", "hi"],
                            np.quantile(vals, [0.025, 0.5, 0.975]),
                            strict=False,
                        )
                    ),
                )
            )
    for j in range(252, len(y) + 1):
        mod = regression(frame.iloc[j - 252 : j])
        tests.append(dict(model=key, day=dt[j - 1], **mod))
for p in ["all", "pre", "post", "later"]:
    # Direction control flips all trades of a session together.
    x = cut(t, p)
    raw = (x.bp + 0.009 * x.shares / base.reindex(x.index) * 1e4).groupby(level=0).sum().values
    costs = raw.sum() - x.bp.sum()
    signs = (
        np.concatenate([rng.choice([-1.0, 1.0], size=(100, len(raw))) @ raw for _ in range(100)])
        - costs
    )
    timing = np.zeros(N)
    eligible = 0
    for idx in np.flatnonzero(t.index.isin(x.index)):
        c = matching[idx]
        eligible += len(c) > 1
        timing += rng.choice(c, size=N)
    for null, distribution in [("direction", signs), ("time", timing)]:
        random.append(
            {
                "period": p,
                "null": null,
                "n": len(x),
                "flexible": eligible,
                "observed": x.bp.mean(),
                "mean": distribution.mean() / len(x),
                "p": (1 + (distribution >= x.bp.sum() - 1e-7).sum()) / (N + 1),
                "upper": np.quantile(distribution, 0.975) / len(x),
            }
        )
random = pd.DataFrame(random)
random["holm"] = multipletests(random.p, method="holm")[1]
put("controls", random)
put("simulation", sim)
put("breaks", contrasts)
put("windows", roll)
put("rolling", tests)
print("Done")
