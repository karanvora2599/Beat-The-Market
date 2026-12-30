"""Offline durability tests for the paper's default SPY experiment.

Run after the historical bar and L2 replays. All statistical inputs are drawn
from the same dates. No signal thresholds are fitted to these results.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from .config import Config
from .market import schedule
from .vendor import bar_requests, load_bars

PUBLICATION = "2024-05-13"  # first session after the May 10 first version
RECENT = "2025-01-01"
HORIZONS = (1, 5, 15, 30, 60, 90, 120, 180, 240)
PERIODS = ("all", "early", "post", "recent")


def sample(frame, period):
    dates = frame.index
    if period == "early":
        return frame[dates < PUBLICATION]
    if period == "post":
        return frame[dates >= PUBLICATION]
    if period == "recent":
        return frame[dates >= RECENT]
    if period == "all":
        return frame
    raise ValueError(period)


def growth(returns):
    return np.expm1(np.log1p(returns).sum())


def regression(frame, split=None, lag=10):
    """Annualized arithmetic SPY-intercept or change in it, with changing beta."""
    market = frame.market.to_numpy()
    x = np.column_stack([np.ones(len(frame)), market])
    if split is not None:
        after = (frame.index >= split).astype(float)
        x = np.column_stack([x, after, after * market])
    fit = OLS(frame.strategy.to_numpy(), x).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True}, use_t=False
    )
    idx = -2
    lo, hi = fit.conf_int()[idx] * 252
    return {
        "alpha": fit.params[idx] * 252,
        "low": lo,
        "high": hi,
        "p": fit.pvalues[idx],
        "beta": fit.params[-1],
        "lag": lag,
    }


def profile(frame):
    r = frame.strategy
    equity = (1 + r).cumprod()
    return {
        "n": len(r),
        "total": growth(r),
        "cagr": equity.iloc[-1] ** (252 / len(r)) - 1,
        "market": growth(frame.market),
        "sharpe": np.sqrt(252) * r.mean() / r.std(),
        "drawdown": (equity / equity.cummax().clip(lower=1) - 1).min(),
        "daily_bp": r.mean() * 1e4,
    }


def rolling_windows(frame):
    """Overlapping trailing windows are descriptive, never used as independent trials."""
    rows = []
    series = {}
    for w in (21, 63, 126, 252, 504):
        group = frame.rolling(w)
        r = group.strategy
        beta = r.cov(frame.market) / group.market.var()
        alpha = (r.mean() - beta * group.market.mean()) * 252
        total = np.expm1(np.log1p(frame.strategy).rolling(w).sum().dropna())
        series[f"return_{w}"] = total
        series[f"alpha_{w}"] = alpha
        nonpositive = total <= 0
        runs = nonpositive.groupby((~nonpositive).cumsum()).sum()
        rows.append(
            {
                "sessions": w,
                "windows": len(total),
                "positive": (total > 0).mean(),
                "median": total.median(),
                "worst": total.min(),
                "best": total.max(),
                "latest": total.iloc[-1],
                "latest_alpha": alpha.iloc[-1],
                "longest_underwater_run": runs.max(),
                "last_positive": total[total > 0].last_valid_index(),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(series)


def scan_break(frame, reps, block, rng, trim=252):
    """Two-sided maximum CUSUM over admissible dates, circular-block null.

    Use residuals of the no-break SPY regression. Under a stable, stationary
    residual process, centered block resampling approximates the distribution
    of the maximum over the entire search, not the selected date alone.
    """
    x = np.column_stack([np.ones(len(frame)), frame.market])
    residual = OLS(frame.strategy.to_numpy(), x).fit().resid
    n = len(residual)
    if n <= 2 * trim:
        raise ValueError("Too few sessions to scan.")

    def stat(y):
        return np.abs(
            np.cumsum(y - y.mean(axis=-1, keepdims=True), axis=-1)[..., trim - 1 : n - trim]
        )

    curve = stat(residual)
    peak = curve.max()
    count = 0
    for i in range(0, reps, 128):
        k = min(reps - i, 128)
        start = rng.integers(n, size=(k, (n + block - 1) // block))
        idx = (start[:, :, None] + np.arange(block)) % n
        z = residual[idx.reshape(k, -1)[:, :n]]
        count += int((stat(z).max(axis=1) >= peak).sum())
    return {
        "block": block,
        "first_session_after": frame.index[trim + curve.argmax()],
        "search_p": (1 + count) / (1 + reps),
        "reps": reps,
    }


def markouts(trades, bars, days, cfg):
    """Signed, unlevered forward price moves. Ignore intervening stops.

    A fixed horizon is measured from the entry decision to the last trade in
    the completed minute ending at the horizon. Never cross a session boundary.
    """
    times = pd.DatetimeIndex(pd.to_datetime(trades.entry_decision, format="ISO8601", utc=True))
    close = days.loc[trades.index, "close"].array
    initial = bars.open.reindex(times).to_numpy()
    direction = np.where(trades.side == "long", 1.0, -1.0)
    entry = trades.entry_price.to_numpy()
    fees = 2 * cfg.commission_per_share + cfg.slippage_per_share
    if not np.isfinite(initial).all():
        raise ValueError("Missing reference opens for entries")
    raw, net = {}, {}
    for h in HORIZONS:
        end = times + pd.Timedelta(minutes=h)
        mark = bars.close.reindex(end - pd.Timedelta(minutes=1)).to_numpy(dtype=float, copy=True)
        mark[end > close] = np.nan
        raw[h] = direction * (mark - initial) / initial * 1e4
        net[h] = (direction * (mark - entry) - fees) / entry * 1e4
    return pd.DataFrame(raw, index=trades.index), pd.DataFrame(net, index=trades.index)


def block_sums(x, length):
    """All possible sums of circular, consecutive blocks."""
    array = np.concatenate([x, x[: length - 1]], axis=0)
    cs = np.vstack([np.zeros((1, x.shape[1])), array.cumsum(axis=0)])
    return cs[length:] - cs[:-length]


def _event_resamples(outcomes, calendar, reps, rng, block):
    """Studentize by bootstrap SD and use max absolute deviation across horizons.

    Re-sample trading days including zero-entry days, keeping all same-day
    entries and overlapping event returns together. This estimates the mean
    per entry, not the equally weighted mean of the days with a signal.
    """
    grouped = outcomes.groupby(level=0)
    totals = grouped.sum().reindex(calendar, fill_value=0).to_numpy()
    counts = grouped.count().reindex(calendar, fill_value=0).to_numpy()
    n, m = totals.shape
    a = np.column_stack([totals, counts])
    full = block_sums(a, block)
    q, r = divmod(n, block)
    tail = block_sums(a, r) if r else None
    samples = []
    for i in range(0, reps, 128):
        k = min(128, reps - i)
        sums = full[rng.integers(n, size=(k, q))].sum(axis=1)
        if r:
            sums += tail[rng.integers(n, size=k)]
        samples.append(sums[:, :m] / sums[:, m:])
    means = totals.sum(axis=0) / counts.sum(axis=0)
    return means, np.vstack(samples), counts.sum(axis=0)


def simultaneous_means(outcomes, calendar, reps, rng, block=10, *, change=False):
    """Max-standardized bands on entry means or post-minus-early differences."""
    if change:
        early, left, n1 = _event_resamples(
            sample(outcomes, "early"), calendar[calendar < PUBLICATION], reps, rng, block
        )
        post, right, n2 = _event_resamples(
            sample(outcomes, "post"), calendar[calendar >= PUBLICATION], reps, rng, block
        )
        means, trials, counts = post - early, right - left, n1 + n2
    else:
        means, trials, counts = _event_resamples(outcomes, calendar, reps, rng, block)
    se = trials.std(axis=0, ddof=1)
    scale = np.where(se > 1e-10, se, 1)
    critical = np.quantile(np.max(np.abs((trials - means) / scale), axis=1), 0.95)
    return pd.DataFrame(
        {
            "minutes": outcomes.columns,
            "entries": counts,
            "mean_bp": means,
            "lo_bp": means - critical * se,
            "hi_bp": means + critical * se,
        }
    )


def persistence(frame):
    """Use only trailing history to classify non-overlapping next quarters."""
    values = []
    for i in range(252, len(frame) - 62, 63):
        train = frame.iloc[i - 252 : i]
        test = frame.iloc[i : i + 63]
        values.append(
            {
                "first": test.index[0],
                "last": test.index[-1],
                "trailing": growth(train.strategy),
                "forward": growth(test.strategy),
                "forward_market": growth(test.market),
            }
        )
    return pd.DataFrame(values)


def analyze(path, bar_path, out, reps=10000):
    out.mkdir(exist_ok=True, parents=True)
    params = json.loads((path / "settings.json").read_text())
    if "MBP-10" not in params.pop("source"):
        raise ValueError("Use the L2 replay report as input")
    ref = json.loads((bar_path / "settings.json").read_text())
    ref.pop("source")
    if params != ref:
        raise ValueError("The bar and L2 runs must use matching settings.")
    for k in ("start_date", "end_date"):
        params[k] = date.fromisoformat(params[k])
    cfg = Config(**params)
    days = schedule(cfg)

    def daily(folder):
        data = pd.read_csv(folder / "daily.csv", parse_dates=["day"])
        return data.pivot(index="day", columns="variant", values="return")

    returns = daily(path)
    baseline = daily(bar_path)
    expected = days.index[days.index.date >= cfg.start_date]
    for data in (returns, baseline):
        if not data.index.equals(expected) or data.isna().any().any():
            raise ValueError("Mismatched sessions or missing returns.")
    np.testing.assert_allclose(returns.buy_hold, baseline.buy_hold)
    frame = returns[["dynamic", "buy_hold"]].rename(
        columns={"dynamic": "strategy", "buy_hold": "market"}
    )

    def save(name, data):
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)

    records = []
    for model, data in (("L2", returns), ("bars", baseline)):
        for variant in ["dynamic", "band_vwap", "opposite"]:
            f = frame.assign(strategy=data[variant])
            for period in PERIODS:
                selected = sample(f, period)
                records.append(
                    dict(
                        model=model,
                        variant=variant,
                        period=period,
                        **profile(selected),
                        **regression(selected),
                    )
                )
    save("periods", records)
    post = sample(frame, "post")
    save(
        "since_publication",
        [
            {"last": post.index[n - 1], **profile(post.iloc[:n])}
            for n in sorted({21, 63, 126, 252, 504, len(post)})
            if n <= len(post)
        ],
    )
    signals = pd.read_csv(path / "signals.csv", parse_dates=["day"])
    sigma = signals.groupby("day").daily_vol.first().reindex(frame.index)
    if sigma.isna().any():
        raise ValueError("Missing ex ante risk estimates.")
    regime = pd.cut(
        sigma,
        [-np.inf, 0.005, 0.01, 0.02, np.inf],
        labels=["up_to_0.5pct", "0.5_to_1pct", "1_to_2pct", "above_2pct"],
    )
    buckets = []
    for period in ("early", "post"):
        for label, group in sample(frame, period).groupby(regime, observed=True):
            buckets.append(
                {
                    "period": period,
                    "prior_vol": label,
                    "n": len(group),
                    "daily_bp": group.strategy.mean() * 1e4,
                }
            )
    save("risk_buckets", buckets)
    save(
        "changes",
        [
            dict(split=cut, **regression(frame, cut, lag))
            for cut in (PUBLICATION, RECENT)
            for lag in (5, 10, 21, 63)
        ],
    )
    summary, curves = rolling_windows(frame)
    save("windows", summary)
    save("rolling", curves.reset_index())
    save("forward_quarters", persistence(frame))
    rng = np.random.default_rng(7301)
    save("break_scan", [scan_break(frame, reps, b, rng) for b in (5, 10, 21, 63)])
    trades = pd.read_csv(path / "trades.csv", parse_dates=["day"]).set_index("day")
    trades = trades.loc[trades.variant == "dynamic"]
    bars = load_bars(bar_requests(days, cfg))
    raw, net = markouts(trades, bars, days, cfg)
    events = []
    for period in PERIODS:
        calendar = sample(frame, period).index
        for model, table in (("signal", raw), ("cost_proxy", net)):
            a = sample(table, period)
            same = a.loc[:, :120].dropna()
            for cohort, obs in (("eligible", a), ("matched", same)):
                stats = simultaneous_means(obs, calendar, reps, rng)
                stats["period"], stats["model"], stats["cohort"] = period, model, cohort
                events.append(stats)
    save("momentum", pd.concat(events))
    changes = []
    for model, table in (("signal", raw), ("cost_proxy", net)):
        test = simultaneous_means(table.loc[:, :120].dropna(), frame.index, reps, rng, change=True)
        test["model"] = model
        changes.append(test)
    save("momentum_changes", pd.concat(changes))
    stress = []
    for period in PERIODS:
        f = sample(frame, period)
        for k in (0, 1, 5, 10):
            r = f.strategy.copy()
            r.loc[r.nlargest(k).index] = 0
            stress.append(
                {
                    "period": period,
                    "removed": k,
                    "total": growth(r),
                    "sharpe": np.sqrt(252) * r.mean() / r.std(),
                }
            )
    save("concentration", stress)
    plot(curves, pd.concat(events), post, out)
    print(out)


def plot(curves, events, post, out):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9, 3.8), layout="constrained")
    ax = fig.subplots()
    for column, label, color in [
        ("strategy", "Dynamic L2", "#006B64"),
        ("market", "SPY price", "#3265AB"),
    ]:
        y = np.r_[0, (1 + post[column]).cumprod().to_numpy() - 1]
        ax.plot(np.arange(len(y)), y, lw=1.6, label=label, color=color)
    ax.set_xticks([0, 63, 126, 252, 378, 504, 630])
    ax.set_xlabel("Trading sessions since May 10, 2024")
    ax.set_ylabel("Cumulative return")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.axhline(0, color="#586775", lw=1)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(out / "post.png", dpi=180)
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.plot(curves.index, curves.alpha_252, color="#006B64", lw=1.7, label="252 sessions")
    ax.plot(curves.index, curves.alpha_504, color="#3265AB", lw=1.7, label="504 sessions")
    ax.axvline(
        pd.Timestamp(PUBLICATION), ls="--", color="#82571A", label="After first paper version"
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Annualized SPY alpha")
    ax.axhline(0, color="#586775", lw=1)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[:].set_visible(False)
    fig.savefig(out / "rolling_alpha.png", dpi=180)
    fig = Figure(figsize=(9, 4.1), layout="constrained")
    ax = fig.subplots()
    for period, label, c in [
        ("early", "Before May 13, 2024", "#006B64"),
        ("post", "From May 13, 2024", "#A45327"),
    ]:
        sub = events[
            (events.period == period) & (events.model == "signal") & (events.cohort == "matched")
        ]
        ax.plot(sub.minutes, sub.mean_bp, marker="o", label=label, color=c)
        ax.fill_between(sub.minutes, sub.lo_bp, sub.hi_bp, color=c, alpha=0.12)
    ax.axhline(0, color="#586775", lw=1)
    ax.set_xticks([1, 5, 15, 30, 60, 90, 120])
    ax.set_xlabel("Minutes from entry decision")
    ax.set_ylabel("Mean signed move (bp)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(out / "momentum.png", dpi=180)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    base = "results/SPY_2018-05-22_2026-12-30_"
    cli.add_argument("--l2", type=Path, default=Path(base + "l2_replay"))
    cli.add_argument("--bars", type=Path, default=Path(base + "bars"))
    cli.add_argument("--out", type=Path, default=Path("results/decay"))
    args = cli.parse_args()
    analyze(args.l2, args.bars, args.out)


if __name__ == "__main__":
    main()
