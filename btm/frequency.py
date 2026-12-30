"""Minute-by-minute decisions from 10:00, with the original 30-minute control."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .decay import PERIODS, profile, regression, sample
from .market import regular_sessions, schedule
from .vendor import bar_requests, load_bars

INTERVALS = (1, 5, 10, 15, 30, 60)


def matrix_inputs(bars, days, cfg):
    # Full clock grid, padded at the right only for early closes.
    n = len(days)
    data = np.full((n, 390, 5), np.nan)
    lengths = np.empty(n, dtype=int)
    for i, (_, block) in enumerate(regular_sessions(bars, days, cfg.max_missing_minutes)):
        lengths[i] = len(block)
        data[i, : len(block)] = block.to_numpy()
    op, hi, lo, price, volume = np.moveaxis(data, -1, 0)
    opening = op[:, 0]
    closes = pd.Series(price[np.arange(n), lengths - 1], index=days.index)
    prev = closes.shift(1).to_numpy()
    vol = closes.pct_change(fill_method=None).rolling(cfg.lookback).std(ddof=1).shift(1)
    mult = np.minimum(cfg.max_leverage, cfg.vol_target / vol.replace(0, np.finfo(float).eps))
    vwap = np.nancumsum((hi + lo + price) * volume / 3, axis=1) / np.nancumsum(volume, axis=1)
    moves = pd.DataFrame(abs(price / opening[:, None] - 1))
    # A half day cannot supply an afternoon observation. Use the most recent
    # available observations of that exact local minute, always excluding today.
    sigma = moves.apply(lambda s: s.dropna().shift().rolling(cfg.lookback).mean().reindex(s.index))
    width = cfg.band_multiplier * sigma.to_numpy()
    upper = np.maximum(opening, prev)[:, None] * (1 + width)
    lower = np.minimum(opening, prev)[:, None] * (1 - width)
    state = np.select(
        [price > np.maximum(vwap, upper), price < np.minimum(vwap, lower)], [1.0, -1.0], 0.0
    )
    state[np.isnan(price)] = np.nan
    use = days.index.date >= cfg.start_date
    if np.isnan(width[use][np.isfinite(price[use])]).any():
        raise ValueError("Insufficient same-minute warmup.")
    return (
        days.index[use],
        op[use],
        state[use],
        closes.to_numpy()[use],
        lengths[use],
        mult.to_numpy()[use],
    )


def order_flows(op, state, closes, lengths, step, delay=0):
    """Signed share changes, including reversals. Clock offset zero is 09:30."""
    if step < 1 or delay < 0:
        raise ValueError("Invalid cadence or delay.")
    times = np.arange(30, op.shape[1] - delay, step)
    target = state[:, times - 1].copy()
    times = times + delay
    target[times[None, :] >= lengths[:, None]] = np.nan
    # A pending target waits for the next real print after a gap. With a
    # one-minute delay later decisions may supersede prior outstanding targets.
    fill = pd.DataFrame(op).bfill(axis=1).to_numpy()[:, times]
    target = np.where(np.isfinite(fill), target, np.nan)
    pos = pd.DataFrame(target).ffill(axis=1).fillna(0).to_numpy()
    delta = np.diff(pos, axis=1, prepend=0.0, append=0.0)
    px = np.column_stack([np.nan_to_num(fill), closes])
    return delta, px


def portfolio(op, delta, px, mult, cfg, extra_bp):
    gross = -(px * delta).sum(axis=1)
    qty = np.abs(delta).sum(axis=1)
    cost = qty * (cfg.slippage_per_share + cfg.commission_per_share)
    cost += np.sum(np.abs(delta) * px, axis=1) * extra_bp / 1e4
    equity = cfg.initial_capital
    returns = []
    for price, lev, pnl in zip(op[:, 0], mult, gross - cost, strict=True):
        net = np.floor(equity * lev / price) * pnl
        returns.append(net / equity)
        equity += net
        if equity <= 0:
            raise ValueError("Capital exhausted")
    return np.array(returns), qty / 2


def run(path, out):
    params = json.loads((path / "settings.json").read_text())
    params.pop("source")
    for k in ("start_date", "end_date"):
        params[k] = date.fromisoformat(params[k])
    cfg = Config(**params)
    days = schedule(cfg)
    bars = load_bars(bar_requests(days, cfg))
    dates, op, state, closes, lengths, mult = matrix_inputs(bars, days, cfg)
    daily = pd.read_csv(path / "daily.csv", parse_dates=["day"]).pivot(
        index="day", columns="variant", values="return"
    )
    if not daily.index.equals(dates):
        raise ValueError("Inconsistent calendar")
    records = []
    daily_results = {}
    for step in INTERVALS:
        for delay in (0, 1):
            delta, px = order_flows(op, state, closes, lengths, step, delay)
            for extra in (0, 0.5, 1):
                r, count = portfolio(op, delta, px, mult, cfg, extra)
                if step == 30 and delay == extra == 0:
                    np.testing.assert_allclose(r, daily.dynamic.to_numpy(), atol=1e-10, rtol=0)
                daily_results[f"min{step}_delay{delay}_bp{extra}"] = r
                paired = pd.DataFrame(
                    {"strategy": r, "market": daily.buy_hold, "roundtrips": count}, index=dates
                )
                for period in PERIODS:
                    df = sample(paired, period)
                    records.append(
                        dict(
                            minutes=step,
                            delay=delay,
                            extra_bp=extra,
                            period=period,
                            trades=int(df.roundtrips.sum()),
                            **profile(df),
                            **regression(df),
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "frequency.csv", index=False)
    pd.DataFrame(daily_results, index=dates).to_csv(out / "frequency_daily.csv", index_label="day")
    print("Validated daily control against the original 30-minute run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", type=Path, default=Path("results/SPY_2018-05-22_2026-12-30_bars"))
    parser.add_argument("--out", type=Path, default=Path("results/decay"))
    args = parser.parse_args()
    run(args.bars, args.out)
