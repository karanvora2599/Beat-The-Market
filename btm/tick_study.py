"""Event-time quote study around the original dynamic entries, independent of exits."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .decay import PERIODS, sample, simultaneous_means
from .market import schedule
from .vendor import Request, save

HORIZONS = (100, 250, 500, 1000, 2000)
COLUMNS = ["bid_px_00", "ask_px_00"]


def windows(trades, cfg):
    if cfg.latency_ms != 50:
        raise ValueError("Quote study requires the original 50 ms latency.")
    root = Path("data") / cfg.databento_dataset / cfg.symbol
    for decision in pd.to_datetime(trades.entry_decision, utc=True, format="ISO8601"):
        start = decision + pd.Timedelta(milliseconds=50)
        name = f"{start:%Y%m%dT%H%M%S%f}Z.csv.gz"
        path = root / "updates" / name
        if not path.exists():
            path = root / "quote_windows" / name
        yield Request(
            path,
            {
                "start": start,
                "end": start + pd.Timedelta(seconds=2),
                "dataset": cfg.databento_dataset,
                "symbols": cfg.symbol,
                "schema": "mbp-10",
            },
        )


def fetch(requests, cfg, workers):
    import databento as db

    pending = [r for r in requests if not r.path.exists()]
    if not pending:
        return
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise ValueError("Set DATABENTO_API_KEY in .env.")
    # Only download on a zero estimate for the entire enclosing range, even
    # though the actual sparse requests are far smaller than that range.
    quote = db.Historical(key).metadata.get_cost(
        dataset=cfg.databento_dataset,
        symbols=cfg.symbol,
        schema="mbp-10",
        start=min(r.params["start"] for r in pending),
        end=max(r.params["end"] for r in pending),
    )
    print("Full enclosing quote USD", quote, "| uncached requests", len(pending), flush=True)
    if quote != 0:
        raise ValueError("A zero estimate is required for the quote study.")

    def task(r):
        for attempt in range(3):
            try:
                store = db.Historical(key).timeseries.get_range(**r.params)
                df = store.to_df(map_symbols=False)
                if df.empty:
                    return False
                save(r, df[COLUMNS])
                return True
            except (db.BentoError, OSError, ValueError):
                if attempt == 2:
                    return False
                time.sleep(3 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(task, r): r for r in pending}
        for i, job in enumerate(as_completed(jobs), 1):
            if not job.result():
                print("Failed", jobs[job].path, flush=True)
            if i % 50 == 0 or i == len(pending):
                print(i, "of", len(pending), flush=True)


def micro_moves(df, decision, side, commission):
    """First book after latency, then the last observable book at each cutoff."""
    df = df.sort_index(kind="stable")
    stamps = (df.index - decision).total_seconds().to_numpy() * 1000
    if not len(stamps) or stamps[0] < 50 - 1e-6:
        raise ValueError("Bad window start")
    bid, ask = df.bid_px_00.to_numpy(), df.ask_px_00.to_numpy()
    mid = (ask + bid) * 0.5
    valid = (bid > 0) & (ask >= bid) & np.isfinite(ask)
    entry = ask[0] if side == 1 else bid[0]
    mid_moves, net = {}, {}
    for h in HORIZONS:
        j = stamps.searchsorted(h + 1e-7, side="right") - 1
        if j < 0 or not (valid[0] and valid[j]):
            mid_moves[h] = net[h] = np.nan
            continue
        exit_px = bid[j] if side == 1 else ask[j]
        mid_moves[h] = side * (mid[j] - mid[0]) / mid[0] * 1e4
        net[h] = (side * (exit_px - entry) - 2 * commission) / entry * 1e4
    return mid_moves, net, len(df), stamps[0]


def study(trades, requests, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for trade, req in zip(trades.itertuples(), requests, strict=True):
        df = pd.read_csv(req.path, usecols=["ts_recv", *COLUMNS])
        df.index = pd.to_datetime(df.ts_recv, format="ISO8601", utc=True)
        rows.append(
            micro_moves(
                df,
                pd.Timestamp(trade.entry_decision),
                1 if trade.side == "long" else -1,
                cfg.commission_per_share,
            )
        )
    print("Book events:", sum(r[2] for r in rows))
    pd.DataFrame(
        {"day": trades.index, "updates": [r[2] for r in rows], "first_ms": [r[3] for r in rows]}
    ).to_csv(out / "quote_coverage.csv", index=False)
    all_days = schedule(cfg).index
    days = all_days[all_days.date >= cfg.start_date]
    rng = np.random.default_rng(828)
    stats = []
    changes = []
    for i, name in enumerate(["mid", "one_share_net"]):
        outcomes = pd.DataFrame([r[i] for r in rows], index=trades.index)
        for period in PERIODS:
            calendar = sample(pd.DataFrame(index=days), period).index
            frame = simultaneous_means(sample(outcomes, period), calendar, 10000, rng)
            frame = frame.rename(columns={"minutes": "milliseconds"})
            frame["period"], frame["model"] = period, name
            stats.append(frame)
        diff = simultaneous_means(
            outcomes, days, 10000, np.random.default_rng(5300 + i), change=True
        )
        diff["model"] = name
        changes.append(diff.rename(columns={"minutes": "milliseconds"}))
    pd.concat(stats).to_csv(out / "ticks.csv", index=False)
    pd.concat(changes).to_csv(out / "tick_changes.csv", index=False)


def main():
    import json
    from datetime import date

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch-zero-cost", action="store_true")
    cli.add_argument("--workers", type=int, default=8, choices=range(1, 41))
    cli.add_argument("--l2", type=Path, default=Path("results/SPY_2018-05-22_2026-12-30_l2_replay"))
    cli.add_argument("--out", type=Path, default=Path("results/decay"))
    args = cli.parse_args()
    params = json.loads((args.l2 / "settings.json").read_text())
    params.pop("source")
    for k in ("start_date", "end_date"):
        params[k] = date.fromisoformat(params[k])
    cfg = Config(**params)
    df = pd.read_csv(args.l2 / "trades.csv", parse_dates=["day"]).set_index("day")
    trades = df.loc[df.variant == "dynamic"]
    requests = list(windows(trades, cfg))
    if args.fetch_zero_cost:
        from dotenv import load_dotenv

        load_dotenv(".env")
        fetch(requests, cfg, args.workers)
    if any(not r.path.exists() for r in requests):
        raise ValueError("Incomplete coverage. Retry with --fetch-zero-cost to resume.")
    study(trades, requests, cfg, args.out)


if __name__ == "__main__":
    main()
