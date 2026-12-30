"""Explicitly budgeted Databento retrieval and offline disk replay."""

import csv
import gzip
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .config import Config
from .market import NY, OHLCV, read_bars
from .strategy import Fill, order_times


@dataclass(frozen=True)
class Request:
    path: Path
    params: dict


def bar_requests(days, cfg: Config, root=Path("data")) -> list[Request]:
    requests = []
    for _, month in days.groupby(days.index.to_period("M")):
        start, end = month.open.iloc[0], month.close.iloc[-1]
        path = (
            root
            / cfg.databento_dataset
            / cfg.symbol
            / "bars"
            / f"{start:%Y%m%d}-{end:%Y%m%d}.csv.gz"
        )
        requests.append(
            Request(
                path,
                {
                    "dataset": cfg.databento_dataset,
                    "symbols": cfg.symbol,
                    "schema": "ohlcv-1m",
                    "start": start,
                    "end": end,
                },
            )
        )
    return requests


def depth_requests(plan, cfg: Config, root=Path("data")) -> dict[pd.Timestamp, Request]:
    result = {}
    for decision in order_times(plan):
        start = decision.tz_convert("UTC") + pd.Timedelta(milliseconds=cfg.latency_ms)
        name = f"{start:%Y%m%dT%H%M%S%f}Z.csv"
        path = root / cfg.databento_dataset / cfg.symbol / "mbp-10" / name
        result[decision] = Request(
            path,
            {
                "dataset": cfg.databento_dataset,
                "symbols": cfg.symbol,
                "schema": "mbp-10",
                "start": start,
                "end": start + pd.Timedelta(seconds=2),
                "limit": 1,
            },
        )
    return result


def load_bars(requests):
    for req in requests:
        if not req.path.exists():
            raise ValueError(f"Missing {req.path}. Download bars first.")
    return pd.concat([read_bars(req.path) for req in requests])


def save(req: Request, frame: pd.DataFrame):
    if frame.empty:
        raise ValueError(f"No {req.params['schema']} returned for {req.params['start']}.")
    if (
        frame.index.tz is None
        or frame.index.min() < req.params["start"]
        or frame.index.max() >= req.params["end"]
    ):
        raise ValueError("Databento timestamps outside request range.")
    if req.params["schema"] == "ohlcv-1m":
        if frame.index.has_duplicates:
            raise ValueError("Expected one bar per minute. Select a single venue.")
        frame = frame[OHLCV].rename_axis("ts_event")
    else:
        frame = frame.rename_axis("ts_recv")
    req.path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=req.path.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        frame.to_csv(path, compression="gzip" if req.path.suffix == ".gz" else None)
        path.replace(req.path)
    finally:
        path.unlink(missing_ok=True)


def retrieve(requests, budget: float | None, client=None):
    """None means quote only. Never request records before checking the full estimate."""
    if budget is not None and (not math.isfinite(budget) or budget < 0):
        raise ValueError("--max-cost must be a finite nonnegative USD amount.")
    pending = [req for req in requests if not req.path.exists()]
    print(f"{len(pending)} uncached requests, {len(requests) - len(pending)} cached.")
    if not pending:
        return
    if client is None:
        key = os.environ.get("DATABENTO_API_KEY", "").strip()
        if not key:
            raise ValueError("Set DATABENTO_API_KEY in .env before requesting historical data.")
        import databento as db

        client = db.Historical(key)
    estimates = [client.metadata.get_cost(**req.params) for req in pending]
    if any(not math.isfinite(cost) or cost < 0 for cost in estimates):
        raise ValueError("Invalid cost estimate. No download started.")
    total = math.fsum(estimates)
    print(f"Estimated Databento cost: ${total:.8f} USD")
    if budget is None:
        return
    if total > budget:
        raise ValueError("Estimate exceeds --max-cost. No download started.")
    for i, req in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {req.path}")
        save(req, client.timeseries.get_range(**req.params).to_df(map_symbols=False))


class InsufficientDepth(ValueError):
    pass


def sweep_updates(rows, delta: int, start, end) -> Fill:
    """Walk the initial book, then only size increases at each visible price."""
    side = "ask" if delta > 0 else "bid"
    remaining = abs(delta)
    value = 0.0
    last_seen = {}
    previous_time = start
    for number, row in enumerate(rows):
        stamp = pd.Timestamp(row["ts_recv"])
        if not previous_time <= stamp < end:
            raise ValueError("Book out of order or outside execution window.")
        previous_time = stamp
        if not 0 < float(row["bid_px_00"]) <= float(row["ask_px_00"]) < math.inf:
            raise ValueError("Invalid top of book.")
        visible = {}
        previous = None
        for level in range(10):
            price = float(row[f"{side}_px_{level:02}"] or "nan")
            qty = int(row[f"{side}_sz_{level:02}"] or 0)
            if not (0 < price < math.inf and qty > 0):
                break
            if previous is not None and (price - previous) * delta <= 0:
                raise ValueError("Unordered depth levels.")
            previous = price
            visible[price] = qty
            taken = min(remaining, max(0, qty - last_seen.get(price, 0)))
            value += taken * price
            remaining -= taken
            if not remaining:
                model = "mbp-10" if number == 0 else "mbp-10-replay"
                return Fill(stamp.tz_convert(NY), value / abs(delta), model)
        # A level outside the book might still exist. Retain its last size until
        # it is visible again. A missing level inside the book has gone to zero.
        if previous is not None:
            for price in list(last_seen):
                if (price - previous) * delta <= 0 and price not in visible:
                    del last_seen[price]
        last_seen.update(visible)
    raise InsufficientDepth(
        f"Insufficient MBP-10 depth for {abs(delta)} shares ({remaining} unfilled)."
    )


class Books:
    def __init__(self, requests, replay=False, fetch=False):
        self.requests = requests
        self.replay = replay
        self.fetch = fetch
        self.rows = {}

    def __call__(self, decision, delta):
        req = self.requests[decision]
        if not req.path.exists():
            raise ValueError(f"Missing {req.path}. Run download --l2 first.")
        if decision not in self.rows:
            with req.path.open(newline="") as stream:
                self.rows[decision] = next(csv.DictReader(stream))
        row = self.rows[decision]
        start, end = req.params["start"], req.params["end"]
        try:
            try:
                return sweep_updates([row], delta, start, end)
            except InsufficientDepth:
                if not self.replay:
                    raise
            path = req.path.parent.parent / "updates" / (req.path.name + ".gz")
            if self.fetch and not path.exists():
                params = {k: v for k, v in req.params.items() if k != "limit"}
                retrieve([Request(path, params)], 0)
            if not path.exists():
                raise ValueError("Run download --l2 --replay --max-cost 0 for extra depth.")
            with gzip.open(path, "rt", newline="") as stream:
                return sweep_updates(csv.DictReader(stream), delta, start, end)
        except ValueError as exc:
            raise ValueError(f"{decision}: {exc}") from exc
