"""Calendar, validation, minute bars and point-in-time strategy inputs."""

from datetime import timedelta

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from .config import Config

NY = "America/New_York"
MINUTE = pd.Timedelta(minutes=1)
OHLCV = ["open", "high", "low", "close", "volume"]


def schedule(cfg: Config) -> pd.DataFrame:
    # Include enough full sessions to warm up even the afternoon slots after half days.
    start = cfg.start_date - timedelta(days=2 * cfg.lookback + 35)
    cal = xcals.get_calendar("XNYS", start=start, end=cfg.end_date)
    days = cal.schedule.loc[: str(cfg.end_date - timedelta(days=1)), ["open", "close"]]
    before = days.index.date < cfg.start_date
    full = days[before & ((days.close - days.open) == 390 * MINUTE)]
    if before.all():
        raise ValueError("No trading sessions in the requested interval.")
    if len(full) < cfg.lookback + 1:
        raise ValueError("Insufficient calendar history for warm-up.")
    return days.loc[full.index[-cfg.lookback - 1] :].copy()


def read_bars(path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["ts_event", *OHLCV], dtype={"ts_event": "string"})
    if not df.ts_event.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
        raise ValueError("ts_event must be ISO timestamps with UTC offsets.")
    df["ts_event"] = pd.to_datetime(df.ts_event, utc=True, format="ISO8601").dt.as_unit("ns")
    return df.set_index("ts_event")


def regular_sessions(bars: pd.DataFrame, days: pd.DataFrame, max_missing: int = 0):
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("Expected timezone-aware minute starts.")
    bars = bars[OHLCV].sort_index()
    if (
        bars.index.has_duplicates
        or bars.index.hasnans
        or not bars.index.floor("min").equals(bars.index)
    ):
        raise ValueError(
            "Duplicate, missing or unaligned minute timestamps. Use one symbol and venue."
        )
    bars = bars.astype(float)
    for day, row in days.iterrows():
        block = bars.loc[row.open : row.close - MINUTE]
        expected = int((row.close - row.open) / MINUTE)
        if (
            expected - len(block) > max_missing
            or block.empty
            or block.index[0] != row.open
            or block.index[-1] != row.close - MINUTE
        ):
            missing = pd.date_range(row.open, periods=expected, freq="min").difference(block.index)
            raise ValueError(
                f"{day.date()}: missing {len(missing)} regular minutes, first {missing[0]}. "
                "Use complete one-minute data including warm-up."
            )
        if (
            not np.isfinite(block.values).all()
            or (block.low <= 0).any()
            or (block.volume <= 0).any()
            or (block.high < block[["open", "close"]].max(axis=1)).any()
            or (block.low > block[["open", "close"]].min(axis=1)).any()
        ):
            raise ValueError(f"Invalid regular-session OHLCV on {day.date()}.")
        if len(block) < expected:
            block = block.reindex(pd.date_range(row.open, periods=expected, freq="min"))
        yield day, block


def features(bars: pd.DataFrame, days: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Each row contains one completed half-hour and the following execution reference."""
    chunks = []
    closes = {}
    for day, block in regular_sessions(bars, days, cfg.max_missing_minutes):
        opening = block.open.iloc[0]
        closes[day] = block.close.iloc[-1]
        typical = (block.high + block.low + block.close) / 3
        vwap = (typical * block.volume).cumsum() / block.volume.cumsum()
        frame = (
            pd.DataFrame(
                {
                    "day": day,
                    "opening": opening,
                    "price": block.close,
                    "missing_minutes": block.close.isna().cumsum(),
                    "vwap": vwap,
                    "next_open": block.open.shift(-1),
                    "move": (block.close / opening - 1).abs(),
                }
            )
            .iloc[29::30]
            .copy()
        )
        # Missing signal minute: keep the position, omit that slot from its history.
        # A valid signal without an execution reference is never silently skipped.
        frame = frame.dropna(subset=["price"])
        if frame.next_open.iloc[:-1].isna().any():
            raise ValueError(f"Missing execution minute on {day.date()}.")
        frame.index = (frame.index + MINUTE).tz_convert(NY)
        frame.index.name = "decision"
        chunks.append(frame)

    points = pd.concat(chunks)
    daily = pd.Series(closes)
    prior = points.day.map(daily.shift(1))
    vol = daily.pct_change(fill_method=None).rolling(cfg.lookback).std(ddof=1).shift(1)
    points["daily_vol"] = points.day.map(vol)
    # Group by local wall time, so DST and half sessions cannot shift the bands.
    points["sigma"] = points.groupby(points.index.time)["move"].transform(
        lambda s: s.shift(1).rolling(cfg.lookback).mean()
    )
    width = cfg.band_multiplier * points.sigma
    points["upper"] = np.maximum(points.opening, prior) * (1 + width)
    points["lower"] = np.minimum(points.opening, prior) * (1 - width)
    points["session_end"] = points.next_open.isna()
    result = points.loc[points.day.dt.date >= cfg.start_date].copy()
    if result.empty or result[["sigma", "daily_vol", "upper", "lower"]].isna().any().any():
        raise ValueError("Missing signal history. Include all warm-up sessions.")
    return result


def synthetic(days: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, artificial minute data for an offline smoke test."""
    rng = np.random.default_rng(731)
    frames = []
    last = 450.0
    for row in days.itertuples():
        times = pd.date_range(row.open, row.close, freq="min", inclusive="left")
        first = last * np.exp(rng.normal(0, 0.004))
        changes = rng.normal(rng.normal(0, 0.000018), 0.00045, len(times))
        close = first * np.exp(changes.cumsum())
        opening = np.r_[first, close[:-1]]
        frames.append(
            pd.DataFrame(
                {
                    "open": opening,
                    "high": np.maximum(opening, close) + 0.02,
                    "low": np.minimum(opening, close) - 0.02,
                    "close": close,
                    "volume": rng.integers(1_000, 110_000, len(times)),
                },
                index=times,
            )
        )
        last = close[-1]
    return pd.concat(frames).rename_axis("ts_event")
