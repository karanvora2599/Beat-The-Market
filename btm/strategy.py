"""Decisions, execution and closed-trade accounting."""

from collections.abc import Callable
from dataclasses import dataclass
from math import floor

import pandas as pd

from .config import Config

VARIANTS = ("opposite", "band_vwap", "dynamic")


def target(row, previous: int, variant: str) -> int:
    if row.session_end:
        return 0
    if variant == "opposite":
        if row.price > row.upper:
            return 1
        if row.price < row.lower:
            return -1
        return previous
    if row.price > max(row.upper, row.vwap):
        return 1
    if row.price < min(row.lower, row.vwap):
        return -1
    return 0


def signals(points: pd.DataFrame) -> pd.DataFrame:
    plan = points.copy()
    for variant in VARIANTS:
        state = 0
        targets = []
        for row in points.itertuples():
            state = target(row, state, variant)
            targets.append(state)
        plan[variant] = targets
    return plan


def order_times(plan: pd.DataFrame) -> pd.DatetimeIndex:
    changed = plan[list(VARIANTS)].diff().fillna(plan[list(VARIANTS)]).ne(0).any(axis=1)
    return plan.index[changed & ~plan.session_end]


def leverage(vol: float, cfg: Config) -> float:
    return min(cfg.max_leverage, cfg.vol_target / vol) if vol > 0 else cfg.max_leverage


@dataclass(frozen=True)
class Fill:
    time: pd.Timestamp
    price: float
    model: str


BookFill = Callable[[pd.Timestamp, int], Fill]


def execute(row, delta: int, cfg: Config, book: BookFill | None) -> Fill:
    if book is not None and not row.session_end:
        return book(row.Index, delta)
    # Precommitted session liquidation uses the last regular print as a close proxy.
    ref = row.price if row.session_end else row.next_open
    slip = cfg.slippage_per_share * (1 if delta > 0 else -1)
    return Fill(row.Index, ref + slip, "close" if row.session_end else "next_open")


TRADE_FIELDS = [
    "variant",
    "day",
    "side",
    "shares",
    "entry_decision",
    "entry_time",
    "entry_price",
    "entry_model",
    "exit_decision",
    "exit_time",
    "exit_price",
    "exit_model",
    "reason",
    "gross_pnl",
    "commission",
    "net_pnl",
]


def backtest(plan: pd.DataFrame, cfg: Config, book: BookFill | None = None):
    """Run independent portfolios. Exposure is fixed in shares within each session."""
    history, trades = [], []
    for variant in VARIANTS:
        equity = cfg.initial_capital
        for day, group in plan.groupby("day", sort=True):
            first = group.iloc[0]
            multiplier = leverage(first.daily_vol, cfg) if variant == "dynamic" else 1.0
            size = floor(equity * multiplier / first.opening)
            start = equity
            position = 0
            entry = None
            entered = None
            count = 0
            fees = 0.0
            for row in group.itertuples():
                desired = getattr(row, variant) * size
                if desired == position:
                    continue
                # A reversal consumes both legs of displayed depth in a single order.
                fill = execute(row, desired - position, cfg, book)
                if position:
                    assert entry is not None and entered is not None
                    gross = position * (fill.price - entry.price)
                    cost = 2 * size * cfg.commission_per_share
                    reason = "close" if row.session_end else ("reverse" if desired else "stop")
                    trades.append(
                        [
                            variant,
                            day,
                            "long" if position > 0 else "short",
                            size,
                            entered,
                            entry.time,
                            entry.price,
                            entry.model,
                            row.Index,
                            fill.time,
                            fill.price,
                            fill.model,
                            reason,
                            gross,
                            cost,
                            gross - cost,
                        ]
                    )
                    count += 1
                    fees += cost
                    equity += gross - cost
                    if equity <= 0:
                        raise ValueError(f"{variant} exhausted capital at {row.Index}.")
                if desired:
                    entered, entry = row.Index, fill
                position = desired
            if position or not group.session_end.iloc[-1]:
                raise ValueError(f"Session did not finish flat on {day.date()}.")
            history.append(
                {
                    "variant": variant,
                    "day": day,
                    "equity": equity,
                    "return": equity / start - 1,
                    "net_pnl": equity - start,
                    "trades": count,
                    "commission": fees,
                    "leverage": multiplier,
                    "shares": size,
                }
            )
    closes = plan.loc[plan.session_end].set_index("day").price
    benchmark = cfg.initial_capital * closes / plan.opening.iloc[0]
    previous = cfg.initial_capital
    for day, value in benchmark.items():
        history.append(
            {
                "variant": "buy_hold",
                "day": day,
                "equity": value,
                "return": value / previous - 1,
                "net_pnl": value - previous,
                "trades": 0,
                "commission": 0,
                "leverage": 1,
                "shares": None,
            }
        )
        previous = value
    daily = pd.DataFrame(history)
    peaks = daily.groupby("variant").equity.cummax().clip(lower=cfg.initial_capital)
    daily["drawdown"] = daily.equity / peaks - 1
    return daily, pd.DataFrame(trades, columns=TRADE_FIELDS)
