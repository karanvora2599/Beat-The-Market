"""Audit files and a non-interactive performance report."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

LABELS = {
    "opposite": "Opposite band · 1×",
    "band_vwap": "Band + VWAP · 1×",
    "dynamic": "Band + VWAP · dynamic",
    "buy_hold": "Buy & hold",
}
COLORS = ["#957346", "#3683be", "#007963", "#667482"]


def summarize(daily, trades, capital):
    records = []
    for name, frame in daily.groupby("variant", sort=False):
        sample = trades[trades.variant == name]
        returns = frame["return"]
        final = frame.equity.iloc[-1]
        sigma = returns.std(ddof=1)
        records.append(
            {
                "variant": name,
                "sessions": len(frame),
                "final_equity": final,
                "total_return": final / capital - 1,
                "cagr": (final / capital) ** (252 / len(frame)) - 1,
                "annual_vol": sigma * np.sqrt(252),
                "sharpe": returns.mean() / sigma * np.sqrt(252) if sigma > 0 else np.nan,
                "max_drawdown": frame.drawdown.min(),
                "positive_days": (returns > 0).mean(),
                "trades": len(sample),
                "winning_trades": (sample.net_pnl > 0).mean(),
                "commission": frame.commission.sum(),
            }
        )
    return pd.DataFrame(records).set_index("variant")


def chart(daily, cfg, source, path):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig = Figure(figsize=(11, 6.8), layout="constrained")
    top, bottom = fig.subplots(2, sharex=True, height_ratios=[2, 1])
    fig.suptitle(
        f"{cfg.symbol}   /   Intraday momentum     •     {source}",
        fontsize=15,
        fontweight="bold",
        color="#152942",
    )
    for (name, group), color in zip(daily.groupby("variant", sort=False), COLORS, strict=False):
        style = {
            "color": color,
            "linewidth": 2.2 if name == "dynamic" else 1.35,
            "linestyle": "--" if name == "buy_hold" else "-",
            "label": LABELS[name],
        }
        x = [group.day.iloc[0] - pd.Timedelta(days=1), *group.day]
        top.plot(x, [cfg.initial_capital, *group.equity], **style)
        bottom.plot(x, [0, *group.drawdown], **style)
    top.set_ylabel("Closing equity (USD)")
    bottom.set_ylabel("Drawdown")
    top.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    bottom.yaxis.set_major_formatter(PercentFormatter(1))
    ticks = AutoDateLocator(minticks=3, maxticks=8)
    bottom.xaxis.set_major_locator(ticks)
    bottom.xaxis.set_major_formatter(ConciseDateFormatter(ticks))
    for ax in (top, bottom):
        ax.grid(axis="y", color="#dce5eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#425568")
        ax.margins(x=0.01)
    top.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4, frameon=False)
    fig.savefig(path, dpi=150)


def report(plan, daily, trades, cfg: Config, source: str, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize(daily, trades, cfg.initial_capital)
    for name, df in [
        ("summary", summary.reset_index()),
        ("daily", daily),
        ("trades", trades),
        ("signals", plan.reset_index()),
    ]:
        df.to_csv(directory / f"{name}.csv", index=False)
    config = {"source": source, **asdict(cfg)}
    (directory / "settings.json").write_text(
        json.dumps(config, default=str, indent=2), encoding="utf8"
    )
    chart(daily, cfg, source, directory / "performance.png")
    print(source)
    print(
        summary[["final_equity", "total_return", "sharpe", "max_drawdown", "trades"]].to_string(
            formatters={
                "final_equity": "${:,.2f}".format,
                "total_return": "{:.2%}".format,
                "max_drawdown": "{:.2%}".format,
                "sharpe": "{:.2f}".format,
            }
        )
    )
    print(f"Results in {directory}")
