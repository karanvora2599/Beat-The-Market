"""Command line interface for historical research. No order submission."""

import argparse
import os
from datetime import date
from pathlib import Path

from .config import Config
from .market import features, read_bars, schedule, synthetic
from .report import report
from .strategy import backtest, signals
from .vendor import Books, bar_requests, depth_requests, load_bars, retrieve


def parser():
    cli = argparse.ArgumentParser(prog="btm", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, description in [
        ("demo", "Run a deterministic offline example with synthetic prices."),
        ("estimate", "Quote uncached Databento requests without buying records."),
        ("download", "Check the estimate, then download and cache historical data."),
        ("run", "Backtest offline from cached bars or a local CSV."),
    ]:
        cmd = commands.add_parser(name, help=description)
        if name != "demo":
            cmd.add_argument(
                "--l2", action="store_true", help="Use MBP-10 at order times. Requires cached bars."
            )
        if name == "download":
            cmd.add_argument(
                "--max-cost", type=float, required=True, help="Maximum allowed estimate in USD."
            )
        if name in ("run", "download"):
            cmd.add_argument(
                "--replay",
                action="store_true",
                help="Use subsequent L2 updates for orders exceeding the initial depth.",
            )
        if name in ("demo", "run"):
            cmd.add_argument(
                "--out", type=Path, help="Output folder. Existing reports here are replaced."
            )
        if name == "run":
            cmd.add_argument(
                "--csv", type=Path, help="Local minute bars with warm-up instead of cache."
            )
    return cli


def run(args):
    demo = args.command == "demo"
    cfg = Config(end_date=date(2024, 7, 1)) if demo else Config.load()
    days = schedule(cfg)
    requests = bar_requests(days, cfg)
    if not demo:
        print(
            f"{cfg.symbol} | {cfg.start_date} to {cfg.end_date} (exclusive) | "
            f"warm-up starts {days.index[0].date()}"
        )
    online = args.command in ("estimate", "download")
    budget = getattr(args, "max_cost", None)
    replay = getattr(args, "replay", False)
    if replay and (not args.l2 or (online and budget != 0)):
        raise ValueError("--replay requires --l2 and only supports downloads with --max-cost 0.")
    if online and not args.l2:
        retrieve(requests, budget)
        return
    if demo:
        bars, mode, label = synthetic(days), "demo", "SYNTHETIC DEMO"
    elif getattr(args, "csv", None):
        if args.l2:
            raise ValueError("--l2 uses matching Databento bars. Omit --csv.")
        bars, mode, label = read_bars(args.csv), "csv", f"Local CSV · {args.csv.name}"
    else:
        bars = load_bars(requests)
        mode = "l2" if args.l2 else "bars"
        label = cfg.databento_dataset + (" · MBP-10" if args.l2 else " · minute bars")
    plan = signals(features(bars, days, cfg))
    books = None
    if mode == "l2":
        snapshots = depth_requests(plan, cfg)
        if online:
            retrieve(list(snapshots.values()), budget)
            if not replay:
                return
        books = Books(snapshots, replay=replay, fetch=online)
        if replay:
            mode = "l2_replay"
            label += " replay"
    daily, trades = backtest(plan, cfg, books)
    if online:
        return
    name = "demo" if demo else f"{cfg.symbol}_{cfg.start_date}_{cfg.end_date}_{mode}"
    report(plan, daily, trades, cfg, label, args.out or Path("results") / name)


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        run(args)
    except Exception as exc:  # noqa: BLE001 - redact secrets at the CLI boundary
        message = str(exc)
        key = os.environ.get("DATABENTO_API_KEY")
        if key:
            message = message.replace(key, "[redacted]")
        cli.exit(1, f"btm: {message}\n")


if __name__ == "__main__":
    main()
