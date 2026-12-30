"""Offline integration test from cost preview through cached depth execution."""

import json
from unittest.mock import Mock

import databento as db
import pandas as pd
import pytest

from btm.__main__ import parser, run
from btm.config import Config
from btm.market import schedule, synthetic


def test_offline_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in Config.__dataclass_fields__:
        monkeypatch.delenv(key.upper(), raising=False)
    monkeypatch.setenv("DATABENTO_API_KEY", "test-secret-no-network")
    cfg = Config()
    bars = synthetic(schedule(cfg))
    client = Mock()
    client.metadata.get_cost.return_value = 0
    monkeypatch.setattr(db, "Historical", lambda key: client)

    def request(start, end, schema, **kwargs):
        if schema == "ohlcv-1m":
            frame = bars.loc[(bars.index >= start) & (bars.index < end)]
        else:
            assert schema == "mbp-10" and kwargs["limit"] == 1
            ref = bars.at[start.floor("min"), "open"]
            frame = pd.DataFrame(
                {
                    "bid_px_00": [ref - 0.01],
                    "ask_px_00": [ref + 0.01],
                    "bid_sz_00": [10000],
                    "ask_sz_00": [10000],
                },
                index=pd.DatetimeIndex([start]),
            )
        store = Mock()
        store.to_df.return_value = frame
        return store

    client.timeseries.get_range.side_effect = request
    args = parser()

    def invoke(*params):
        run(args.parse_args(params))

    invoke("estimate")
    client.timeseries.get_range.assert_not_called()
    invoke("download", "--max-cost", "0")
    invoke("run", "--out", "bar")
    invoke("estimate", "--l2")
    invoke("download", "--l2", "--max-cost", "0")
    monkeypatch.delenv("DATABENTO_API_KEY")
    invoke("run", "--l2", "--out", "depth")
    bars.to_csv("local.csv")
    invoke("run", "--csv", "local.csv", "--out", "local")
    for directory in ["bar", "depth", "local"]:
        path = tmp_path / directory
        assert "test-secret" not in (path / "settings.json").read_text()
        assert json.loads((path / "settings.json").read_text())["symbol"] == "SPY"
        assert (path / "performance.png").stat().st_size > 1000
        assert (path / "signals.csv").read_bytes() == (tmp_path / "bar/signals.csv").read_bytes()
        metrics = pd.read_csv(path / "summary.csv").set_index("variant")
        daily = pd.read_csv(path / "daily.csv")
        trades = pd.read_csv(path / "trades.csv")
        assert len(daily) == 4 * 21
        assert set(trades.entry_model) == {"mbp-10" if directory == "depth" else "next_open"}
        for variant, subset in trades.groupby("variant"):
            assert metrics.at[variant, "final_equity"] == pytest.approx(
                cfg.initial_capital + subset.net_pnl.sum()
            )
    assert (tmp_path / "bar/summary.csv").read_bytes() == (
        tmp_path / "local/summary.csv"
    ).read_bytes()
