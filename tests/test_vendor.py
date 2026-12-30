from datetime import date
from unittest.mock import Mock

import databento as db
import databento_dbn as dbn
import pandas as pd
import pytest

from btm.config import Config
from btm.market import features, schedule, synthetic
from btm.strategy import signals
from btm.vendor import Books, bar_requests, depth_requests, load_bars, retrieve, save


def test_estimate_only_and_limits(tmp_path):
    cfg = Config()
    queries = bar_requests(schedule(cfg), cfg, tmp_path)
    assert len(queries) == 2
    client = Mock()
    client.metadata.get_cost.return_value = 0.2
    retrieve(queries, None, client)
    with pytest.raises(ValueError, match="exceeds"):
        retrieve(queries, 0.3, client)
    with pytest.raises(ValueError, match="finite"):
        retrieve(queries, float("nan"), client)
    client.timeseries.get_range.assert_not_called()


def make_store(schema, stamp, record):
    meta = dbn.Metadata("XNAS.ITCH", stamp, dbn.SType.RAW_SYMBOL, dbn.SType.INSTRUMENT_ID, schema)
    return db.DBNStore.from_bytes(bytes(meta) + bytes(record))


def test_sdk_bar_and_cache(tmp_path):
    cfg = Config()
    req = bar_requests(schedule(cfg), cfg, tmp_path)[0]
    stamp = req.params["start"].value
    record = dbn.OHLCVMsg(dbn.RType.OHLCV_1M, 2, 1, stamp, *([500_000_000_000] * 4), 500)
    client = Mock()
    client.metadata.get_cost.return_value = 0.2
    client.timeseries.get_range.return_value = make_store(dbn.Schema.OHLCV_1M, stamp, record)
    retrieve([req], 0.2, client)
    retrieve([req], 0, client)
    client.timeseries.get_range.assert_called_once_with(**req.params)
    client.metadata.get_cost.assert_called_once_with(**req.params)
    df = load_bars([req])
    assert df.index[0] == req.params["start"]
    assert df.open.iloc[0] == 500


def test_sdk_depth_and_latency(tmp_path):
    cfg = Config()
    days = schedule(cfg)
    plan = signals(features(synthetic(days), days, cfg))
    requests = depth_requests(plan, cfg, tmp_path)
    time, req = next(iter(requests.items()))
    assert req.params["limit"] == 1
    assert req.params["start"] == time + pd.Timedelta(milliseconds=50)
    stamp = req.params["start"].value + 500
    levels = [
        dbn.BidAskPair(499_990_000_000 - i * 10_000_000, 500_000_000_000 + i * 10_000_000, 100, 100)
        for i in range(10)
    ]
    record = dbn.MBP10Msg(
        2,
        1,
        stamp - 1000,
        500_000_000_000,
        100,
        dbn.Action.ADD,
        dbn.Side.ASK,
        0,
        stamp,
        levels=levels,
    )
    store = make_store(dbn.Schema.MBP_10, stamp, record)
    save(req, store.to_df(map_symbols=False))
    books = Books(requests)
    assert books(time, 200).price == pytest.approx(500.005, abs=1e-9)
    assert books(time, -200).price == pytest.approx(499.985, abs=1e-9)
    assert books(time, 200).time.value == stamp
    with pytest.raises(ValueError, match="Insufficient"):
        books(time, 1001)


def test_full_cache_round_trip(tmp_path):
    cfg = Config(start_date=date(2024, 3, 8), end_date=date(2024, 3, 13))
    days = schedule(cfg)
    bars = synthetic(days)
    queries = bar_requests(days, cfg, tmp_path)
    for req in queries:
        save(req, bars.loc[req.params["start"] : req.params["end"] - pd.Timedelta(minutes=1)])
    pd.testing.assert_frame_equal(
        features(load_bars(queries), days, cfg), features(bars, days, cfg)
    )


def test_env_loading_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOOKBACK", raising=False)
    (tmp_path / ".env").write_text("LOOKBACK=25\nDATABENTO_API_KEY=example-for-testing\n")
    monkeypatch.setenv("DATABENTO_API_KEY", "from-process")
    cfg = Config.load()
    assert cfg.lookback == 25
    assert "from-process" not in repr(cfg)
    monkeypatch.setenv("SYMBOL", "ALL_SYMBOLS")
    with pytest.raises(ValueError, match="one uppercase"):
        Config.load()
