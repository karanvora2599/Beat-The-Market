# Beat the Market

Python backtester for the SPY intraday momentum strategy in *Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)* by Carlo Zarattini, Andrew Aziz and Andrea Barbon. The main comparison follows Table 3 on page 15. Each run produces three independent strategy portfolios and a buy-and-hold benchmark. No brokerage connection or live order placement is included.

[Download the full SPY backtest report (Word)](reports/SPY_Backtest_Findings.docx)

The report compares all three strategies against buy and hold across 2,163 sessions from May 22, 2018 through December 29, 2026. It includes minute and Level 2 execution results, annual returns, drawdowns, and data limitations.

## Start here

Use Python 3.11 or newer. The commands below use PowerShell from the project root. For a fresh installation run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Run a six-month synthetic example and the tests offline. The demo ignores your environment and writes to `results/demo/`. Its returns have no empirical significance.

```powershell
.\.venv\Scripts\python.exe -m btm demo
.\.venv\Scripts\python.exe -m pytest -q
```

### Historical data

1. Copy the template once with `Copy-Item .env.example .env`. Edit `.env` locally. Process environment variables take precedence over this file.
2. Supply `DATABENTO_API_KEY` and confirm that `DATABENTO_DATASET` covers SPY and your **historical** dates, including warm-up. The example uses Nasdaq TotalView (`XNAS.ITCH`), a single venue. Your plan may cover a different dataset, time span or schema. Use one venue per run. [Databento equities example](https://databento.com/docs/examples/equities/equities-introduction)
3. Select New York session dates. The sample covers January 2024. `START_DATE` is inclusive and `END_DATE` exclusive. The CLI prints the required warm-up start.
4. Estimate, download and run the bar backtest first.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m btm estimate
& $python -m btm download --max-cost 0
& $python -m btm run
```

`estimate` uses the [Databento cost endpoint](https://databento.com/docs/api-reference-historical/metadata/metadata-get-cost). **The example allows a zero-dollar estimate only.** If the quote is positive, set `--max-cost` to the USD amount you accept for that command. The downloader checks the sum of estimates for all uncached requests before retrieving any records. This is a local estimate check, not an account billing limit.

Bars are requested in monthly chunks covering the first session open through the last close in each chunk. The cache under `data/` retains extended-hours rows between those dates. Only regular-session data enters the backtest. Exact request matches are reused. Changing the date range can require another partial-month download. If retrieval is interrupted, rerun the same command. To refresh a particular file, remove that cached file and estimate again.

### Optional L2 execution

Once the bars are cached, repeat the workflow with `--l2`. Start with a short period. Each potential execution time adds one cost lookup and up to one historical request. The plan is shared across portfolios.

```powershell
& $python -m btm estimate --l2
& $python -m btm download --l2 --max-cost 0
& $python -m btm run --l2
```

The one-minute signals are identical in both modes. For each intraday order the L2 model takes the first [MBP-10](https://databento.com/docs/schemas/mbp-10) update in the two seconds beginning at decision time plus `LATENCY_MS` (50 ms by default). It uses the receive timestamp, walks asks for purchases and bids for sales, and charges the volume-weighted fill price. A reversal sweeps the combined quantity once. Commissions apply on each side. Fixed slippage is omitted for these depth fills. At the session close both modes use the final minute's closing price with adverse slippage.

Missing updates, invalid quotes or insufficient displayed size stop the run. For insufficient depth, inspect the timestamp, reduce capital for a separate scenario, or use the bar model. The book is a single-venue snapshot. Routing, hidden liquidity, queue dynamics, impact after the sweep and closing auction fills are outside the model. Changing signal settings or latency may require additional snapshots.

### Reproduce the full-history run

These PowerShell settings override the sample dates for this shell only. The first 15 trading sessions beginning May 1, 2018 warm up the indicators. The last included session is December 29, 2026.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:START_DATE = "2018-05-22"
$env:END_DATE = "2026-12-30"
$env:MAX_MISSING_MINUTES = "14"
& $python -m btm run
& $python -m btm run --l2 --replay
```

Both run commands are offline. On a fresh checkout, download the bars first, then use `download --l2 --replay --max-cost 0` to cache snapshots and retrieve any additional updates needed during the simulation. The optional replay download checks each additional window for a zero quote and stops on a positive estimate. Use a new shell to restore the dates from your .env.

**Gaps.** The default `MAX_MISSING_MINUTES=0` requires complete data. A positive setting allows up to that many missing internal minutes per session. Session opens, closes and execution minutes after valid signals remain mandatory. The time grid stays fixed. VWAP uses only observed bars. A missing signal minute leaves the current exposure in place until the next checkpoint, and contributes no observation to that time slot's rolling mean. The cumulative count appears in `signals.csv` as `missing_minutes`.

**L2 replay.** With `--replay`, if the first ten levels are insufficient, the simulator uses the rest of the same two-second window. It sweeps newly displayed quantities at each price, counting only positive changes since the previous observation. A price moving outside the ten levels retains its last known size. Orders still unfilled after the window cause an error. Fills spanning updates are marked `mbp-10-replay` and timestamped at completion. This assumes immediate access to displayed liquidity and no market response to prior fills. It does not reconstruct queue position or guarantee a tradable execution.

### Local bars

```powershell
& $python -m btm run --csv data/spy.csv --out results/local
```

Supply a single-symbol CSV or CSV.gz containing `ts_event,open,high,low,close,volume`. Use ISO 8601 minute **start** times with a UTC offset, e.g. `2024-01-02T14:30:00Z`, dollar prices and positive share volume. Include warm-up. The loader rejects duplicate timestamps, missing regular minutes, invalid prices and nonpositive volume. [Databento OHLCV](https://databento.com/docs/schemas/ohlcv) can omit minutes with no trades. Inspect gaps and trading halts before using a different feed or period. The CLI never invents prints or silently drops incomplete sessions. Local CSV mode supports bar fills only.

## Strategy and implementation choices

| Portfolio | Position rule at each checkpoint | Sizing |
| --- | --- | --- |
| `opposite` | Enter outside the noise area, hold inside it, reverse across the opposite boundary | 1× |
| `band_vwap` | Long above both upper band and VWAP, short below both lower band and VWAP, otherwise flat | 1× |
| `dynamic` | Same band and VWAP rules | Target 2% daily volatility, capped at 4× |
| `buy_hold` | Buy at first test open and mark each session close | Fractional shares, no costs |

- **Clock** (pp. 6–10). Use the XNYS schedule in New York time, including holidays, daylight saving and early closes. Evaluate every 30 minutes starting at 10:00. The 10:00 signal uses completed bars from 09:30 through 09:59. The next open is a fill reference only. Positions are always liquidated at the scheduled close, with no new closing signal.
- **Noise area** (pp. 6–7, 21–22). At each checkpoint, average `abs(price / session_open - 1)` over the prior 14 observations at that local time. A short session contributes only where it has observations. Multiply the mean by `BAND_MULTIPLIER` (1.0). The upper bound is `max(open, previous_close) × (1 + width)` and the lower bound is `min(open, previous_close) × (1 - width)`.
- **VWAP** (pp. 12–13). Approximate it from session-to-date minute bars using cumulative volume times typical price `(high + low + close) / 3`, divided by cumulative volume. For the tighter variants, apply the same strict thresholds to entry and continued exposure. Equality flattens the position. Re-entry and reversal are possible at subsequent checkpoints.
- **Sizing** (pp. 10, 15). At each open, set shares to `floor(previous_equity × leverage / open)`. Dynamic leverage is `min(MAX_LEVERAGE, VOL_TARGET / daily_vol)`, with the cap used for zero volatility. Daily volatility is the sample standard deviation of the previous 14 simple close-to-close returns. Both windows follow `LOOKBACK`. Warm-up includes at least 15 prior full sessions at default settings. Shares stay fixed within a day.
- **Costs** (pp. 10, 24–25). Each portfolio starts at $100,000. Bar fills use the following minute's open with $0.001 adverse slippage per share. Liquidation uses the last regular print as a proxy for the market close. Commission is $0.0035 per share per side. Fees, capital and risk parameters are editable in `.env`.

The paper used IQFeed. Venue coverage, timestamps, bar construction, dividends and closing prices can materially affect replication. Prices are used as supplied, including overnight gaps. Use split-consistent history. Buy-and-hold is a price return with no dividend reinvestment. Borrow costs, financing, margin calls, taxes and short-sale restrictions are omitted. The paper's VIX, RSI and weekday investigations are separate analyses and do not filter these signals.

## Results

The default folder is `results/<symbol>_<start>_<end>_<mode>/`. Set `--out` to keep different parameter runs separate. Reusing a directory replaces its report files.

| File | Contents |
| --- | --- |
| `summary.csv` | Ending equity, total return, CAGR, annualized volatility, Sharpe, maximum drawdown, positive-day fraction, trade count, win rate and commissions |
| `performance.png` | Equity and drawdown comparison |
| `signals.csv` | Completed-bar price, next open, noise bands, VWAP, volatility and target directions (−1, 0, 1) |
| `trades.csv` | Closed round trips with decision and fill times, share count, prices, exit reason, fill models, P&L and commissions |
| `daily.csv` | Per-portfolio session equity, returns, net P&L, drawdown, leverage and share sizing |
| `settings.json` | Effective strategy settings and source label, excluding credentials |

Returns and drawdowns are decimal fractions. Drawdown is signed from the running peak including starting capital, measured at daily closes. CAGR uses 252 sessions per year. Sharpe uses zero risk-free rate and sample daily volatility, including flat days. Very short samples can produce extreme annualized figures. Trade gross P&L includes execution-price effects. Net P&L additionally deducts commissions. The passive benchmark has no simulated round trips.

## Development

The package separates session preparation (`market.py`), signal and portfolio logic (`strategy.py`), data access and depth (`vendor.py`), and reporting (`report.py`). Run `python -m pytest -q` and `python -m ruff check btm tests` from an activated development environment. Tests generate their own records, exercise the Databento decoder and mock the network. The supplied paper, secrets, caches and reports stay outside version control.
