# SPY replication study

The PDF and TeX describe the same fixed-rule experiment. Compile in this directory with `tectonic SPY_Replication.tex`. The ten PNG files alongside the source are sufficient. No market data or Python installation is needed to build the PDF. The TeX narrative and tabular figures are a dated snapshot. Re-running the Python scripts refreshes the evidence and images only.

## Analysis inputs

Use [Beat-The-Market at e4ce7fb](https://github.com/karanvora2599/Beat-The-Market/tree/e4ce7fb7aa8feaf115acfff5b8703b1a49a621e6) with the analysis scripts under `reports/replication`. Run from the project root. The archived evidence is sufficient for reviewing the reported estimates. Full computation requires the following separately obtained inputs.

* Place the supplied paper with the FAQ 24 table ending in August 2025 at `Beat_the.pdf`. Page 42 provides the monthly values. The [paper record](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4824172) may point to a later edition.
* The original Nasdaq cache under `data/XNAS.ITCH/SPY` must include bars, opening depth snapshots and replay updates. The project README describes acquisition, which can incur costs. The commands below are offline. The original IQFeed data were unavailable.
* Save [Cboe VIX history](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) as `data/VIX_History.csv`, the [SPY archive](https://www.kaggle.com/datasets/rockinbrock/spy-1-minute-data) as `data/early.zip` and [SPY parquet](https://huggingface.co/datasets/Garyliuwen/historical-market-data/resolve/main/data/stocks/1m/S/SPY.parquet) as `data/alternate.parquet`. These upstream files may change. The companion ZIP excludes raw source data, the paper and credentials.
* The original run used Python 3.12 with the repository dependencies, numpy 2.5.5, pandas 3.1.2, exchange-calendars 4.13.4, databento 0.93.0, statsmodels 0.15.0, matplotlib 3.11.2, pyarrow 26.0.1 and pypdf 7.4.0. Install pyarrow and pypdf separately when needed.

## Offline run

The commands use an activated development environment. Output goes to `results/replication`. If the original comparison folders exist in `results`, the study script verifies agreement with their ledgers.

```powershell
$env:PYTHONPATH = "."
$env:OPENBLAS_NUM_THREADS = "1"
$env:START_DATE = "2018-05-22"
$env:END_DATE = "2026-12-30"
$env:MAX_MISSING_MINUTES = "14"
$env:SYMBOL = "SPY"
$env:DATABENTO_DATASET = "XNAS.ITCH"
$env:INITIAL_CAPITAL = "100000"
$env:LOOKBACK = "14"
$env:BAND_MULTIPLIER = "1"
$env:VOL_TARGET = "0.02"
$env:MAX_LEVERAGE = "4"
$env:COMMISSION_PER_SHARE = "0.0035"
$env:SLIPPAGE_PER_SHARE = "0.001"
$env:LATENCY_MS = "50"
python -m btm run --out results/replication/bars
python -m btm run --l2 --replay --out results/replication/l2
python reports/replication/sources.py
python reports/replication/study.py
python reports/replication/supplement.py
python reports/replication/placebo.py
python reports/replication/charts.py
```

## Evidence guide

* `portfolio`, `agreement`, `monthly`, `data_sources` and `quarters` compare the portfolio runs, publication windows and rounded paper tables. The research labels early0 through early2 mean Early A through C. sync0 and sync1 mean Sync A and B. The early and Sync runs restart after incomplete sessions. The partial 2008 Q1 row is explicitly flagged. Returns are decimal fractions except the published quarterly column, which uses percent.
* The monthly comparison leaves May 2007 through February 2008, July and August 2009, December 2013 and January 2014 unmatched. The per-feed windows overlap. The Nasdaq-only comparison covers June 2018 through August 2025.
* `reconstruction`, `checks`, `examples`, `example_trades`, `example_history` and `early_history` document checkpoint values, prior moves and accounting. Example histories contain one row per prior input. The supplementary minute trace stays local at `results/replication/example_minutes.csv`.
* `trade_detail`, `trade_groups`, `leverage`, `exposure`, `concentration`, `regimes`, `stress` and `stress_dates` support conditional analyses. Net trade bp use day-start equity. Excursions are underlying price bp. The win rate in regimes includes flat days. Their reported confidence limits apply to the difference versus the complement, or the slope for RSI. VIX thresholds of 6 and 10 have no comparison group.
* `simulation`, `breaks`, `controls`, `placebo`, `rolling` and `windows` support resampling and inference. Simulation loss is the frequency of a negative draw of the specified metric. Use the total row for loss of capital. Null draws in controls are normalized per trade. Placebo uses bp per day. Controls use the bar model.
* `orders`, `execution` and `bridge` support the depth comparison. Per-order price components are in dollars per share. Group price components use share-weighted cents. Dollars in the bridge are unrounded accounting contributions. Read the report before interpreting these historical simulations.

## Input SHA-256 digests

```text
865010DFD938D513C1CD22A7BE5932BC232AFE498C3CF493D6D8BD4B0DE86EBB  Beat_the.pdf
93202038FEFCF55795B34ABCBB9B2A2FA1CCC1D29C95F3806F46F8066D5B508A  data/early.zip
267E48AB348DCF71003D73247E7AC692C5C73FAB176DB9BD2248CDD16F0A2F2A  data/alternate.parquet
C9BFBDE629219AC18B683C6476B4830D886D1DBE04F6E2226143B9AF9569D8B1  data/VIX_History.csv
```
