"""Build the ten report figures."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

R = Path("results/replication")
P = Path(__file__).resolve().parent


def ev(name):
    return pd.read_csv(R / "evidence" / (name + ".csv"))


def daily(k):
    return pd.read_csv(R / k / "daily.csv", parse_dates=["day"]).set_index("day")


a = daily("bars")
b = daily("l2")


def col(df, v="dynamic", key="return"):
    return df.loc[df.variant == v, key]


m = col(a, "buy_hold")
r = col(a)
depth_returns = col(b)
teal = "#00766e"
navy = "#16344c"
orange = "#be4e26"
grey = "#627488"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#cfdae1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titleweight": "bold",
        "text.color": navy,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.titlecolor": navy,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 1.45,
        "legend.frameon": False,
    }
)


def new(h=3.1):
    fig, ax = plt.subplots(figsize=(8.4, h))
    ax.grid(axis="y", color="#e2e9ed", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.margins(x=0.01)
    return fig, ax


def save(name):
    plt.savefig(P / (name + ".png"), dpi=240, bbox_inches="tight", pad_inches=0.045)
    plt.close()


def legend(ax, n=3):
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.00), ncol=n, borderaxespad=0, fontsize=9)


for name, cut in [("capital", "2018"), ("post", "2024-05-13")]:
    fig, ax = new(3.05)
    for x, text, c in [
        (r, "Dynamic, bars", teal),
        (depth_returns, "Dynamic, depth", orange),
        (m, "SPY price", navy),
    ]:
        y = (1 + x.loc[cut:]).cumprod() * 100
        ax.plot(y, label=text, color=c, lw=1.25)
    if name == "capital":
        ax.axvline(pd.Timestamp("2024-05-13"), ls="--", lw=1, c=grey)
        ax.text(pd.Timestamp("2024-04-20"), 500, "Publication", ha="right", color=grey)
    else:
        ax.axvline(pd.Timestamp("2025-09-01"), ls="--", lw=1, c=grey)
        ax.text(pd.Timestamp("2025-08-18"), 141, "End of FAQ data", ha="right", color=grey)
        ax.xaxis.set_major_locator(md.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
    ax.set_ylabel("Value of $100")
    legend(ax)
    save(name)
mm = ev("monthly").dropna(subset=["bars"]).copy()
mm.index = pd.to_datetime(mm.month)
fig, ax = plt.subplots(figsize=(8.4, 3.2))
vals = mm.pivot_table(index=mm.index.year, columns=mm.index.month, values="difference").values * 100
ax.imshow(
    vals,
    cmap=mpl.colors.LinearSegmentedColormap.from_list("div", [orange, "#f2f6f8", teal]),
    vmin=-1.5,
    vmax=1.5,
    aspect="auto",
)
for (i, j), v in np.ndenumerate(vals):
    if np.isfinite(v):
        ax.text(
            j,
            i,
            f"{v:+.2f}" if abs(v) > 0.005 else "0.00",
            ha="center",
            va="center",
            color="white" if abs(v) > 1 else navy,
            fontsize=8,
        )
ax.set_xticks(range(12), list("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()))
ax.set_yticks(range(8), np.arange(2018, 2026))
ax.xaxis.tick_top()
save("monthly")
fig, ax = new(2.72)
for vals, c, key in [
    (mm.paper, navy, "Published (rounded)"),
    (mm.bars, teal, "Nasdaq bars"),
    (mm.l2, orange, "Nasdaq depth"),
]:
    ax.plot((1 + vals).cumprod() * 100, c=c, label=key)
ax.set_ylabel("Value of $100")
legend(ax)
save("tracking")
fig, ax = new(2.8)
t = ev("trade_detail")
ax.hist(t.bp.clip(-200, 300), np.arange(-200, 311, 10), color=teal)
for rect in ax.patches:
    if rect.get_x() < 0:
        rect.set_color(orange)
ax.set_xlabel("Net trade contribution (basis points of opening equity)")
ax.set_ylabel("Round trips")
save("trades")
fig, ax = new(2.8)
for x, c, label in [(r, teal, "Bars"), (depth_returns, orange, "Depth")]:
    eq = (1 + x).cumprod()
    ax.plot(eq / eq.cummax().clip(lower=1) - 1, c=c, label=label, lw=1.1)
ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
legend(ax)
save("dd")
fig, ax = new(3.15)
g = ev("rolling").query('model=="bars"').copy()
g.index = pd.to_datetime(g.day)
ax.fill_between(g.index, g.low, g.high, color="#cde8e6", label="Pointwise 95% interval")
ax.plot(g.alpha, c=teal, label="252-session alpha")
ax.axhline(0, c=navy, lw=0.75)
ax.axvline(pd.Timestamp("2024-05-13"), ls="--", c=grey)
ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
legend(ax)
save("alpha")
fig, ax = new(2.7)
g = ev("execution").iloc[1:13]
ax.bar(g.group, g.spread / 2, color=navy, label="Half-spread")
ax.bar(g.group, g.walk, bottom=g.spread / 2, color=teal, label="Beyond best quote")
ax.scatter(g.group, g.cost, c=orange, label="Net vs next open", s=22, zorder=5)
ax.set_ylabel("Cents per share")
legend(ax)
save("book")
fig, ax = new(2.7)
x = pd.read_csv(R / "example_minutes.csv")
x = x[x.iloc[:, 0].str.startswith("2022-01-20")]
idx = pd.to_datetime(x.iloc[:, 0], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(
    None
) + pd.Timedelta(minutes=1)
q = ev("examples").query('day=="2022-01-20" and feed=="bars"')
times = pd.to_datetime(q.decision).dt.tz_localize(None)
ax.plot(idx, x.close, c=navy, lw=1, label="Completed minute")
ax.plot(idx, x.vwap, c=teal, label="Nasdaq VWAP")
ax.plot(times, q.upper, "o--", ms=3, c=orange, label="Upper band")
ax.axvspan(
    pd.Timestamp("2022-01-20 13:00"), pd.Timestamp("2022-01-20 13:30"), color=orange, alpha=0.12
)
ax.xaxis.set_major_locator(md.MinuteLocator(byminute=[0, 30]))
ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M"))
ax.set_ylabel("SPY price ($)")
legend(ax)
save("example")
fig, ax = new(2.95)
for key, c, label in [("bars", teal, "Bars"), ("l2", orange, "Depth")]:
    y = col(a if key == "bars" else b).loc["2024-05-13":].values
    rng = np.random.default_rng(424)
    samples = []
    for _ in range(100):
        j = ((rng.integers(len(y), size=(100, 66, 1)) + np.arange(10)) % len(y)).reshape(100, -1)
        samples.extend((1 + y[j]).prod(1) - 1)
    ax.hist(
        samples,
        bins=np.arange(-0.6, 1.61, 0.04),
        density=True,
        histtype="step",
        color=c,
        lw=1.6,
        label=label,
    )
ax.axvline(0, c=navy, ls="--", lw=1)
ax.set_xlabel("Resampled cumulative return over 660 sessions")
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
ax.set_ylabel("Density")
legend(ax)
save("mc")
