"""Permutation test of matching the day's exposures to that day's price path."""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

R = Path("results/replication")
rng = np.random.default_rng(9601)
a = (
    pd.read_csv(R / "bars/daily.csv", parse_dates=["day"])
    .query("variant=='dynamic'")
    .set_index("day")
)
s = pd.read_csv(R / "bars/signals.csv", parse_dates=["day"])
s["clock"] = s.decision.str[11:16]
s["fill"] = s.next_open.fillna(s.price)
s["delta"] = s.groupby("day").dynamic.diff().fillna(s.dynamic)
x = s.pivot(index="day", columns="clock", values="delta")
p = s.pivot(index="day", columns="clock", values="fill")
w = a.shares / (a.equity - a.net_pnl) * 1e4
assert np.allclose((-(x * p).sum(axis=1) - 0.0045 * x.abs().sum(axis=1)) * w, a["return"] * 1e4)
rows = []
for period, mask in [
    ("all", a.index > "2000"),
    ("pre", a.index < "2024-05-13"),
    ("post", a.index >= "2024-05-13"),
    ("later", a.index >= "2025-09"),
]:
    sim = np.zeros(10000)
    q = x[mask]
    fixed = 0
    for _key, g in q.groupby([q.index.to_period("M"), q.isna().apply(tuple, axis=1)]):
        n = len(g)
        if n == 1:
            fixed += 1
        qty = g.fillna(0).to_numpy()
        prices = p.loc[g.index].fillna(0).to_numpy()
        matrix = (-(prices @ qty.T) - 0.0045 * np.abs(qty).sum(1)) * w.loc[g.index].values[:, None]
        rnd = np.argsort(rng.random((len(sim), n)), axis=1)
        sim += matrix[np.arange(n), rnd].sum(1)
    sim /= len(q)
    observed = a["return"][mask].mean() * 1e4
    rows.append(
        {
            "period": period,
            "days": len(q),
            "fixed": fixed,
            "bp": observed,
            "mean": sim.mean(),
            "lo": np.quantile(sim, 0.025),
            "hi": np.quantile(sim, 0.975),
            "p": (1 + (sim >= observed).sum()) / 10001,
        }
    )
out = pd.DataFrame(rows)
out["holm"] = multipletests(out.p, method="holm")[1]
print(out)
out.to_csv(R / "evidence/placebo.csv", index=False)
