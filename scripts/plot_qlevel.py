"""Plots for qlevel_swap.py: drying removed by input level, level->level response, per-column response.

Usage: python scripts/plot_qlevel.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
S = json.load(open(f"{ROOT}/results/qlevel_swap_{month}.json"))["summary"]
Hn = np.load(f"{ROOT}/results/qlevel_swap_{month}_hist.npz")
lev = S["levels"]
gap = S["C"]["mean"] - S["A"]["mean"]

fig = plt.figure(figsize=(17, 9))
ax = fig.add_subplot(2, 4, 1)
v = [100 * S[f"q{L}"]["frac_gap_removed"]["mean"] for L in lev]
e = [100 * S[f"q{L}"]["frac_gap_removed"]["se"] for L in lev]
ax.barh(range(len(lev)), v, xerr=e, color="#8c510a", capsize=2)
ax.set_yticks(range(len(lev))); ax.set_yticklabels(lev); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("% of drying removed"); ax.set_ylabel("q level swapped (hPa)")
ax.set_title(f"Swap q at one level (skip path)\nall levels: {100 * S['qall']['frac_gap_removed']['mean']:.0f}%, "
             f"sum of singles: {100 * S['sum_single_levels_frac']:.0f}%", fontsize=9)

ax = fig.add_subplot(2, 4, 2)
M = np.array([S["matrix_pct"][str(L)] for L in lev]) / gap * 100        # rows: input level, cols: output level
lim = np.abs(M).max()
pc = ax.pcolormesh(range(len(lev)), range(len(lev)), M, cmap="BrBG", vmin=-lim, vmax=lim, shading="nearest")
ax.set_xticks(range(len(lev))); ax.set_xticklabels(lev, rotation=90, fontsize=7)
ax.set_yticks(range(len(lev))); ax.set_yticklabels(lev, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("output level (hPa)"); ax.set_ylabel("input q level swapped (hPa)")
ax.set_title("Where each swap changes water\n(% of the drying gap)", fontsize=9)
plt.colorbar(pc, ax=ax, shrink=0.8)

ax = fig.add_subplot(2, 4, (3, 4))
r = S["response"]
ax.plot([r[str(L)]["slope"] for L in lev], lev, "o-", color="#1f77b4", label="slope of d_out on d_in")
ax.plot([r[str(L)]["r2"] for L in lev], lev, "s--", color="0.5", label="R²")
ax.axvline(-1, color="k", ls=":", lw=0.8); ax.axvline(0, color="k", lw=0.5)
ax.invert_yaxis(); ax.set_ylabel("level (hPa)"); ax.set_xlabel("slope / R²")
ax.set_title("Per-column response: d_out = predicted q(t+6) with ERA5 vs GC q in the skip path;\n"
             "d_in = ERA5 − GC input q at t.  slope −1 = removes all of ERA5's extra moisture", fontsize=9)
ax.legend(frameon=False, fontsize=8)

for n, L in enumerate([1000, 925, 850, 700, 500, 300][:4]):
  ax = fig.add_subplot(2, 4, 5 + n)
  h, lim = Hn[f"h{L}"], float(Hn[f"lim{L}"])
  ax.imshow(h.T + 1e-9, origin="lower", extent=[-lim, lim, -lim, lim], norm=LogNorm(vmin=max(h.max() * 1e-5, 1e-6)), cmap="viridis", aspect="auto")
  xs = np.array([-lim, lim])
  ax.plot(xs, r[str(L)]["slope"] * xs + r[str(L)]["intercept_gkg"], color="#d62728", lw=1, label=f"fit slope {r[str(L)]['slope']:+.2f}")
  ax.plot(xs, -xs, ":", color="w", lw=0.8, label="slope −1")
  ax.set_xlabel("d_in: ERA5 − GC input q (g/kg)"); ax.set_ylabel("d_out (g/kg)")
  ax.set_title(f"{L} hPa, all columns × 44 steps (log density)", fontsize=8.5); ax.legend(frameon=False, fontsize=7, labelcolor="w")
fig.tight_layout()
path = f"{ROOT}/figures/qlevel_swap_{month}.png"
fig.savefig(path, dpi=100); print(path)
