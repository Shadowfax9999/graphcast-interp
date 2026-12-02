"""Plots for allstate_response.py: share kept when both input times are shifted, by group of inputs.

Usage: python scripts/plot_allstate_response.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
S = json.load(open(f"{ROOT}/results/allstate_response_{month}.json"))["summary"]
lev = S["levels"]
R = S["response"]
TITLE = {"q": "specific humidity", "T": "temperature", "z": "geopotential", "u": "u wind", "v": "v wind"}
STYLE = {"q": ("#8c510a", "o-", "q only"), "five": ("#1f77b4", "^-", "q, T, z, u, v"),
         "allstate": ("k", "s-", "every state input"), "notq": ("#d62728", "x--", "every state input except q")}

fig, axes = plt.subplots(1, 5, figsize=(19, 5.8), sharey=True)
for c, v in enumerate(TITLE):
  ax = axes[c]
  for g, (col, mk, lab) in STYLE.items():
    if v in R[g]["both"]:
      ax.plot([R[g]["both"][v][str(L)]["slope"] for L in lev], lev, mk, color=col, label=lab, ms=4)
  ax.plot([R["allstate"]["t"][v][str(L)]["slope"] for L in lev], lev, ":", color="0.5", label="every state input, t only")
  for x in (0, 1):
    ax.axvline(x, color="k", lw=0.5, ls="-" if x == 0 else ":")
  ax.set_title(f"{TITLE[v]}", fontsize=9); ax.set_xlabel("share of the departure kept at t+6")
axes[0].invert_yaxis(); axes[0].set_ylabel("level (hPa)")
axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
k = S["q_water_kept"]
fig.suptitle(f"Departure d = ERA5 − GC subtracted at both input times, for growing sets of inputs; 44 held-out steps, {month}.\n"
             "Global water anomaly kept (both times): " + ", ".join(f"{STYLE[g][2]} {k[f'{g}/both']['mean']:+.2f}" for g in STYLE),
             fontsize=10)
fig.tight_layout()
path = f"{ROOT}/figures/allstate_response_{month}.png"
fig.savefig(path, dpi=100); print(path)
