"""ERA5's hourly global-water budget residual by UTC hour, and 6 h steps: ERA5 analysis, E - P, GraphCast.

Usage: python scripts/plot_water_budget.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
B = json.load(open(f"{ROOT}/results/era5_water_budget_{month}.json"))
hrs = sorted(B["hourly_by_utc_hour_pct"], key=int)
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
ax = axs[0]
x = np.array([int(h) for h in hrs])
for key, col, lab, off in [("dW", "0.3", "analysis change dW", -0.27), ("E_minus_P", "#1f77b4", "E − P (ERA5 forecast fluxes)", 0.0),
                           ("resid", "#d62728", "residual = dW − (E − P)", 0.27)]:
  ax.bar(x + off, [B["hourly_by_utc_hour_pct"][h][key] for h in hrs], width=0.27, color=col, label=lab)
for b in (9.5, 21.5):
  ax.axvline(b, color="k", ls=":", lw=0.8)
ax.text(9.6, ax.get_ylim()[0] * 0.9, "4D-Var window\nstarts (10 UTC)", fontsize=7)
ax.text(21.6, ax.get_ylim()[0] * 0.9, "(22 UTC)", fontsize=7)
ax.axhline(0, color="k", lw=0.4); ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("hour ending (UTC)")
ax.set_ylabel("% of global water per hour"); ax.legend(frameon=False, fontsize=8)
ax.set_title(f"ERA5 hourly global water budget, {month} mean", fontsize=9)

ax = axs[1]
H = [0, 6, 12, 18]
cols = [("era5_inc_13lev", "0.3", "ERA5 analysis change"), ("E_minus_P", "#1f77b4", "ERA5 E − P"),
        ("model_inc", "#ff7f0e", "GraphCast_small change (from ERA5)")]
for n, (key, col, lab) in enumerate(cols):
  m = [B["steps_by_init_hour"][str(h)][key]["mean"] for h in H]
  e = [B["steps_by_init_hour"][str(h)][key]["se"] for h in H]
  ax.bar(np.arange(4) + (n - 1) * 0.27, m, width=0.27, yerr=e, color=col, label=lab, capsize=2)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{h:02d}→{(h + 6) % 24:02d}Z" + ("\n(crosses window start)" if h in (6, 18) else "") for h in H], fontsize=8)
ax.axhline(0, color="k", lw=0.4); ax.set_ylabel("% of global water per 6 h step"); ax.legend(frameon=False, fontsize=8)
ax.set_title("6 h steps by init hour (31 each)", fontsize=9)
fig.tight_layout()
path = f"{ROOT}/figures/era5_water_budget_{month}.png"
fig.savefig(path, dpi=110); print(path)
