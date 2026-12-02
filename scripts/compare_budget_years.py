"""Compare ERA5's window-start water reset across Januaries, against GraphCast_small's step changes.

Usage: python scripts/compare_budget_years.py 1980-01 1990-01 2000-01 2010-01 2015-01 2020-01
Reads results/era5_water_budget_<month>.json; GraphCast's step changes come from the
month that has them (water_deficit_<month>.jsonl was run).
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
months = sys.argv[1:]
B = {m: json.load(open(f"{ROOT}/results/era5_water_budget_{m}.json")) for m in months}
H = [0, 6, 12, 18]
print("month    resid@10UTC  resid@22UTC | analysis dW per step 00Z 06Z 12Z 18Z | E-P 00Z 06Z 12Z 18Z")
for m, b in B.items():
  h, s = b["hourly_by_utc_hour_pct"], b["steps_by_init_hour"]
  print(f"{m}  {h['10']['resid']:+.3f}      {h['22']['resid']:+.3f}      | " + " ".join(f"{s[str(x)]['dW']['mean']:+.3f}" for x in H)
        + " | " + " ".join(f"{s[str(x)]['E_minus_P']['mean']:+.3f}" for x in H))
gc = {m: b for m, b in B.items() if "model_inc" in b["steps_all"]}
for m, b in gc.items():
  print(f"GraphCast {m} step change: " + " ".join(f"{b['steps_by_init_hour'][str(x)]['model_inc']['mean']:+.3f}" for x in H))

fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
yrs = [m[:4] for m in months]
ax = axs[0]
for off, hh, col in [(-0.2, "10", "#d62728"), (0.2, "22", "#ff9896")]:
  ax.bar(np.arange(len(months)) + off, [B[m]["hourly_by_utc_hour_pct"][hh]["resid"] for m in months], width=0.4, color=col,
         yerr=[B[m]["hourly_by_utc_hour_pct"][hh]["resid_se"] for m in months], capsize=2, label=f"hour ending {hh} UTC")
ax.set_xticks(range(len(months))); ax.set_xticklabels(yrs); ax.axhline(0, color="k", lw=0.4)
ax.set_ylabel("budget residual, % of global water per hour"); ax.legend(frameon=False, fontsize=8)
ax.set_title("ERA5 window-start reset, January of each year (1979–2015 = GraphCast_small training)", fontsize=9)
ax = axs[1]
cmap = plt.get_cmap("viridis")
for n, m in enumerate(months):
  ax.plot(range(4), [B[m]["steps_by_init_hour"][str(x)]["dW"]["mean"] for x in H], "-o", ms=3, color=cmap(n / max(len(months) - 1, 1)), label=f"ERA5 analysis, {m[:4]}")
for m, b in gc.items():
  ax.plot(range(4), [b["steps_by_init_hour"][str(x)]["model_inc"]["mean"] for x in H], "-s", color="#ff7f0e", lw=2.2, label=f"GraphCast_small, {m[:4]}")
ax.set_xticks(range(4)); ax.set_xticklabels([f"{h:02d}→{(h + 6) % 24:02d}Z" + ("\n(window start)" if h in (6, 18) else "") for h in H], fontsize=8)
ax.axhline(0, color="k", lw=0.4); ax.set_ylabel("global water change per 6 h step (%)"); ax.legend(frameon=False, fontsize=7, ncol=2)
ax.set_title("6 h step change by init hour", fontsize=9)
fig.tight_layout()
path = f"{ROOT}/figures/era5_water_budget_years.png"
fig.savefig(path, dpi=110); print(path)
