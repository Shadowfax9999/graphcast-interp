"""Plots for rollout_balance.py: jet change and geostrophic balance vs lead, plus maps.

Usage (in .venv-sae): python scripts/plot_rollout.py <feature>
"""
import collections, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
feat = int(sys.argv[1])
rows = [json.loads(l) for l in open(f"{ROOT}/results/rollout_{feat}.jsonl")]
by = collections.defaultdict(list)
for r in rows:
  by[(r["cond"], r["lead_h"])].append(r)
leads = sorted({r["lead_h"] for r in rows})
out_dir = f"{ROOT}/figures/rollout_{feat}"
os.makedirs(out_dir, exist_ok=True)
style = {"pulse_x0": ("#1f77b4", f"{feat} ×0, first step only"), "sust_x0": ("#d62728", f"{feat} ×0, every step"),
         "pulse_x4": ("#2ca02c", f"{feat} ×4, first step only"), "ctrl_pulse_x4": ("0.5", "control ×4, first step only")}


def series(c, key, sub=None):
  vals = [[(r[key][sub] if sub else r[key]) for r in by[(c, L)]] for L in leads]
  return np.array([np.mean(v) for v in vals]), np.array([np.min(v) for v in vals]), np.array([np.max(v) for v in vals])


fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
ax = axs[0]
for c, (col, lab) in style.items():
  m, lo, hi = series(c, "dws_nh_jet")
  ax.fill_between(leads, lo, hi, color=col, alpha=0.12, lw=0); ax.plot(leads, m, "-o", ms=3, color=col, label=lab)
ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("lead (h)"); ax.set_ylabel("mean Δ|V250| on NH jet (m/s)")
ax.set_title("Jet change vs unedited rollout (13 inits; band = range)", fontsize=9); ax.legend(frameon=False, fontsize=8)

for ax, sub, ylab in [(axs[1], "corr", "corr(ΔV, ΔV_geostrophic), 250 hPa, 20–70°N"),
                      (axs[2], "ageo", "ageostrophic fraction |ΔV−ΔVg|²/|ΔV|²")]:
  for ref, ls, lab in [("ref_forecast_anom", "--", "reference: forecast anomaly"), ("ref_era5_anom", ":", "reference: ERA5 anomaly")]:
    ax.plot(leads, series("base", ref, sub)[0], ls, color="k", lw=1, label=lab)
  for c, (col, lab) in style.items():
    ax.plot(leads, series(c, "balance", sub)[0], "-o", ms=3, color=col, label=lab)
  ax.set_xlabel("lead (h)"); ax.set_ylabel(ylab, fontsize=8)
axs[1].set_title("Is the edit's wind change geostrophic?", fontsize=9); axs[1].set_ylim(-0.2, 1)
axs[2].set_title("(1 = no geostrophic part; anomalies sit near 0.2)", fontsize=9); axs[2].set_ylim(0, 1.3)
axs[2].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{out_dir}/lead_time.png", dpi=110); plt.close(fig)

M = np.load(f"{ROOT}/results/rollout_{feat}_maps.npz")
glat, glon = np.arange(-90, 91, 1.0), np.arange(0, 361, 1.0)
cyc = lambda a: np.concatenate([a, a[:, :1]], 1)
fig, axs = plt.subplots(2, 3, figsize=(17, 6.4), subplot_kw=dict(projection=ccrs.PlateCarree()))
for row, c in enumerate(["pulse_x0", "sust_x0"]):
  for col, L in enumerate([6, 24, 120]):
    ax = axs[row, col]; ax.coastlines(lw=0.4, color="0.4"); ax.set_extent([-180, 180, 0, 90], ccrs.PlateCarree())
    lim = 12 if c == "sust_x0" or L == 6 else 6
    pm = ax.pcolormesh(glon, glat, cyc(M[f"{c}_lead{L}_dws"]), cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto", transform=ccrs.PlateCarree())
    dz = cyc(M[f"{c}_lead{L}_dz250"])
    step = 5 if L == 6 else 20
    ax.contour(glon, glat, dz, levels=[l for l in np.arange(-200, 201, step) if l != 0], colors="k", linewidths=0.5, transform=ccrs.PlateCarree())
    ax.contour(glon, glat, cyc(M[f"base_lead{L}_ws"]), levels=[40], colors="#2ca02c", linewidths=0.7, transform=ccrs.PlateCarree())
    ax.set_title(f"{style[c][1]}, +{L} h: Δ|V250| (colour), Δz250 every {step} gpm (black)", fontsize=8)
    plt.colorbar(pm, ax=ax, shrink=0.6, pad=0.01, label="m/s")
fig.suptitle(f"Rollout from 2020-01-07T00 with feature {feat} ablated (green: unedited 40 m/s isotach)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{out_dir}/maps.png", dpi=105); plt.close(fig)
print(out_dir)
