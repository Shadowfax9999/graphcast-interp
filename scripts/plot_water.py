"""Maps and zonal means: GraphCast's own TCWV error vs the TCWV change from feature edits.

Usage (in .venv-sae): python scripts/plot_water.py <feature> [lead_h=12]
"""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
feat, L = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 12
M = np.load(f"{ROOT}/results/water_{feat}_maps.npz")
lat, lon = np.arange(-90, 91, 1.0), np.arange(0, 361, 1.0)
cyc = lambda a: np.concatenate([a, a[:, :1]], 1)
panels = [(f"model_minus_era5_{L}", f"GraphCast_small − ERA5, +{L} h (its own water error)"),
          (f"pulse_x0_minus_base_{L}", f"feature {feat} ablated at step 1 − unedited, +{L} h"),
          (f"pulse_x4_minus_base_{L}", f"feature {feat} ×4 at step 1 − unedited, +{L} h"),
          (f"ctrl_pulse_x4_minus_base_{L}", f"control ×4 at step 1 − unedited, +{L} h")]
fig = plt.figure(figsize=(17, 8.2))
for n, (key, title) in enumerate(panels):
  ax = fig.add_subplot(2, 3, [1, 2, 4, 5][n], projection=ccrs.PlateCarree())
  ax.coastlines(lw=0.4, color="0.4"); ax.set_global(); ax.set_title(title + "  (mean of 13 inits)", fontsize=8.5)
  pm_ = ax.pcolormesh(lon, lat, cyc(M[key]), cmap="BrBG", vmin=-1.5, vmax=1.5, shading="auto", transform=ccrs.PlateCarree())
  ax.contour(lon, lat, cyc(M["footprint"]), levels=[0.3], colors="#d62728", linewidths=0.7, transform=ccrs.PlateCarree())
  plt.colorbar(pm_, ax=ax, shrink=0.7, pad=0.01, label="ΔTCWV (kg/m²)")
ax = fig.add_subplot(1, 3, 3)
w = np.cos(np.deg2rad(lat))
for key, col, lab in [(f"model_minus_era5_{L}", "k", "model − ERA5"), (f"pulse_x0_minus_base_{L}", "#1f77b4", f"{feat} ×0 − unedited"),
                      (f"pulse_x4_minus_base_{L}", "#2ca02c", f"{feat} ×4 − unedited"), (f"ctrl_pulse_x4_minus_base_{L}", "0.6", "control ×4 − unedited")]:
  ax.plot(M[key].mean(1) * w, lat, color=col, label=lab)       # cos-lat weighted, so the curve's area is the mass change
ax.axvline(0, color="k", lw=0.4); ax.set_ylim(-90, 90); ax.set_ylabel("latitude")
ax.set_xlabel("zonal-mean ΔTCWV × cos(lat)  (kg/m², area-weighted)")
ax.set_title(f"Zonal means, +{L} h", fontsize=9); ax.legend(frameon=False, fontsize=8)
fig.suptitle(f"Where column water changes. Red contour: where feature {feat} fires at step 1 in ≥30% of inits", fontsize=10)
fig.tight_layout()
path = f"{ROOT}/figures/rollout_{feat}/water_maps_{L}h.png"
fig.savefig(path, dpi=105); print(path)
