"""Where the first-step water deficit sits: latitude x level cross-section and 850/925 hPa maps.

Usage (in .venv-sae): python scripts/plot_deficit.py [month=2020-01]
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
M = np.load(f"{ROOT}/results/water_deficit_{month}_maps.npz")
lev = json.loads(open(f"{ROOT}/results/water_deficit_{month}.jsonl").readline())["levels"]
hum = M["hum_by_level"]                       # [k, lat, lon], kg/m2, mean over inits
lat, lon = np.arange(-90, 91, 1.0), np.arange(0, 361, 1.0)
cyc = lambda a: np.concatenate([a, a[:, :1]], 1)
w = np.cos(np.deg2rad(lat))

fig = plt.figure(figsize=(17, 8))
ax = fig.add_subplot(2, 3, 1)
xs = hum.mean(2) * w[None, :]                 # zonal mean x cos(lat): area-weighted
lim = np.abs(xs).max()
pc = ax.pcolormesh(lat, np.arange(len(lev)), xs, cmap="BrBG", vmin=-lim, vmax=lim, shading="nearest")
ax.set_yticks(range(len(lev))); ax.set_yticklabels(lev); ax.invert_yaxis()
ax.set_xlabel("latitude"); ax.set_ylabel("level (hPa)")
ax.set_title("Humidity error by level: zonal mean × cos(lat)", fontsize=9)
plt.colorbar(pc, ax=ax, label="kg/m² per level")
ax = fig.add_subplot(2, 3, 4)
ax.barh(range(len(lev)), [hum[k].mean(1) @ w / w.sum() for k in range(len(lev))], color="#8c510a")
ax.set_yticks(range(len(lev))); ax.set_yticklabels(lev); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("global-mean contribution to TCWV error (kg/m²)"); ax.set_title("By level, global", fontsize=9)
for n, (key, title) in enumerate([(lev.index(850), "850 hPa"), (lev.index(925), "925 hPa"), (None, "total TCWV error (all levels + ps term)")]):
  ax = fig.add_subplot(2, 3, [2, 3, 5][n], projection=ccrs.PlateCarree())
  field = M["err_total"] if key is None else hum[key]
  lim = 1.5 if key is None else 0.6
  pm_ = ax.pcolormesh(lon, lat, cyc(field), cmap="BrBG", vmin=-lim, vmax=lim, shading="auto", transform=ccrs.PlateCarree())
  ax.coastlines(lw=0.4, color="0.4"); ax.set_global(); ax.set_title(f"+6 h error, {title} (mean of all inits)", fontsize=9)
  plt.colorbar(pm_, ax=ax, shrink=0.7, pad=0.01, label="kg/m²")
fig.suptitle(f"GraphCast_small − ERA5 column water after one 6 h step, {month} (all 6-hourly inits)", fontsize=10)
fig.tight_layout()
path = f"{ROOT}/figures/water_deficit_{month}.png"
fig.savefig(path, dpi=105); print(path)
