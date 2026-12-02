"""Map chosen SAE features: one snapshot with z500 and the 250 hPa jet, and the month-mean.

Usage (in .venv-sae): python scripts/plot_features.py <sae_dir> <feature> [<feature> ...]
Needs feature_fields.py output. Left: activation at the init time where the feature's
total activation peaks, over z500 contours (60 gpm) and the 40 m/s isotach at 250 hPa.
Right: the feature's January-mean activation at each mesh node.
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, scipy.sparse as sp, xarray
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
d, feats = sys.argv[1], [int(x) for x in sys.argv[2:]]
cfg = json.load(open(f"{d}/config.json"))
fd = f"{d}/fields_{cfg['month']}"
A = sp.load_npz(f"{fd}/codes.npz").tocsc()
st = np.load(f"{fd}/feature_stats.npz")
inits = np.load(f"{fd}/fields_on_mesh.npz")["inits"]
latlon = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")
lat, lon = latlon[:, 0], latlon[:, 1]
n_nodes, T = len(lat), len(inits)
out_dir = f"{ROOT}/figures/{os.path.basename(d)}"
os.makedirs(out_dir, exist_ok=True)

for f in feats:
  a = A[:, f].toarray().ravel().reshape(T, n_nodes)
  t = int(a.sum(1).argmax())
  ds = xarray.load_dataset(f"{ROOT}/data/era5_1deg_stream/{inits[t]}.nc")
  z = ds.geopotential.sel(level=500) / 9.80665
  ws = np.hypot(ds.u_component_of_wind.sel(level=250), ds.v_component_of_wind.sel(level=250))
  # close the 0..359 grid so contours don't break at the Greenwich meridian
  z, ws = [xarray.concat([x, x.isel(lon=[0]).assign_coords(lon=[360.0])], dim="lon") for x in (z, ws)]
  fig, axs = plt.subplots(1, 2, figsize=(16, 4.6), subplot_kw=dict(projection=ccrs.PlateCarree()))
  for ax, vals, title in [
      (axs[0], a[t], f"activation at {inits[t]} UTC   (z500 every 60 gpm, 250 hPa 40 m/s isotach)"),
      (axs[1], a.mean(0), "January 2020 mean activation")]:
    ax.coastlines(lw=0.4, color="0.45")
    on = vals > 0
    ax.scatter(lon[~on], lat[~on], s=1, c="0.88", transform=ccrs.PlateCarree(), rasterized=True)
    sc = ax.scatter(lon[on], lat[on], s=5, c=vals[on], cmap="viridis", transform=ccrs.PlateCarree(), rasterized=True)
    plt.colorbar(sc, ax=ax, shrink=0.75, pad=0.01)
    ax.set_global(); ax.set_title(title, fontsize=9)
  axs[0].contour(z.lon, z.lat, z, levels=np.arange(4800, 6000, 60), colors="k", linewidths=0.5, transform=ccrs.PlateCarree())
  axs[0].contour(ws.lon, ws.lat, ws, levels=[40], colors="#d62728", linewidths=1.0, transform=ccrs.PlateCarree())
  fig.suptitle(f"layer-12 SAE feature {f}: density {st['density'][f]:.1%}, "
               f"anomaly corr z500 {st['anom_corr_z500'][f]:+.2f}, |V250| {st['anom_corr_ws250'][f]:+.2f}, "
               f"raw corr |lat| {st['raw_corr_abslat'][f]:+.2f}", fontsize=10)
  fig.tight_layout()
  path = f"{out_dir}/feature_{f:04d}.png"
  fig.savefig(path, dpi=110); plt.close(fig)
  print(path)
