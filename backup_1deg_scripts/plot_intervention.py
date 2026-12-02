"""Maps and dose-response for intervene.py output.

Usage (in .venv-sae): python scripts/plot_intervention.py <feature>
"""
import collections, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
feat = int(sys.argv[1])
M = np.load(f"{ROOT}/results/intervene_{feat}_maps.npz")
glat, glon = np.arange(-90, 91, 1.0), np.arange(0, 361, 1.0)
cyc = lambda a: np.concatenate([a, a[:, :1]], 1)          # close the 0..359 grid
out_dir = f"{ROOT}/figures/intervene_{feat}"
os.makedirs(out_dir, exist_ok=True)

ctrl0 = np.mean([M[f"mean_c{c}x0.0"] for c in M["controls"]], 0)
panels = [
    (M["snap_feat_act_grid"], f"feature {feat} activation, 2020-01-08T00", "viridis", None),
    (M[f"snap_f{feat}x0.0"], f"Δ|V250| after 6 h, feature {feat} ablated (×0), 2020-01-08T00", "RdBu_r", 12),
    (M[f"snap_f{feat}x4.0"], f"Δ|V250| after 6 h, feature {feat} ×4, 2020-01-08T00", "RdBu_r", 30),
    (M[f"mean_f{feat}x0.0"], f"Δ|V250|, feature {feat} ablated, mean of 124 inits (Jan 2020)", "RdBu_r", 8),
]
fig, axs = plt.subplots(2, 2, figsize=(16, 8.6), subplot_kw=dict(projection=ccrs.PlateCarree()))
for ax, (field, title, cmap, lim) in zip(axs.ravel(), panels):
  ax.coastlines(lw=0.4, color="0.4"); ax.set_global(); ax.set_title(title, fontsize=9)
  kw = dict(cmap=cmap, transform=ccrs.PlateCarree(), shading="auto")
  if lim:
    kw.update(vmin=-lim, vmax=lim)
  else:
    field = np.where(field > 0, field, np.nan)
  pm = ax.pcolormesh(glon, glat, cyc(field), **kw)
  plt.colorbar(pm, ax=ax, shrink=0.7, pad=0.01, label="m/s" if lim else "activation")
  if "2020-01-08" in title:
    ax.contour(glon, glat, cyc(M["snap_base_ws"]), levels=[40], colors="k", linewidths=0.6, transform=ccrs.PlateCarree())
fig.suptitle(f"Splicing the layer-12 SAE into GraphCast_small: editing feature {feat} "
             f"(black: unedited forecast 40 m/s isotach)", fontsize=11)
fig.tight_layout()
fig.savefig(f"{out_dir}/maps.png", dpi=105); plt.close(fig)

# dose-response: mean delta |V250| over NH jet inside the footprint, feature vs controls
by = collections.defaultdict(list)
for l in open(f"{ROOT}/results/intervene_{feat}.jsonl"):
  r = json.loads(l); by[r["cond"]].append(r["dws_nh_jet_in_footprint"])
fig, ax = plt.subplots(figsize=(6, 4))
al = [0.0, 0.5, 1.0, 2.0, 4.0]
ys = [np.mean(by[f"f{feat}x{a}"]) if a != 1.0 else 0.0 for a in al]
lo = [np.min(by[f"f{feat}x{a}"]) if a != 1.0 else 0.0 for a in al]
hi = [np.max(by[f"f{feat}x{a}"]) if a != 1.0 else 0.0 for a in al]
ax.fill_between(al, lo, hi, color="#1f77b4", alpha=0.2, lw=0, label="range over 124 inits")
ax.plot(al, ys, "o-", color="#1f77b4", label=f"feature {feat}")
for c in M["controls"]:
  ax.plot([0, 1, 4], [np.mean(by[f"c{c}x0.0"]), 0, np.mean(by[f"c{c}x4.0"])], "-", color="0.6", lw=0.8)
ax.plot([], [], "-", color="0.6", lw=0.8, label="10 control features")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("feature scale α (1 = unedited)"); ax.set_ylabel("mean Δ|V250| on NH jet where feature fires (m/s)")
ax.legend(frameon=False, fontsize=8); fig.tight_layout()
fig.savefig(f"{out_dir}/dose_response.png", dpi=110); plt.close(fig)
print(out_dir)
