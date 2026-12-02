"""Figure for hm_jet_perturbation.py: the disturbance, how the jet features read it, and ablation.

Usage (in .venv-sae): python scripts/plot_hm_jet.py <month> <lat> <lon> [primary_feature=2788] [sae_tag, e.g. _mat]
Top: the initial z500 anomaly (contours) over the |V250| change (shading), and the primary feature's
activation change at the mesh nodes. Middle: z500 anomaly (contours) and MSLP anomaly (shading) at
days 2 and 4, unedited vs the primary feature switched off. Bottom: z500 anomaly energy and the
MSLP minimum against lead for every condition at a = -1.
"""
import collections, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
month, plat, plon = sys.argv[1], int(float(sys.argv[2])), int(float(sys.argv[3]))
prim = int(sys.argv[4]) if len(sys.argv) > 4 else 2788
stag = sys.argv[5] if len(sys.argv) > 5 else ""
tag = f"{month}_{plat}_{plon}{stag}"
M = np.load(f"{ROOT}/results/hm_jet_{tag}_maps.npz")
R = [json.loads(l) for l in open(f"{ROOT}/results/hm_jet_{tag}.jsonl")]
lat, lon, ml = M["lat"], M["lon"], M["mesh_latlon"]
ext = [100, 300, 10, 80] if plat > 0 else [100, 300, -80, -10]
proj = ccrs.PlateCarree(central_longitude=180); pc = ccrs.PlateCarree()
cyc = lambda a: np.concatenate([a, a[:, :1]], 1); lonc = np.append(lon, 360)

fig = plt.figure(figsize=(17, 13))
def mapax(k, title):
  ax = fig.add_subplot(3, 2, k, projection=proj); ax.set_extent(ext, crs=pc)
  ax.coastlines(lw=0.4, color="0.4"); ax.set_title(title, fontsize=9.5); return ax

ax = mapax(1, "Initial disturbance (a = -1): z500 anomaly (contours, 15 gpm) over |V250| change (m/s)")
pm = ax.pcolormesh(lonc, lat, cyc(M["none_a-1_h6_dws250"]), cmap="RdBu_r", vmin=-6, vmax=6, transform=pc, shading="auto")
ax.contour(lonc, lat, cyc(-M["xprime_z500"]), levels=[l for l in np.arange(-90, 91, 15) if l], colors="k", linewidths=0.6, transform=pc)
ax.contour(lonc, lat, cyc(M["ws_bar"]), levels=[40, 60], colors="#2ca02c", linewidths=0.8, transform=pc)
plt.colorbar(pm, ax=ax, shrink=0.7)
first = {r["cond"] + str(r["amp"]): r for r in R if r["lead_h"] == 6}
c0 = first["none-1.0"]["features"][str(prim)]["corr_with_dws"]
rk = first["none-1.0"].get("rank_by_corr", {}).get(str(prim))
ax = mapax(2, f"Feature {prim}: activation change in the encoded initial state (corr with |V250| change {c0:+.2f}"
              + (f", rank {rk} of 4096)" if rk else ")"))
da = M[f"none_a-1_h6_dact{prim}"]
on = np.abs(da) > 1e-4
v = np.abs(da).max()
sc = ax.scatter(ml[on, 1], ml[on, 0], c=da[on], s=9, cmap="RdBu_r", vmin=-v, vmax=v, transform=pc)
ax.contour(lonc, lat, cyc(M["ws_bar"]), levels=[40, 60], colors="#2ca02c", linewidths=0.8, transform=pc)
plt.colorbar(sc, ax=ax, shrink=0.7)
for j, cond in enumerate(("none", f"ablate{prim}")):
  ax = mapax(3 + j, f"{'unedited' if cond == 'none' else f'feature {prim} switched off'}: MSLP anomaly at day 4 (hPa), "
                    f"z500 anomaly day 2 (thin) and day 4 (thick), 20 gpm")
  pm = ax.pcolormesh(lonc, lat, cyc(M[f"{cond}_a-1_h96_mslp"]), cmap="RdBu_r", vmin=-15, vmax=15, transform=pc, shading="auto")
  levs = [l for l in np.arange(-120, 121, 20) if l]
  ax.contour(lonc, lat, cyc(M[f"{cond}_a-1_h48_z500"]), levels=levs, colors="k", linewidths=0.45, transform=pc)
  ax.contour(lonc, lat, cyc(M[f"{cond}_a-1_h96_z500"]), levels=levs, colors="k", linewidths=1.1, transform=pc)
  plt.colorbar(pm, ax=ax, shrink=0.7)
by = collections.defaultdict(dict)
for r in R:
  by[(r["cond"], r["amp"])][r["lead_h"]] = r
NAMES = {2788: "2788 (NH jet)", 325: "325 (NH subtropical jet)", 2795: "2795 (SH jet)", 1535: "control 1535"}
abl = list(dict.fromkeys(r["cond"] for r in R if r["cond"].startswith("ablate")))
cols = iter(["#d62728", "#ff7f0e", "#1f77b4", "#9467bd", "#2ca02c", "0.6"])
style = {"none": ("k", "unedited"), **{c: (next(cols), f"{NAMES.get(int(c[6:]), c[6:])} off") for c in abl}}
for k, (key, lab) in enumerate((("z500_energy", "z500 anomaly energy, hemisphere (gpm²)"), ("mslp_min", "MSLP anomaly minimum (hPa)"))):
  ax = fig.add_subplot(3, 2, 5 + k)
  for cond, (c, name) in style.items():
    d = by.get((cond, -1.0))
    if d:
      L = sorted(d); ax.plot(np.array(L) / 24, [d[x][key] for x in L], "-", color=c, lw=2 if cond in ("none", f"ablate{prim}") else 1.2, label=name)
  for amp, ls in ((-2.0, ":"), (1.0, "--")):
    d = by.get(("none", amp))
    if d:
      L = sorted(d); ax.plot(np.array(L) / 24, [d[x][key] / (abs(amp) if key == "mslp_min" and amp == -2.0 else 1) for x in L], ls, color="k", lw=0.8,
                             label=f"unedited a = {amp:+.0f}" + (" (÷2)" if key == "mslp_min" and amp == -2.0 else ""))
  ax.set_xlabel("day"); ax.set_title(lab, fontsize=9.5); ax.legend(frameon=False, fontsize=7.5)
fig.suptitle(f"Hakim & Masanam-style jet disturbance at ({plat}, {plon}) on the {month} mean state, GraphCast_small + Jan/Jul layer-12 {'Matryoshka ' if stag == '_mat' else ''}SAE", fontsize=11)
fig.tight_layout()
path = f"{ROOT}/figures/hm_jet_{tag}.png"
fig.savefig(path, dpi=95); print(path)
