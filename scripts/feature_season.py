"""Does an SAE feature keep its meaning and its effect in another month? (default 277, Jan vs Jul 2020)

Usage (in .venv-sae): python scripts/feature_season.py <sae_dir> <feature> [month_a=2020-01] [month_b=2020-07]
Needs feature_fields.py output for both months and intervene.py output for both
(intervene_<f>.jsonl for the SAE's month, intervene_<f>_<month>.jsonl otherwise).
Per month:
  tracking   density; anomaly corr with |V250| and z500, globally and by hemisphere
             (|lat| >= 15); the feature's rank among all features on |V250| anomaly corr;
             the best |V250| feature in each hemisphere.
  coverage   share of the feature's activation in NH / tropics / SH; share of jet nodes
             (|V250| >= 40 m/s at the init time) where it fires, per hemisphere.
  edit       mean delta |V250| (m/s) after one step for scales 0, 0.5, 2, 4, on the NH and SH
             jets inside and outside the footprint, plus the 10 controls (x0, x4).
Writes results/feature_season_<f>_<a>_<b>.json and figures/feature_season_<f>_<a>_<b>.png.
"""
import collections, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, scipy.sparse as sp
import cartopy.crs as ccrs

ROOT = os.path.expanduser("~/graphcast-interp")
d, feat = sys.argv[1], int(sys.argv[2])
MONTHS = sys.argv[3:5] if len(sys.argv) > 4 else ["2020-01", "2020-07"]
cfg = json.load(open(f"{d}/config.json"))
stag = ("_" + os.path.basename(d.rstrip("/")).split("_")[0] if len(cfg.get("months", [])) > 1 else "") + ("_mat" if cfg.get("matryoshka_prefixes") else "")
latlon = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")
lat, lon = latlon[:, 0], latlon[:, 1]
n_nodes = len(lat)
HEMI = {"NH": lat >= 15, "SH": lat <= -15}


def anom_corr(a, x):
  a = a - a.mean(0); x = x - x.mean(0)
  return float((a * x).sum() / np.sqrt((a ** 2).sum() * (x ** 2).sum() + 1e-12))


def per_feature_anom_corr(A, x, T, mask):
  """anomaly corr of every feature with field x, over nodes in mask only."""
  idx = np.flatnonzero(np.tile(mask, T))
  As = A[idx]; xs = x.reshape(T, n_nodes)[:, mask]
  xa = (xs - xs.mean(0)).ravel().astype(np.float64)
  m = mask.sum()
  S = sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), np.tile(np.arange(m), T))), shape=(len(idx), m))
  node_mean = (S.T @ As).toarray() / T
  var = np.asarray(As.multiply(As).sum(0)).ravel() - T * (node_mean ** 2).sum(0)
  return (As.T @ xa) / np.sqrt(np.maximum(var, 1e-12) * (xa ** 2).sum())


out, maps = {}, {}
for m in MONTHS:
  fd = f"{d}/fields_{m}"
  A = sp.load_npz(f"{fd}/codes.npz").tocsc()
  st = np.load(f"{fd}/feature_stats.npz")
  fm = np.load(f"{fd}/fields_on_mesh.npz")
  ws, z = fm["ws250"], fm["z500"]
  T = ws.shape[0]
  a = A[:, feat].toarray().ravel().reshape(T, n_nodes)
  r = {"T": T, "density": float(st["density"][feat]),
       "anom_corr_ws250": float(st["anom_corr_ws250"][feat]), "anom_corr_z500": float(st["anom_corr_z500"][feat]),
       "rank_ws250": int((st["anom_corr_ws250"] > st["anom_corr_ws250"][feat]).sum()) + 1,
       "top5_ws250": [(int(i), round(float(st["anom_corr_ws250"][i]), 3)) for i in np.argsort(-st["anom_corr_ws250"])[:5]]}
  tot = a.sum()
  r["activation_share"] = {"NH": float(a[:, HEMI["NH"]].sum() / tot), "SH": float(a[:, HEMI["SH"]].sum() / tot),
                           "tropics": float(a[:, np.abs(lat) < 15].sum() / tot)}
  for h, msk in HEMI.items():
    jet = (ws >= 40) & msk
    r[f"{h}_anom_corr_ws250"] = anom_corr(a[:, msk], ws[:, msk])
    r[f"{h}_anom_corr_z500"] = anom_corr(a[:, msk], z[:, msk])
    r[f"{h}_jet_nodes_covered"] = float(((a > 0) & jet).sum() / max(jet.sum(), 1))
    r[f"{h}_ws250_where_active"] = float(ws[:, msk][a[:, msk] > 0].mean()) if (a[:, msk] > 0).any() else None
    c = per_feature_anom_corr(A.tocsr(), ws, T, msk)
    r[f"{h}_rank_ws250"] = int((c > c[feat]).sum()) + 1
    r[f"{h}_top3_ws250"] = [(int(i), round(float(c[i]), 3)) for i in np.argsort(-c)[:3]]
  # edit
  suf = ("" if m == cfg["month"] else f"_{m}") + stag
  by = collections.defaultdict(lambda: collections.defaultdict(list))
  for l in open(f"{ROOT}/results/intervene_{feat}{suf}.jsonl"):
    x = json.loads(l)
    for k, v in x.items():
      if k.startswith(("dws_", "frac_", "rms_")):
        by[x["cond"]][k].append(v)
  keys = ["dws_nh_jet_in_footprint", "dws_sh_jet_in_footprint", "dws_nh_jet", "dws_sh_jet", "dws_elsewhere", "rms_dz500"]
  ed = {}
  for s in (0.0, 0.5, 2.0, 4.0):
    cond = by[f"f{feat}x{s}"]
    ed[str(s)] = {k: float(np.nanmean(cond[k])) for k in keys if k in cond}
    ed[str(s)]["nh_in_fp_min_max"] = (float(np.min(cond["dws_nh_jet_in_footprint"])), float(np.max(cond["dws_nh_jet_in_footprint"])))
    if "dws_sh_jet_in_footprint" in cond:
      ed[str(s)]["sh_in_fp_min_max"] = (float(np.nanmin(cond["dws_sh_jet_in_footprint"])), float(np.nanmax(cond["dws_sh_jet_in_footprint"])))
  ctrl = [c for c in by if c.startswith("c")]
  ed["controls_x0_nh_in_fp_absmax"] = float(max(abs(np.mean(by[c]["dws_nh_jet_in_footprint"])) for c in ctrl if c.endswith("x0.0")))
  ed["controls_x4_nh_in_fp_absmax"] = float(max(abs(np.mean(by[c]["dws_nh_jet_in_footprint"])) for c in ctrl if c.endswith("x4.0")))
  if "dws_sh_jet_in_footprint" in by["base"]:
    ed["controls_x0_sh_in_fp_absmax"] = float(max(abs(np.nanmean(by[c]["dws_sh_jet_in_footprint"])) for c in ctrl if c.endswith("x0.0")))
  ed["frac_nh_jet_in_footprint"] = float(np.mean(by["base"]["frac_nh_jet_in_footprint"]))
  if "frac_sh_jet_in_footprint" in by["base"]:
    ed["frac_sh_jet_in_footprint"] = float(np.mean(by["base"]["frac_sh_jet_in_footprint"]))
  r["edit"] = ed
  out[m] = r
  maps[m] = (a.mean(0), ws.mean(0), np.load(f"{ROOT}/results/intervene_{feat}{suf}_maps.npz")[f"mean_f{feat}x0.0"])

tag = f"{feat}_{MONTHS[0]}_{MONTHS[1]}{stag}"
json.dump(out, open(f"{ROOT}/results/feature_season_{tag}.json", "w"), indent=1)
print(json.dumps(out, indent=1))

glat, glon = np.arange(-90, 91, 1.0), np.arange(0, 361, 1.0)
cyc = lambda x: np.concatenate([x, x[:, :1]], 1)
fig = plt.figure(figsize=(17, 9.5))
for row, m in enumerate(MONTHS):
  act, wsm, dmap = maps[m]
  ax = fig.add_subplot(2, 3, 3 * row + 1, projection=ccrs.PlateCarree())
  ax.coastlines(lw=0.4, color="0.45"); ax.set_global()
  on = act > 0
  ax.scatter(lon[~on], lat[~on], s=1, c="0.88", transform=ccrs.PlateCarree(), rasterized=True)
  sc = ax.scatter(lon[on], lat[on], s=4, c=act[on], cmap="viridis", transform=ccrs.PlateCarree(), rasterized=True)
  ax.tricontour(lon, lat, wsm, levels=[30], colors="#d62728", linewidths=0.8, transform=ccrs.PlateCarree())
  plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.01)
  ax.set_title(f"{m}: mean activation of feature {feat}\n(red: month-mean |V250| = 30 m/s)", fontsize=9)
  ax = fig.add_subplot(2, 3, 3 * row + 2, projection=ccrs.PlateCarree())
  ax.coastlines(lw=0.4, color="0.4"); ax.set_global()
  pm = ax.pcolormesh(glon, glat, cyc(dmap), cmap="RdBu_r", vmin=-8, vmax=8, transform=ccrs.PlateCarree(), shading="auto")
  plt.colorbar(pm, ax=ax, shrink=0.7, pad=0.01, label="m/s")
  ax.set_title(f"{m}: Δ|V250| after 6 h, feature {feat} switched off\n(mean of {out[m]['T']} inits)", fontsize=9)
  ax = fig.add_subplot(2, 3, 3 * row + 3)
  bins = np.arange(-90, 91, 5); mid = (bins[:-1] + bins[1:]) / 2
  ib = np.digitize(lat, bins) - 1
  za = np.array([act[ib == k].mean() for k in range(len(mid))]); zw = np.array([wsm[ib == k].mean() for k in range(len(mid))])
  ax.plot(mid, za / za.max(), "-", color="#2ca02c", label=f"feature {feat} activation (scaled)")
  ax.plot(mid, zw / zw.max(), "--", color="#d62728", label="|V250| (scaled)")
  ax.set_xlabel("latitude"); ax.set_xlim(-90, 90); ax.legend(frameon=False, fontsize=8)
  e = out[m]["edit"]
  ax.set_title(f"{m}: zonal means.  NH tracking corr {out[m]['NH_anom_corr_ws250']:+.2f}, "
               f"SH {out[m]['SH_anom_corr_ws250']:+.2f}\nablation: NH jet in footprint "
               f"{e['0.0']['dws_nh_jet_in_footprint']:+.1f} m/s, SH {e['0.0'].get('dws_sh_jet_in_footprint', float('nan')):+.1f} m/s", fontsize=9)
fig.suptitle(f"Layer-12 SAE (trained on {'+'.join(cfg.get('months', [cfg['month']]))}) feature {feat} in {MONTHS[0]} and {MONTHS[1]}", fontsize=11)
fig.tight_layout()
path = f"{ROOT}/figures/feature_season_{tag}.png"
fig.savefig(path, dpi=100); print(path)
