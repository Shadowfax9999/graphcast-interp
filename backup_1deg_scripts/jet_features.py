"""Find the jet features of an SAE in each month and hemisphere, and match them to an older SAE's feature.

Usage (in .venv-sae): python scripts/jet_features.py <sae_dir> [<old_sae_dir> <old_feature>]
Needs feature_fields.py output (fields_<month>/) for every month in the SAE's config
"months". For each (month, hemisphere |lat| >= 15) it ranks features by anomaly
correlation with |V250| (as feature_fields.py, restricted to that hemisphere) and gives
each top feature's activation share in NH / SH and its activation-weighted mean
latitude. With an old SAE feature, it lists the new features whose decoder directions
are closest (cosine) to it. Writes <sae_dir>/jet_features.json.
"""
import json, os, sys
import numpy as np, scipy.sparse as sp

ROOT = os.path.expanduser("~/graphcast-interp")
d = sys.argv[1]
cfg = json.load(open(f"{d}/config.json"))
months = cfg.get("months", [cfg["month"]])
lat = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")[:, 0]
n_nodes = len(lat)
HEMI = {"NH": lat >= 15, "SH": lat <= -15}


def per_feature_anom_corr(A, x, T, mask):
  idx = np.flatnonzero(np.tile(mask, T))
  As = A[idx]; xs = x.reshape(T, n_nodes)[:, mask]
  xa = (xs - xs.mean(0)).ravel().astype(np.float64)
  m = mask.sum()
  S = sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), np.tile(np.arange(m), T))), shape=(len(idx), m))
  node_mean = (S.T @ As).toarray() / T
  var = np.asarray(As.multiply(As).sum(0)).ravel() - T * (node_mean ** 2).sum(0)
  return np.asarray(As.T @ xa).ravel() / np.sqrt(np.maximum(var, 1e-12) * (xa ** 2).sum())


out = {"months": months, "by_month": {}}
corr, share, mlat, dens = {}, {}, {}, {}
for m in months:
  fd = f"{d}/fields_{m}"
  A = sp.load_npz(f"{fd}/codes.npz").tocsr()
  ws = np.load(f"{fd}/fields_on_mesh.npz")["ws250"]
  T = ws.shape[0]
  lat_t = np.tile(lat, T)
  tot = np.asarray(A.sum(0)).ravel() + 1e-12
  share[m] = {h: np.asarray(A[np.flatnonzero(np.tile(msk, T))].sum(0)).ravel() / tot for h, msk in HEMI.items()}
  mlat[m] = np.asarray(A.T @ lat_t).ravel() / tot
  dens[m] = np.load(f"{fd}/feature_stats.npz")["density"]
  for h, msk in HEMI.items():
    corr[(m, h)] = per_feature_anom_corr(A, ws, T, msk)

F = len(dens[months[0]])
desc = lambda i: {"feature": int(i), **{f"{m} {h} corr": round(float(corr[(m, h)][i]), 3) for m in months for h in HEMI},
                  **{f"{m} density": round(float(dens[m][i]), 4) for m in months},
                  **{f"{m} NH/SH share": (round(float(share[m]["NH"][i]), 2), round(float(share[m]["SH"][i]), 2)) for m in months},
                  **{f"{m} mean lat": round(float(mlat[m][i]), 1) for m in months}}
for m in months:
  for h in HEMI:
    out["by_month"][f"{m} {h}"] = [desc(i) for i in np.argsort(-corr[(m, h)])[:5]]

if len(months) == 2:
  # winter-hemisphere jet in each month: NH in Jan, SH in Jul (as in the 277 result)
  a, b = (months[0], "NH"), (months[1], "SH")
  both = np.minimum(corr[a], corr[b])
  out["best_in_both_winter_jets"] = [desc(i) for i in np.argsort(-both)[:5]]

if len(sys.argv) > 3:
  old_d, old_f = sys.argv[2], int(sys.argv[3])
  Wn = np.load(f"{d}/sae_weights.npz")["dec_w"]; Wo = np.load(f"{old_d}/sae_weights.npz")["dec_w"]
  cos = Wn @ Wo[old_f]
  out[f"closest_to_old_{old_f}"] = [{"cos": round(float(cos[i]), 3), **desc(i)} for i in np.argsort(-cos)[:5]]

json.dump(out, open(f"{d}/jet_features.json", "w"), indent=1)
for k, v in out.items():
  if isinstance(v, dict):
    for kk, vv in v.items():
      print("==", kk); [print("  ", r) for r in vv]
  elif isinstance(v, list) and v and isinstance(v[0], dict):
    print("==", k); [print("  ", r) for r in v]
