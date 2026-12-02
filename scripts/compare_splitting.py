"""How spread out is the jet across SAE features? Standard vs Matryoshka dictionaries.

Usage (in .venv-sae): python scripts/compare_splitting.py <sae_dir> [<sae_dir> ...]
For each SAE, month (its config "months") and hemisphere (|lat| >= 15): the anomaly
correlation of every feature with |V250| (node means removed, as in feature_fields.py);
how many features exceed 0.2 and 0.3; and how much of the |V250| anomaly variance the
top 1, 3 and 10 features explain together (least squares on their anomaly activations).
For a Matryoshka SAE it also gives the prefix group (first 128, 512, ...) of the top features.
Writes results/compare_splitting.json.
"""
import json, os, sys
import numpy as np, scipy.sparse as sp

ROOT = os.path.expanduser("~/graphcast-interp")
lat = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")[:, 0]
n_nodes = len(lat)
HEMI = {"NH": lat >= 15, "SH": lat <= -15}


def anom(X, T):
  """Remove each node's time mean; X is [T * m, k] with time-major rows."""
  X = X.reshape(T, -1, X.shape[-1])
  return (X - X.mean(0)).reshape(-1, X.shape[-1])


out = {}
for d in sys.argv[1:]:
  cfg = json.load(open(f"{d}/config.json"))
  prefixes = cfg.get("matryoshka_prefixes")
  name = os.path.basename(d.rstrip("/"))
  out[name] = {"matryoshka": bool(prefixes), "val_fvu": cfg["final"]["val_fvu"],
               "val_fvu_prefix": cfg["final"].get("val_fvu_prefix")}
  for m in cfg.get("months", [cfg["month"]]):
    fd = f"{d}/fields_{m}"
    A = sp.load_npz(f"{fd}/codes.npz").tocsr()
    ws = np.load(f"{fd}/fields_on_mesh.npz")["ws250"]
    T = ws.shape[0]
    for h, msk in HEMI.items():
      rows = np.flatnonzero(np.tile(msk, T))
      Ah = A[rows]
      y = anom(ws[:, msk].reshape(-1, 1).astype(np.float64), T)[:, 0]
      # per-feature anomaly correlation, sparse-friendly
      S = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), np.tile(np.arange(msk.sum()), T))), shape=(len(rows), msk.sum()))
      node_mean = (S.T @ Ah).toarray() / T
      var = np.asarray(Ah.multiply(Ah).sum(0)).ravel() - T * (node_mean ** 2).sum(0)
      c = np.asarray(Ah.T @ y).ravel() / np.sqrt(np.maximum(var, 1e-12) * (y ** 2).sum())
      order = np.argsort(-c)
      r2 = {}
      for n in (1, 3, 10):
        X = anom(Ah[:, order[:n]].toarray().astype(np.float64), T)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2[n] = float(1 - ((y - X @ beta) ** 2).sum() / (y ** 2).sum())
      rec = {"top5": [(int(i), round(float(c[i]), 3)) for i in order[:5]],
             "n_corr_gt_0.2": int((c > 0.2).sum()), "n_corr_gt_0.3": int((c > 0.3).sum()), "r2_top_n": r2}
      if prefixes:
        rec["top5_prefix_group"] = [int(next(p for p in prefixes if i < p)) for i in order[:5]]
      out[name][f"{m} {h}"] = rec
json.dump(out, open(f"{ROOT}/results/compare_splitting.json", "w"), indent=1)
for name, r in out.items():
  print(f"== {name}  (val FVU {r['val_fvu']:.3f}; prefixes {r['val_fvu_prefix']})")
  for k, v in r.items():
    if isinstance(v, dict) and "top5" in v:
      print(f"  {k:11s} top5 {v['top5']}  n>0.2 {v['n_corr_gt_0.2']:3d}  n>0.3 {v['n_corr_gt_0.3']:3d}  "
            f"R2 top1/3/10 {v['r2_top_n'][1]:.2f}/{v['r2_top_n'][3]:.2f}/{v['r2_top_n'][10]:.2f}"
            + (f"  groups {v['top5_prefix_group']}" if "top5_prefix_group" in v else ""))
