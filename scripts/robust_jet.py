"""Does the shared jet feature recur across SAE seeds and layers? Pick candidates to test.

Usage (in .venv-sae): python scripts/robust_jet.py <reference_sae> <ref_features e.g. 42,55> <sae_dir> [<sae_dir> ...]
For every SAE (reference included): |V250| anomaly corr of every feature in each of the four
(month, hemisphere) cells of its config's months; the "shared jet" candidates are the two
features with the highest minimum corr over the four cells. Also the best feature per cell, the
candidates' density, their index (= prefix group in a Matryoshka SAE), and, for SAEs on the
reference's layer, the decoder cosine of their closest features to each reference feature. A
control per SAE: random feature with max |corr| < 0.03 and density within 0.5-2x the first
candidate's (widened to 0.25-4x and 0.05 if needed), plus 5 more from the same window
("controls"). Writes results/robust_jet.json.
"""
import json, os, sys
import numpy as np, scipy.sparse as sp

ROOT = os.path.expanduser("~/graphcast-interp")
lat = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")[:, 0]
n_nodes = len(lat)
HEMI = {"NH": lat >= 15, "SH": lat <= -15}
ref, ref_feats = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
dirs = [ref] + [d for d in sys.argv[3:] if d != ref]


def cell_corr(A, ws, T, msk):
  rows = np.flatnonzero(np.tile(msk, T)); Ah = A[rows]
  y = ws[:, msk].astype(np.float64); y = (y - y.mean(0)).ravel()
  S = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), np.tile(np.arange(msk.sum()), T))), shape=(len(rows), msk.sum()))
  node_mean = (S.T @ Ah).toarray() / T
  var = np.asarray(Ah.multiply(Ah).sum(0)).ravel() - T * (node_mean ** 2).sum(0)
  return np.asarray(Ah.T @ y).ravel() / np.sqrt(np.maximum(var, 1e-12) * (y ** 2).sum())


refW = np.load(f"{ref}/sae_weights.npz")["dec_w"]
ref_layer = json.load(open(f"{ref}/config.json"))["layer_prefix"]
out = {}
for d in dirs:
  cfg = json.load(open(f"{d}/config.json"))
  name = os.path.basename(d.rstrip("/"))
  cells, dens = {}, []
  for m in cfg["months"]:
    fd = f"{d}/fields_{m}"
    A = sp.load_npz(f"{fd}/codes.npz").tocsr()
    ws = np.load(f"{fd}/fields_on_mesh.npz")["ws250"]
    for h, msk in HEMI.items():
      cells[f"{m} {h}"] = cell_corr(A, ws, ws.shape[0], msk)
    dens.append(np.load(f"{fd}/feature_stats.npz")["density"])
  C = np.stack(list(cells.values())); dens = np.mean(dens, 0)
  mn = C.min(0)
  cand = [int(i) for i in np.argsort(-mn)[:2]]
  desc = lambda i: {"feature": int(i), "min_corr": round(float(mn[i]), 3), "density": round(float(dens[i]), 3),
                    **{k: round(float(v[i]), 3) for k, v in cells.items()}}
  rec = {"layer": cfg["layer_prefix"], "seed": cfg.get("seed"), "matryoshka": bool(cfg.get("matryoshka_prefixes")),
         "val_fvu": cfg["final"]["val_fvu"], "shared": [desc(i) for i in cand],
         "best_per_cell": {k: desc(int(np.argmax(v))) for k, v in cells.items()}}
  if cfg["layer_prefix"] == ref_layer:
    W = np.load(f"{d}/sae_weights.npz")["dec_w"]
    rec["closest_to_ref"] = {str(f): [(int(i), round(float(c), 3)) for i, c in
                                      zip(np.argsort(-(W @ refW[f]))[:3], np.sort(-(W @ refW[f]))[:3] * -1)] for f in ref_feats}
  rng = np.random.default_rng(0)
  for lo, hi, cut in ((0.5, 2.0, 0.03), (0.25, 4.0, 0.05)):
    ok = (np.abs(C).max(0) < cut) & (dens > lo * dens[cand[0]]) & (dens < hi * dens[cand[0]])
    if ok.any():
      break
  rec["control"] = int(rng.choice(np.flatnonzero(ok))) if ok.any() else None
  rest = np.setdiff1d(np.flatnonzero(ok), [rec["control"]])   # extra controls, same window
  rec["controls"] = [rec["control"]] + [int(c) for c in np.random.default_rng(1).choice(rest, min(5, len(rest)), replace=False)] if ok.any() else []
  rec["control_window"] = [lo, hi, cut]
  out[name] = rec
json.dump(out, open(f"{ROOT}/results/robust_jet.json", "w"), indent=1)
for name, r in out.items():
  print(f"== {name} (val FVU {r['val_fvu']:.3f}) control {r['control']}")
  for s in r["shared"]:
    print("   shared", s)
  if "closest_to_ref" in r:
    print("   closest to ref", r["closest_to_ref"])
  print("   best per cell", {k: (v["feature"], v[k]) for k, v in r["best_per_cell"].items()})
