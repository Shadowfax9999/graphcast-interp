"""Can the first-step water error be read out of GraphCast's processor, and which SAE features track it?

Usage (in .venv-sae): python scripts/probe_deficit.py <sae_dir> [month=2020-01]
Targets per mesh node and init (from water_deficit.py): the +6 h TCWV error and its
850 hPa humidity part. Linear ridge probes from the saved layer 4/8/12/16 node
embeddings, and from a baseline of the node's own input humidity (q at 13 levels +
TCWV at the init time), fitted on Jan 1-23, lambda picked on Jan 24-27, scored (R^2)
on Jan 28-31. Two scores: raw target, and target minus each node's train-period mean
(so knowing *where* you are is not enough). Then per-feature correlations of the
layer-k SAE codes with the targets, raw and node-anomaly, with a time-shuffle null.
"""
import glob, json, os, sys
import numpy as np, scipy.sparse as sp, xarray

ROOT = os.path.expanduser("~/graphcast-interp")
d = sys.argv[1]
month = sys.argv[2] if len(sys.argv) > 2 else "2020-01"
cfg = json.load(open(f"{d}/config.json"))
T = np.load(f"{ROOT}/results/water_deficit_{month}_mesh.npz")
inits = list(T["inits"])
lev = json.loads(open(f"{ROOT}/results/water_deficit_{month}.jsonl").readline())["levels"]
targets = {"tcwv_err": T["err_total"], "q850_err": T["hum_by_level"][:, lev.index(850)]}
n_t, n_nodes = targets["tcwv_err"].shape
split = np.array(["train" if i < f"{month}-24" else "val" if i < f"{month}-28" else "test" for i in inits])
node_mean = {k: v[split == "train"].mean(0) for k, v in targets.items()}

# baseline features: the node's input humidity at the init time
ml = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")
ilat, ilon = np.rint(ml[:, 0] + 90).astype(int), np.rint(np.mod(ml[:, 1], 360)).astype(int) % 360
base_X = []
for i in inits:
  ds = xarray.load_dataset(f"{ROOT}/data/era5_1deg_stream/{i}.nc")
  q = ds.specific_humidity.transpose("level", "lat", "lon").values[:, ilat, ilon].T * 1e3   # g/kg
  base_X.append(np.concatenate([q, q.sum(1, keepdims=True)], 1))
base_X = np.array(base_X, np.float32)


def load_layer(L):
  return np.array([np.load(f"{ROOT}/activations/{month}/layer{L:04d}_{i}.npy") for i in inits], np.float32)


def ridge_r2(X):
  """X [n_t, n_nodes, d]. Returns {target: (raw R2, anomaly R2)} on the test split."""
  mu, sd = X[split == "train"].reshape(-1, X.shape[-1]).mean(0), X[split == "train"].reshape(-1, X.shape[-1]).std(0) + 1e-6
  Z = lambda s: np.concatenate([(X[split == s].reshape(-1, X.shape[-1]) - mu) / sd, np.ones((int((split == s).sum()) * n_nodes, 1))], 1).astype(np.float64)
  Ztr, Zva, Zte = Z("train"), Z("val"), Z("test")
  A = Ztr.T @ Ztr
  out = {}
  for name, y in targets.items():
    res = []
    for anom in (False, True):
      yy = (y - node_mean[name]) if anom else y
      ytr, yva, yte = (yy[split == s].ravel() for s in ("train", "val", "test"))
      b = Ztr.T @ ytr
      best = max(((1 - ((Zva @ np.linalg.solve(A + lam * len(ytr) * np.eye(len(A)), b) - yva) ** 2).mean() / yva.var(), lam)
                  for lam in (1e-6, 1e-4, 1e-2, 1e0)))
      wv = np.linalg.solve(A + best[1] * len(ytr) * np.eye(len(A)), b)
      res.append(float(1 - ((Zte @ wv - yte) ** 2).mean() / yte.var()))
    out[name] = res
  return out


probe = {"input humidity (baseline)": ridge_r2(base_X)}
for L in (4, 8, 12, 16):
  probe[f"layer {L}"] = ridge_r2(load_layer(L))
for k, v in probe.items():
  print(f"{k:28s} " + "  ".join(f"{t}: R2 raw {r[0]:+.3f} anom {r[1]:+.3f}" for t, r in v.items()), flush=True)

# SAE features vs the targets
A = sp.load_npz(f"{d}/fields_{month}/codes.npz").tocsc()
assert A.shape[0] == n_t * n_nodes
F = A.shape[1]
node_of = np.tile(np.arange(n_nodes), n_t)
S = sp.csr_matrix((np.ones(n_t * n_nodes), (np.arange(n_t * n_nodes), node_of)), shape=(n_t * n_nodes, n_nodes))
sa, sa2 = np.asarray(A.sum(0)).ravel(), np.asarray(A.multiply(A).sum(0)).ravel()
var_raw = sa2 - sa ** 2 / A.shape[0]
var_anom = sa2 - n_t * (((S.T @ A).toarray() / n_t) ** 2).sum(0)
dens = np.asarray((A > 0).sum(0)).ravel() / A.shape[0]


def corr(y, anom):
  y = y.astype(np.float64)
  y = (y - y.mean(0)) if anom else (y - y.mean())
  return (A.T @ y.ravel()) / np.sqrt(np.maximum(var_anom if anom else var_raw, 1e-12) * (y ** 2).sum())


rng = np.random.default_rng(0)
feats = {}
for name, y in targets.items():
  for anom in (False, True):
    c = corr(y, anom)
    null = [np.abs(corr(y[rng.permutation(n_t)], anom)).max() for _ in range(20)] if anom else [np.nan]
    top = np.argsort(-np.abs(c))[:8]
    key = f"{name}_{'anom' if anom else 'raw'}"
    feats[key] = dict(null_max=float(np.nanmax(null)), n_beat_null=int((np.abs(c) > np.nanmax(null)).sum()) if anom else None,
                      top=[(int(f), round(float(c[f]), 3), round(float(dens[f]), 4)) for f in top])
    print(key, json.dumps(feats[key]), flush=True)
json.dump(dict(probe=probe, features=feats), open(f"{ROOT}/results/probe_deficit_{month}.json", "w"), indent=1)
