"""Relate SAE features to z500, 250 hPa wind speed and latitude, for one month.

Usage (in .venv-sae): python scripts/feature_fields.py <sae_dir> [month=SAE training month]
Encodes every activation file of the SAE's layer and month, samples the ERA5 fields
at each mesh node (nearest 1 deg grid point, at the init time, i.e. the last input
time of the step), and computes per feature:
  raw_corr_*   corr(activation, field) over all nodes and times. Dominated by
               geography: a feature that only fires in the Arctic correlates with lat.
  anom_corr_*  corr after removing each node's time mean from both activation and
               field. This is the one that asks "does the feature follow the weather
               at a fixed place", e.g. jet strength there.
Null for anom_corr: the field's time steps are shuffled (whole global snapshots, so
spatial structure is kept, temporal match broken) and the max |anom_corr| over all
features is recorded, 20 times. Codes are saved sparse for plotting.
"""
import glob, json, os, sys
import numpy as np, scipy.sparse as sp, torch, xarray
from graphcast_interpretability.model import SAE

ROOT = os.path.expanduser("~/graphcast-interp")
d = sys.argv[1]
cfg = json.load(open(f"{d}/config.json"))
month = sys.argv[2] if len(sys.argv) > 2 else cfg["month"]
model = SAE(d_in=cfg["d_in"], latent=cfg["latent"], k_active=cfg["k"], k_aux=cfg["k_aux"])
model.load_state_dict(torch.load(f"{d}/sae_final.pt", map_location="cpu")["model_state"])
model = model.cuda().eval()

latlon = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")
lat, lon = latlon[:, 0], latlon[:, 1]
ilat = np.rint(lat + 90).astype(int)                  # 1 deg grid, lat ascending from -90
ilon = np.rint(np.mod(lon, 360)).astype(int) % 360
n_nodes, F = len(lat), cfg["latent"]

files = sorted(glob.glob(f"{ROOT}/activations/{month}/{cfg['layer_prefix']}*.npy"))
inits = [f.split("_")[-1][:13] for f in files]
T = len(files)
rows, cols, vals = [], [], []
fields = {"z500": np.zeros((T, n_nodes), np.float32), "ws250": np.zeros((T, n_nodes), np.float32)}
with torch.no_grad():
  for t, (f, init) in enumerate(zip(files, inits)):
    _, code, _ = model(torch.from_numpy(np.load(f).astype(np.float32)).cuda())
    nz = code.nonzero(as_tuple=True)
    rows.append((nz[0] + t * n_nodes).cpu().numpy()); cols.append(nz[1].cpu().numpy())
    vals.append(code[nz].cpu().numpy())
    ds = xarray.load_dataset(f"{ROOT}/data/era5_1deg_stream/{init}.nc")
    fields["z500"][t] = ds.geopotential.sel(level=500).values[ilat, ilon] / 9.80665   # gpm
    u = ds.u_component_of_wind.sel(level=250).values; v = ds.v_component_of_wind.sel(level=250).values
    fields["ws250"][t] = np.hypot(u, v)[ilat, ilon]
A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(T * n_nodes, F))
print("codes", A.shape, "nnz", A.nnz, "per token", A.nnz / A.shape[0])

node_of = np.tile(np.arange(n_nodes), T)
S = sp.csr_matrix((np.ones(T * n_nodes, np.float32), (np.arange(T * n_nodes), node_of)), shape=(T * n_nodes, n_nodes))
sum_a = np.asarray(A.sum(0)).ravel()
sum_a2 = np.asarray(A.multiply(A).sum(0)).ravel()
N = T * n_nodes
node_mean_a = (S.T @ A).toarray() / T                  # [n_nodes, F]
var_a_raw = sum_a2 - sum_a ** 2 / N
var_a_anom = sum_a2 - T * (node_mean_a ** 2).sum(0)


def corr(x, anom):
  x = x.ravel().astype(np.float64)
  if anom:
    xa = (x.reshape(T, n_nodes) - x.reshape(T, n_nodes).mean(0)).ravel()
    return (A.T @ xa) / np.sqrt(np.maximum(var_a_anom, 1e-12) * (xa ** 2).sum())
  xc = x - x.mean()
  return (A.T @ xc) / np.sqrt(np.maximum(var_a_raw, 1e-12) * (xc ** 2).sum())


fields_all = dict(fields, lat=np.tile(lat, (T, 1)), abslat=np.tile(np.abs(lat), (T, 1)))
out = {"density": np.asarray((A > 0).sum(0)).ravel() / N}
for name, x in fields_all.items():
  out[f"raw_corr_{name}"] = corr(x, anom=False)
  if name in fields:
    out[f"anom_corr_{name}"] = corr(x, anom=True)

rng = np.random.default_rng(0)
null = {}
for name, x in fields.items():
  null[name] = [float(np.abs(corr(x[rng.permutation(T)], anom=True)).max()) for _ in range(20)]

sae_out = f"{d}/fields_{month}"
os.makedirs(sae_out, exist_ok=True)
np.savez(f"{sae_out}/feature_stats.npz", **out, node_mean_a=node_mean_a.astype(np.float32))
sp.save_npz(f"{sae_out}/codes.npz", A)
np.savez(f"{sae_out}/fields_on_mesh.npz", inits=np.array(inits), **fields)

summary = {"T": T, "n_nodes": n_nodes, "null_max_abs_anom_corr": {k: [float(np.median(v)), float(max(v))] for k, v in null.items()}}
for key in ["anom_corr_ws250", "anom_corr_z500", "raw_corr_abslat", "raw_corr_ws250"]:
  c = out[key]
  top = np.argsort(-c)[:5]; bot = np.argsort(c)[:5]
  summary[key] = {"top": [(int(i), round(float(c[i]), 3), float(out["density"][i])) for i in top],
                  "bottom": [(int(i), round(float(c[i]), 3), float(out["density"][i])) for i in bot],
                  "n_abs_gt_null_max": int((np.abs(c) > max(null[key.split("_")[-1]])).sum()) if key.startswith("anom") else None}
json.dump(summary, open(f"{sae_out}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
