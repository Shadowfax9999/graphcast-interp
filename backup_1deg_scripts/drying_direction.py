"""Find the processor direction that separates an ERA5 state from GraphCast's own state, and patch it.

Usage: python scripts/drying_direction.py [month=2020-01]
For each 6 h step t -> t+6 (t from Jan 1 06Z): two one-step runs that differ only in
the later input,
  A  (ERA5 t-6, ERA5 t)   the usual first step: dries ~0.29% beyond ERA5's analysis
  C  (ERA5 t-6, GC t)     GC t = GraphCast's own 6 h forecast of t: dries ~0.09%
and mesh-node activations after processor steps 4, 8, 12, 16 (same numbering as
before: k = after step k) with delta = act_A - act_C.
Pass 1 (t < day 21): mean delta per layer, globally ([512], one direction) and per
node ([10242, 512]).
Pass 2 (t >= day 21, held out): run A again with, at one layer L,
  full     A's layer-L state replaced by C's (upper bound for that layer)
  node     x - mean_delta_L(node)
  global   x - mean_delta_L                 (one direction)
  random   x - (random unit vector * ||mean_delta_L||)   control
and score the water offset (step TCWV change minus ERA5's analysis change), the
fraction of the A -> C offset gap removed, and z500 RMSE vs ERA5 at +6 h.
Writes results/drying_direction_<month>.json and the directions to
results/drying_direction_<month>.npz.
"""
import functools, json, os, sys, time, warnings
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray_jax
import physmetrics_weather.physics_metrics as pm
from weathernext.utils.legacy import deep_typed_graph_net as dtgn
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
LAYERS = (4, 8, 12, 16)

# ---- processor hook: capture all steps, optionally patch one ----
HOOK = {"step": 0, "cap": [], "layer": None, "mode": None, "payload": None}
_orig_process, _orig_step = dtgn.DeepTypedGraphNet._process, dtgn.DeepTypedGraphNet._process_step
is_proc = lambda m: m.module_name.split("/")[-1] == "mesh_gnn"


def _patch(x):
  if HOOK["mode"] == "replace":
    return HOOK["payload"][:, None, :].astype(x.dtype)
  if HOOK["mode"] == "shift":
    return (x.astype(jnp.float32) + HOOK["payload"][:, None, :]).astype(x.dtype)
  return x


def _process(self, g0, nets):
  if is_proc(self):
    HOOK["cap"].append(g0.nodes["mesh_nodes"].features)
  return _orig_process(self, g0, nets)


def _process_step(self, net, g):
  out = _orig_step(self, net, g)
  if is_proc(self):
    HOOK["step"] += 1
    if HOOK["step"] == HOOK["layer"]:
      n = out.nodes["mesh_nodes"]
      out = out._replace(nodes={**out.nodes, "mesh_nodes": n._replace(features=_patch(n.features))})
    HOOK["cap"].append(out.nodes["mesh_nodes"].features)
  return out


dtgn.DeepTypedGraphNet._process, dtgn.DeepTypedGraphNet._process_step = _process, _process_step
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
tc = ckpt.task_config


@functools.partial(jax.jit, static_argnames=("layer", "mode"))
def run(i, t, f, payload, layer=None, mode=None):
  HOOK.update(step=0, cap=[], layer=layer, mode=mode, payload=payload)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  acts = jnp.stack([HOOK["cap"][k][:, 0, :] for k in LAYERS]).astype(jnp.float32)
  return pred, acts


def water(win, k, area):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return float((pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values * area).sum())


start = np.datetime64(f"{month}-01T06")
end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(start, end, np.timedelta64(6, "h"))
held_out = np.datetime64(f"{month}-21T00")
dummy = jnp.zeros((10242, 512), jnp.float32)
w_lat = np.cos(np.deg2rad(np.arange(-90, 91, 1.0)))[:, None] * np.ones((1, 360))


def setup(t):
  E = stream_window(t - np.timedelta64(6, "h"), 2)           # times t-12, t-6, t, t+6 = index 0..3
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i, tt, f = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i, tt * np.nan, f, dummy)[0], 2)   # GC(t) from ERA5 (t-12, t-6)
  return E, C, area


def score(pred, E, scratch, area, wE2, era5_change):
  write_prediction(scratch, pred, 3)
  z = scratch.geopotential.sel(level=500).isel(batch=0, time=3).values / 9.80665
  zt = E.geopotential.sel(level=500).isel(batch=0, time=3).values / 9.80665
  return dict(offset=(water(scratch, 3, area) - wE2) / wE2 * 100 - era5_change,
              rmse_z500=float(np.sqrt(((z - zt) ** 2 * w_lat).sum() / w_lat.sum())))


# ---- pass 1: mean ERA5-minus-GC difference per layer ----
t0 = time.perf_counter()
sum_node = np.zeros((len(LAYERS), 10242, 512)); n_train = 0
per_init_mean = []
for t in inits[inits < held_out]:
  E, C, area = setup(t)
  iA, tA, fA = one_step_split(tc, E, 1); iC, tC, fC = one_step_split(tc, C, 1)
  _, aA = run(iA, tA * np.nan, fA, dummy); _, aC = run(iC, tC * np.nan, fC, dummy)
  d = np.asarray(aA) - np.asarray(aC)                       # [L, n, 512]
  sum_node += d; n_train += 1
  per_init_mean.append(d.mean(1))
mean_node = sum_node / n_train                               # [L, n, 512]
mean_glob = mean_node.mean(1)                                # [L, 512]
pim = np.array(per_init_mean)                                # [T, L, 512]
cos_consistency = [float(np.mean([np.dot(pim[a, l], mean_glob[l]) / (np.linalg.norm(pim[a, l]) * np.linalg.norm(mean_glob[l])) for a in range(len(pim))]))
                   for l in range(len(LAYERS))]
print(f"pass 1: {n_train} steps in {time.perf_counter() - t0:.0f} s; per-step cosine with the mean direction:",
      dict(zip(LAYERS, np.round(cos_consistency, 3))), flush=True)

# ---- pass 2: held-out steps ----
rng = np.random.default_rng(0)
rand_dirs = rng.standard_normal((len(LAYERS), 512)); rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
rows = []
for t in inits[inits >= held_out]:
  E, C, area = setup(t)
  scratch = E.copy(deep=True)
  wE2 = water(E, 2, area); era5_change = (water(E, 3, area) - wE2) / wE2 * 100
  iA, tA, fA = one_step_split(tc, E, 1); iC, tC, fC = one_step_split(tc, C, 1)
  pA, aA = run(iA, tA * np.nan, fA, dummy); pC, aC = run(iC, tC * np.nan, fC, dummy)
  aA, aC = np.asarray(aA), np.asarray(aC)
  d = aA - aC
  rec = dict(init=str(t)[:13], hour=int(str(t)[11:13]), A=score(pA, E, scratch, area, wE2, era5_change))
  write_prediction(scratch, pC, 3)
  wC2 = water(C, 2, area)
  rec["C"] = dict(offset=(water(scratch, 3, area) - wC2) / wE2 * 100 - era5_change)
  for l, L in enumerate(LAYERS):
    g = mean_glob[l]
    resid_node, resid_glob = d[l] - mean_node[l], d[l] - g
    rec[f"L{L}_var_explained"] = dict(node=float(1 - (resid_node ** 2).sum() / (d[l] ** 2).sum()),
                                      glob=float(1 - (resid_glob ** 2).sum() / (d[l] ** 2).sum()),
                                      delta_rel_norm=float(np.linalg.norm(d[l]) / np.linalg.norm(aA[l])))
    for name, mode, payload in [("full", "replace", aC[l]), ("node", "shift", -mean_node[l]),
                                ("global", "shift", -np.broadcast_to(g, (10242, 512))),
                                ("random", "shift", -np.broadcast_to(rand_dirs[l] * np.linalg.norm(g), (10242, 512)))]:
      p, _ = run(iA, tA * np.nan, fA, jnp.asarray(payload, jnp.float32), layer=L, mode=mode)
      rec[f"L{L}_{name}"] = score(p, E, scratch, area, wE2, era5_change)
  rows.append(rec)
  print(f"{rec['init']} A {rec['A']['offset']:+.3f} C {rec['C']['offset']:+.3f} " +
        " ".join(f"L{L}:{rec[f'L{L}_full']['offset']:+.3f}/{rec[f'L{L}_node']['offset']:+.3f}/{rec[f'L{L}_global']['offset']:+.3f}" for L in LAYERS), flush=True)

summary = {"n_train": n_train, "n_test": len(rows), "cos_consistency": dict(zip(map(str, LAYERS), cos_consistency)),
           "global_dir_norm": {str(L): float(np.linalg.norm(mean_glob[l])) for l, L in enumerate(LAYERS)}}
ms = lambda v: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
A_off, C_off = np.array([r["A"]["offset"] for r in rows]), np.array([r["C"]["offset"] for r in rows])
summary["A"], summary["C"] = ms(A_off), ms(C_off)
summary["A_rmse_z500"] = ms([r["A"]["rmse_z500"] for r in rows])
for L in LAYERS:
  summary[f"L{L}_var_explained"] = {k: ms([r[f"L{L}_var_explained"][k] for r in rows]) for k in ("node", "glob", "delta_rel_norm")}
  for name in ("full", "node", "global", "random"):
    off = np.array([r[f"L{L}_{name}"]["offset"] for r in rows])
    summary[f"L{L}_{name}"] = dict(offset=ms(off), frac_gap_removed=ms((off - A_off) / (C_off - A_off).mean()),
                                   rmse_z500=ms([r[f"L{L}_{name}"]["rmse_z500"] for r in rows]))
np.savez(f"{ROOT}/results/drying_direction_{month}.npz", mean_glob=mean_glob, mean_node=mean_node.astype(np.float32), layers=np.array(LAYERS))
json.dump(dict(summary=summary, rows=rows), open(f"{ROOT}/results/drying_direction_{month}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
