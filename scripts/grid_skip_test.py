"""Is the first-step drying carried by the grid-node skip path rather than the processor?

Usage: python scripts/grid_skip_test.py [month=2020-01]
GraphCast's decoder (mesh2grid) takes two inputs: the processor's mesh-node output and
the encoder's grid-node latents, which bypass the processor. On the held-out steps
(t from day 21) of drying_direction.py, run A (ERA5 t-6, ERA5 t) with the decoder's
inputs swapped for those of C (ERA5 t-6, GC t):
  grid    grid-node latents from C, processor output from A
  mesh    processor output from C, grid latents from A
  both    both from C (the decoder then sees exactly C's inputs)
and score the water offset (step TCWV change minus ERA5's analysis change) as before.
Writes results/grid_skip_test_<month>.json.
"""
import functools, json, os, sys, warnings
import jax, jax.numpy as jnp, numpy as np, pandas as pd
import physmetrics_weather.physics_metrics as pm
from weathernext.weathernext1_graph import graphcast
from gc_common import ROOT, NLAT, NLON, LAT1D, RES, N_MESH, RTAG, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
HOOK = {"mode": None, "mesh": None, "grid": None, "cap": None}
_orig_m2g = graphcast.GraphCast._run_mesh2grid_gnn


def _m2g(self, mesh, grid):
  HOOK["cap"] = (mesh, grid)
  if HOOK["mode"] in ("mesh", "both"):
    mesh = HOOK["mesh"].astype(mesh.dtype)
  if HOOK["mode"] in ("grid", "both"):
    grid = HOOK["grid"].astype(grid.dtype)
  return _orig_m2g(self, mesh, grid)


graphcast.GraphCast._run_mesh2grid_gnn = _m2g
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
tc = ckpt.task_config


@functools.partial(jax.jit, static_argnames="mode")
def run(i, t, f, mesh, grid, mode=None):
  HOOK.update(mode=mode, mesh=mesh, grid=grid)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  return pred, HOOK["cap"][0], HOOK["cap"][1]


def water(win, k, area):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return float((pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values * area).sum())


end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))
zm, zg = jnp.zeros((N_MESH, 1, 512), jnp.float32), jnp.zeros((NLAT * NLON, 1, 512), jnp.float32)
rows = []
for t in inits:
  E = stream_window(t - np.timedelta64(6, "h"), 2)           # t-12, t-6, t, t+6
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i0, t0, f0 = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i0, t0 * np.nan, f0, zm, zg)[0], 2)
  iA, tA, fA = one_step_split(tc, E, 1); iC, tC, fC = one_step_split(tc, C, 1)
  pA, mA, gA = run(iA, tA * np.nan, fA, zm, zg)
  pC, mC, gC = run(iC, tC * np.nan, fC, zm, zg)
  wE2, wC2 = water(E, 2, area), water(C, 2, area)
  era5 = (water(E, 3, area) - wE2) / wE2 * 100
  scratch = E.copy(deep=True)
  off = lambda p, base: (water(write_prediction(scratch, p, 3), 3, area) - base) / wE2 * 100 - era5
  rec = dict(init=str(t)[:13], hour=int(str(t)[11:13]), A=off(pA, wE2), C=off(pC, wC2),
             grid_latent_rel_diff=float(jnp.linalg.norm(gA - gC) / jnp.linalg.norm(gA)),
             mesh_latent_rel_diff=float(jnp.linalg.norm(mA - mC) / jnp.linalg.norm(mA)))
  for mode in ("grid", "mesh", "both"):
    rec[mode] = off(run(iA, tA * np.nan, fA, mC, gC, mode=mode)[0], wE2)
  rows.append(rec)
  print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

ms = lambda v: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
A, C = np.array([r["A"] for r in rows]), np.array([r["C"] for r in rows])
summary = {k: ms([r[k] for r in rows]) for k in ("A", "C", "grid", "mesh", "both", "grid_latent_rel_diff", "mesh_latent_rel_diff")}
for k in ("grid", "mesh", "both"):
  summary[f"{k}_frac_gap_removed"] = ms((np.array([r[k] for r in rows]) - A) / (C - A).mean())
summary["by_hour"] = {h: {k: ms([r[k] for r in rows if r["hour"] == h]) for k in ("A", "C", "grid", "mesh", "both")} for h in (0, 6, 12, 18)}
json.dump(dict(summary=summary, rows=rows), open(f"{ROOT}/results/grid_skip_test_{month}{RTAG}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "by_hour"}, indent=1))
for h, v in summary["by_hour"].items():
  print(h, {k: round(x["mean"], 3) for k, x in v.items()})
