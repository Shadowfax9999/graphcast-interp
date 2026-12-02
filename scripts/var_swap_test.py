"""Which input variables, through the grid-node skip path, drive the first-step drying?

Usage: python scripts/var_swap_test.py [month=2020-01]
Check: grid-node latents are a per-column function of the inputs (grid2mesh has one
message-passing step, edges only grid -> mesh, include_sent_messages_in_node_update=False),
tested by nudging specific humidity at t in one column and counting which grid
latents change.
Test, on the held-out steps of grid_skip_test.py (t from day 21): A = (ERA5 t-6, ERA5 t),
C = (ERA5 t-6, GC t). For each variable group, take A's inputs, replace that group at
time t only with C's, compute the grid-node latents of those inputs, and run A with
only its grid-node latents swapped for them (processor and everything else from A).
Score the water offset as before and the share of the A -> C gap removed; "all"
swaps every state variable at t (equals grid_skip_test's grid swap).
Writes results/var_swap_test_<month>.json.
"""
import functools, json, os, sys, warnings
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray
import physmetrics_weather.physics_metrics as pm
from weathernext.weathernext1_graph import graphcast
from gc_common import ROOT, NLAT, NLON, LAT1D, RES, N_MESH, RTAG, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
month = sys.argv[1] if len(sys.argv) > 1 else "2020-01"
GROUPS = {"q": ["specific_humidity"], "T": ["temperature"], "z": ["geopotential"],
          "uv": ["u_component_of_wind", "v_component_of_wind"], "w": ["vertical_velocity"],
          "msl": ["mean_sea_level_pressure"], "t2m": ["2m_temperature"],
          "uv10": ["10m_u_component_of_wind", "10m_v_component_of_wind"], "tp6h": ["total_precipitation_6hr"]}
GROUPS["all"] = sum(GROUPS.values(), [])
HOOK = {"grid": None, "swap": False, "cap": None}
_orig_m2g = graphcast.GraphCast._run_mesh2grid_gnn


def _m2g(self, mesh, grid):
  HOOK["cap"] = (mesh, grid)
  if HOOK["swap"]:
    grid = HOOK["grid"].astype(grid.dtype)
  return _orig_m2g(self, mesh, grid)


graphcast.GraphCast._run_mesh2grid_gnn = _m2g
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())
tc = ckpt.task_config


@functools.partial(jax.jit, static_argnames="swap")
def run(i, t, f, grid, swap=False):
  HOOK.update(grid=grid, swap=swap)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  return pred, HOOK["cap"][0], HOOK["cap"][1]


def water(win, k, area):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return float((pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values * area).sum())


def swap_at_t(iA, iC, names):
  out = iA.copy()
  for v in names:
    out[v] = xarray.concat([iA[v].isel(time=slice(0, -1)), iC[v].isel(time=[-1])], dim="time")
  return out


zg = jnp.zeros((NLAT * NLON, 1, 512), jnp.float32)
end = np.datetime64((pd.Timestamp(f"{month}-01") + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(np.datetime64(f"{month}-21T00"), end, np.timedelta64(6, "h"))

# ---- per-column check ----
E = stream_window(inits[0] - np.timedelta64(6, "h"), 2)
iA, tA, fA = one_step_split(tc, E, 1)
_, mA, gA = run(iA, tA * np.nan, fA, zg)
nudged = iA.copy()
q = nudged.specific_humidity.copy()
q[dict(time=-1, lat=90, lon=180)] = q[dict(time=-1, lat=90, lon=180)] * 1.1     # +10% q at t, one column (0N, 180E)
nudged["specific_humidity"] = q
_, mN, gN = run(nudged, tA * np.nan, fA, zg)
gdiff = np.abs(np.asarray(gN - gA)).max(axis=(1, 2))
mdiff = np.abs(np.asarray(mN - mA)).max(axis=(1, 2))
changed = np.flatnonzero(gdiff > 0)
check = dict(grid_nodes_changed=int(len(changed)), grid_node_index=[int(x) for x in changed[:5]],
             expected_index=int((NLAT // 2) * NLON + NLON // 2), mesh_nodes_changed=int((mdiff > 0).sum()))
print("per-column check:", check, flush=True)

# ---- variable swaps ----
rows = []
for t in inits:
  E = stream_window(t - np.timedelta64(6, "h"), 2)
  area = pm.get_grid_cell_area(E, lat_name="lat", lon_name="lon").values
  i0, t0, f0 = one_step_split(tc, E, 0)
  C = write_prediction(E.copy(deep=True), run(i0, t0 * np.nan, f0, zg)[0], 2)
  iA, tA, fA = one_step_split(tc, E, 1); iC, tC, fC = one_step_split(tc, C, 1)
  pA, _, _ = run(iA, tA * np.nan, fA, zg); pC, _, _ = run(iC, tC * np.nan, fC, zg)
  wE2, wC2 = water(E, 2, area), water(C, 2, area)
  era5 = (water(E, 3, area) - wE2) / wE2 * 100
  scratch = E.copy(deep=True)
  off = lambda p, base: (water(write_prediction(scratch, p, 3), 3, area) - base) / wE2 * 100 - era5
  rec = dict(init=str(t)[:13], hour=int(str(t)[11:13]), A=off(pA, wE2), C=off(pC, wC2))
  for name, names in GROUPS.items():
    _, _, gS = run(swap_at_t(iA, iC, names), tA * np.nan, fA, zg)
    rec[name] = off(run(iA, tA * np.nan, fA, gS, swap=True)[0], wE2)
  rows.append(rec)
  print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

ms = lambda v: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
A, C = np.array([r["A"] for r in rows]), np.array([r["C"] for r in rows])
summary = dict(check=check, A=ms(A), C=ms(C))
for name in GROUPS:
  o = np.array([r[name] for r in rows])
  summary[name] = dict(offset=ms(o), frac_gap_removed=ms((o - A) / (C - A).mean()))
summary["sum_of_single_groups_frac"] = float(sum(summary[n]["frac_gap_removed"]["mean"] for n in GROUPS if n != "all"))
summary["by_hour_frac"] = {h: {n: float(np.mean([(r[n] - r["A"]) for r in rows if r["hour"] == h]) / (C - A).mean()) for n in GROUPS} for h in (0, 6, 12, 18)}
json.dump(dict(summary=summary, rows=rows), open(f"{ROOT}/results/var_swap_test_{month}{RTAG}.json", "w"), indent=1)
print(f"A {summary['A']['mean']:+.3f}  C {summary['C']['mean']:+.3f}")
for n in GROUPS:
  print(f"  {n:5s} offset {summary[n]['offset']['mean']:+.3f}±{summary[n]['offset']['se']:.3f}   gap removed "
        f"{100 * summary[n]['frac_gap_removed']['mean']:+6.1f}% ± {100 * summary[n]['frac_gap_removed']['se']:.1f}")
print("sum of single groups:", round(100 * summary["sum_of_single_groups_frac"], 1), "%")
for h, v in summary["by_hour_frac"].items():
  print(h, {n: round(100 * x, 1) for n, x in v.items()})
