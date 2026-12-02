"""PhysMetrics.Weather conservation and balance metrics on base and SAE-edited rollouts.

Usage: python scripts/rollout_physmetrics.py <sae_dir> <feature> <control_feature> [n_steps=20]
Same rollouts as rollout_balance.py (13 inits, 00Z Jan 1, 3, ..., 25 2020; base,
pulse_x0, pulse_x4, sust_x0, ctrl_pulse_x4), plus the ERA5 truth over the same
window. At every lead (0 = the analysis the rollout starts from, then 6..120 h) the
physmetrics_weather functions give global dry-air mass (Eg), water mass (kg), total
energy (J), and the 500 hPa geostrophic and 500/850 hPa hydrostatic imbalance RMSE.
Surface pressure is derived from MSL and orography with physmetrics'
derive_surface_pressure, as its pipeline does for any model without surface pressure
(GraphCast predicts none), so dry-mass drift here is drift in that derived pressure.
Drift (%/day) is computed as physmetrics' pipeline does: linear slope over the
model leads, relative to the first lead's value.
"""
import json, os, sys, time, warnings
import jax, jax.numpy as jnp, numpy as np
import physmetrics_weather.physics_metrics as pm
import sae_splice
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, rollout, stream_window

warnings.filterwarnings("ignore")
d, feat, ctrl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 20
sae_splice.install(d, feat)
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())


@jax.jit
def step(i, t, f, alpha):
  sae_splice.reset(alpha)
  return forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]


ones = jnp.ones(sae_splice.SAE["n_features"], jnp.float32)
off, x4, c4 = sae_splice.alpha_for(feat, 0.0), sae_splice.alpha_for(feat, 4.0), sae_splice.alpha_for(ctrl, 4.0)
conds = {"base": [ones] * N, "pulse_x0": [off] + [ones] * (N - 1), "pulse_x4": [x4] + [ones] * (N - 1),
         "sust_x0": [off] * N, "ctrl_pulse_x4": [c4] + [ones] * (N - 1)}


def metrics(win, k, area):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  dry, water, energy = pm.compute_conservation_scalars(ds, ps, area, z_sfc=ds.geopotential_at_surface)
  return dict(dry_Eg=float(dry), water_kg=float(water), energy_J=float(energy),
              geo_rmse=float(pm.compute_geostrophic_imbalance(ds, area, lat_name="lat", lon_name="lon")),
              hydro_rmse=float(pm.compute_hydrostatic_imbalance(ds, area, lat_name="lat")))


inits = [np.datetime64(f"2020-01-{d_:02d}T00") for d_ in range(1, 27, 2)]
log = open(f"{ROOT}/results/physmetrics_{feat}.jsonl", "w")
t0 = time.perf_counter()
for init in inits:
  truth = stream_window(init, N)
  area = pm.get_grid_cell_area(truth, lat_name="lat", lon_name="lon")
  runs = {"era5": truth}
  for name, alphas in conds.items():
    runs[name] = rollout(step, ckpt.task_config, truth.copy(deep=True), [(a,) for a in alphas])
  for name, win in runs.items():
    for s in range(N + 1):            # window index 1 = analysis (lead 0), s + 1 = lead 6 * s
      log.write(json.dumps(dict(init=str(init)[:13], cond=name, lead_h=6 * s, **metrics(win, s + 1, area))) + "\n")
  log.flush()
  print(f"{str(init)[:13]} done, {time.perf_counter() - t0:.0f} s", flush=True)
