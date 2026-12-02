"""Where does a feature edit change column water, and does it match GraphCast's own early water loss?

Usage: python scripts/water_maps.py <sae_dir> <feature> <control_feature> [n_steps=4]
Short rollouts (13 inits, 00Z Jan 1, 3, ..., 25 2020) under base, pulse_x0, pulse_x4
and ctrl_pulse_x4 (edit at the first step only). At each lead, total column water
vapour (TCWV, kg/m2) is computed with physmetrics' _compute_tcwv on surface pressure
derived from MSL (as in rollout_physmetrics.py). Saved, as means over inits:
  model_minus_era5_<lead>   GraphCast's own error in TCWV (its water deficit)
  <cond>_minus_base_<lead>  what the edit changes
  footprint                 fraction of inits where the feature fires at step 1,
                            on the grid (nearest mesh node of layer-k activations)
and per init the area-integrated changes (kg) by region: tropics (|lat| < 20),
NH and SH extratropics, and inside / outside the feature's step-1 footprint.
"""
import json, os, sys, time, warnings
import jax, jax.numpy as jnp, numpy as np
from scipy.spatial import cKDTree
import physmetrics_weather.physics_metrics as pm
import sae_splice
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, rollout, stream_window

warnings.filterwarnings("ignore")
d, feat, ctrl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 4
cfg, _ = sae_splice.install(d, feat)
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())


@jax.jit
def step(i, t, f, alpha):
  sae_splice.reset(alpha)
  return forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]


ones = jnp.ones(sae_splice.SAE["n_features"], jnp.float32)
conds = {"base": sae_splice.alpha_for(feat, 1.0), "pulse_x0": sae_splice.alpha_for(feat, 0.0),
         "pulse_x4": sae_splice.alpha_for(feat, 4.0), "ctrl_pulse_x4": sae_splice.alpha_for(ctrl, 4.0)}

lat, lon = np.arange(-90, 91, 1.0), np.arange(0, 360, 1.0)
LAT = np.repeat(lat[:, None], 360, 1)
ml = np.load(f"{ROOT}/data/mesh_latlon_mesh{ckpt.model_config.mesh_size}.npy")
def xyz(la, lo):
  la, lo = np.deg2rad(la), np.deg2rad(lo); return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
G2, GL = np.meshgrid(lat, lon, indexing="ij")
nearest = cKDTree(xyz(ml[:, 0], ml[:, 1])).query(xyz(G2.ravel(), GL.ravel()))[1].reshape(181, 360)


def tcwv(win, k):
  ds = win.isel(batch=0, time=k)
  ps = pm.derive_surface_pressure(ds, ds, lat_name="lat")
  return np.asarray(pm._compute_tcwv(ds, ps, q_name="specific_humidity").transpose("lat", "lon").values)


inits = [np.datetime64(f"2020-01-{d_:02d}T00") for d_ in range(1, 27, 2)]
leads = [6 * s for s in range(1, N + 1)]
sums = {}
log = open(f"{ROOT}/results/water_{feat}.jsonl", "w")
t0 = time.perf_counter()
for init in inits:
  tag = str(init)[:13]
  truth = stream_window(init, N)
  area = pm.get_grid_cell_area(truth, lat_name="lat", lon_name="lon").values
  # step-1 footprint: the SAE on the saved layer activations of this init
  act = np.load(f"{ROOT}/activations/{cfg['month']}/{cfg['layer_prefix']}{tag}.npy").astype(np.float32)
  foot = (np.asarray(sae_splice.sae_codes(jnp.asarray(act)[:, None, :])[0][:, 0, feat]) > 0)[nearest]
  regions = dict(tropics=np.abs(LAT) < 20, nh_extra=LAT >= 20, sh_extra=LAT <= -20, in_foot=foot, out_foot=~foot)
  runs = {c: rollout(step, ckpt.task_config, truth.copy(deep=True), [(a,)] + [(ones,)] * (N - 1)) for c, a in conds.items()}
  for s, L in enumerate(leads):
    W = {c: tcwv(win, s + 2) for c, win in runs.items()}
    W["era5"] = tcwv(truth, s + 2)
    fields = {f"model_minus_era5_{L}": W["base"] - W["era5"]}
    fields.update({f"{c}_minus_base_{L}": W[c] - W["base"] for c in conds if c != "base"})
    for k, v in fields.items():
      sums[k] = sums.get(k, 0) + v / len(inits)
      log.write(json.dumps(dict(init=tag, field=k, lead_h=L, global_kg=float((v * area).sum()),
                                **{f"{r}_kg": float((v * area * m).sum()) for r, m in regions.items()})) + "\n")
  sums["footprint"] = sums.get("footprint", 0) + foot / len(inits)
  log.flush()
  print(f"{tag} done, {time.perf_counter() - t0:.0f} s", flush=True)
np.savez(f"{ROOT}/results/water_{feat}_maps.npz", **sums)
