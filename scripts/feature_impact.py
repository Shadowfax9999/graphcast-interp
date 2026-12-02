"""How big and how general is switching a feature off? One-step ablation size and forecast disruption.

Usage: python scripts/feature_impact.py <sae_dir> <features e.g. 42,55,0> [month=2020-01] [every_h=48]
For each feature, switched off (error-preserving splice) in one 6 h step from real ERA5 states
(every every_h hours through the month), against the unedited splice:
  edit_norm   mean over mesh nodes of the norm of the change at the SAE's layer (the ablation's size)
  frac_active fraction of mesh nodes where the feature is active
  rms_dz500, rms_dt850, rms_dws250  rms forecast change over the globe, and over 20-70 N, 20 N-20 S, 20-70 S
  dws_jet / dws_off_jet  mean change of |V250| where |V250| >= 40 m/s (either hemisphere) / where < 40
This separates a feature that moves the jet specifically from one whose removal disturbs the whole
forecast (a control that suppresses a disturbance might just be a large, general feature).
Writes results/feature_impact_<month><sae tag>.jsonl (per init and feature) and prints month means.
"""
import json, os, sys
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray_jax
import sae_splice
from sae_splice import STATE, alpha_for
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, stream_example

d = sys.argv[1]
FEATS = [int(x) for x in sys.argv[2].split(",")]
month = sys.argv[3] if len(sys.argv) > 3 else "2020-01"
every = int(sys.argv[4]) if len(sys.argv) > 4 else 48
cfg, _ = sae_splice.install(d, FEATS[0])
F = sae_splice.SAE["n_features"]
tag = os.path.basename(d.rstrip("/")).replace("2020-01+2020-07_", "").replace("_k32_lat4096", "")
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())


@jax.jit
def run(i, t, f, alpha):
  sae_splice.reset(alpha, False)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  get = lambda v, lev: xarray_jax.unwrap_data(pred[v].sel(level=lev).isel(batch=0, time=0))
  return (dict(u=get("u_component_of_wind", 250), v=get("v_component_of_wind", 250),
               z=get("geopotential", 500) / 9.80665, t=get("temperature", 850)),
          STATE["out"]["code"][:, 0], STATE["out"]["edit_norm"])


glat = np.arange(-90, 91, 1.0)
LAT = glat[:, None] * np.ones((1, 360)); w = np.cos(np.deg2rad(LAT))
BANDS = dict(glob=np.ones_like(LAT, bool), nh=(LAT >= 20) & (LAT <= 70), trop=np.abs(LAT) < 20, sh=(LAT <= -20) & (LAT >= -70))
wm = lambda x, m: float((x * w * m).sum() / max((w * m).sum(), 1e-9))
start = np.datetime64(f"{month}-01T00")
end = np.datetime64((pd.Timestamp(start) + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(start, end, np.timedelta64(every, "h"))
ones = jnp.ones(F, jnp.float32)
log = open(f"{ROOT}/results/feature_impact_{month}_{tag}.jsonl", "w")
acc = {}
for init in inits:
  i, t, f = stream_example(ckpt.task_config, init)
  t = t * np.nan
  base, code, _ = run(i, t, f, ones)
  base = {k: np.asarray(v) for k, v in base.items()}; code = np.asarray(code)
  ws0 = np.hypot(base["u"], base["v"]); jet = ws0 >= 40
  for ft in FEATS:
    fl, _, en = run(i, t, f, alpha_for(ft, 0.0))
    fl = {k: np.asarray(v) for k, v in fl.items()}
    dws = np.hypot(fl["u"], fl["v"]) - ws0
    rec = dict(init=str(init)[:13], feature=ft, edit_norm=float(en), frac_active=float((code[:, ft] > 0).mean()),
               dws_jet=wm(dws, jet), dws_off_jet=wm(dws, ~jet))
    for b, m in BANDS.items():
      rec[f"rms_dz500_{b}"] = np.sqrt(wm((fl["z"] - base["z"]) ** 2, m))
      rec[f"rms_dt850_{b}"] = np.sqrt(wm((fl["t"] - base["t"]) ** 2, m))
      rec[f"rms_dws250_{b}"] = np.sqrt(wm(dws ** 2, m))
    rec = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rec.items()}
    log.write(json.dumps(rec) + "\n"); log.flush()
    for k, v in rec.items():
      if k not in ("init", "feature"):
        acc.setdefault(ft, {}).setdefault(k, []).append(v)
print(f"{tag} {month}, {len(inits)} inits (month means)")
keys = ["edit_norm", "frac_active", "dws_jet", "dws_off_jet", "rms_dz500_glob", "rms_dz500_nh", "rms_dz500_trop", "rms_dz500_sh",
        "rms_dt850_glob", "rms_dws250_glob", "rms_dws250_trop"]
print("feature " + " ".join(f"{k:>15}" for k in keys))
for ft, r in acc.items():
  print(f"{ft:>7} " + " ".join(f"{np.mean(r[k]):15.3f}" for k in keys))
