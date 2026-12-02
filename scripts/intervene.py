"""Splice a layer-k SAE into GraphCast_small and edit one feature; measure the 6h forecast change.

Usage: python scripts/intervene.py <sae_dir> <feature> [month=2020-01]
Edits are error-preserving: with x the mesh-node state after processor step k, the
SAE's per-node normalisation (x - mean) / ||x - mean|| and its codes c,
    x' = x + ||x - mean|| * (alpha * c - c) @ D
so only the edited feature moves and the SAE's reconstruction error stays in the
model. alpha = 1 is an exact no-op (checked). "recon" replaces x with the SAE
reconstruction instead (error dropped), to show what the SAE alone costs.
Conditions: base, recon, feature x {0, 0.5, 2, 4}, and 10 control features (similar
density, |anomaly corr| < 0.03 with z500 and |V250|) x {0, 4}.
Writes results/intervene_<feature>.jsonl (per init, per condition) and
results/intervene_<feature>_maps.npz (month-mean and one-snapshot delta-|V250| maps).
For a month other than the SAE's training month: outputs get a _<month> suffix, the
controls are still picked from the training-month stats (so they're the same features),
and the torch-code check is skipped (only the no-op check runs).
For a multi-month SAE (config "months") every output also gets _<month+month> appended.
"""
import functools, json, os, sys, time
import jax, jax.numpy as jnp, numpy as np, pandas as pd, xarray_jax
from scipy.spatial import cKDTree
import sae_splice
from sae_splice import STATE, alpha_for, sae_codes
from gc_common import ROOT, load_checkpoint, load_stats, make_one_step_fn, stream_example

d, feat = sys.argv[1], int(sys.argv[2])
month = sys.argv[3] if len(sys.argv) > 3 else "2020-01"
cfg, W = sae_splice.install(d, feat)
F = sae_splice.SAE["n_features"]
ckpt = load_checkpoint()
forward = make_one_step_fn(ckpt.model_config, ckpt.task_config, load_stats())


@functools.partial(jax.jit, static_argnames="return_code")
def run(i, t, f, alpha, recon, return_code=False):
  sae_splice.reset(alpha, recon)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  assert STATE["step"] == ckpt.model_config.gnn_msg_steps
  o = STATE["out"]
  get = lambda v, lev: xarray_jax.unwrap_data(pred[v].sel(level=lev).isel(batch=0, time=0))
  fields = dict(u=get("u_component_of_wind", 250), v=get("v_component_of_wind", 250),
                z=get("geopotential", 500) / 9.80665, t=get("temperature", 850))
  extra = o["code"][:, 0] if return_code else o["feat_act"]
  return fields, extra, o["edit_norm"]


# ---- conditions ----
st = np.load(f"{d}/fields_{cfg['month']}/feature_stats.npz")
stag = ("_" + os.path.basename(d.rstrip("/")).split("_")[0] if "months" in cfg and len(cfg["months"]) > 1 else "") + ("_mat" if cfg.get("matryoshka_prefixes") else "")
suf = ("" if month == cfg["month"] else f"_{month}") + stag
dens = st["density"]
for lo, hi, c in ((0.5, 1.5, 0.03), (0.33, 3.0, 0.03), (0.25, 4.0, 0.05)):   # widen only if too few
  ok = ((dens > lo * dens[feat]) & (dens < hi * dens[feat]) & (np.abs(st["anom_corr_ws250"]) < c)
        & (np.abs(st["anom_corr_z500"]) < c))
  ok[feat] = False
  if ok.sum() >= 10:
    break
print("control window", lo, hi, c)
controls = np.random.default_rng(0).choice(np.flatnonzero(ok), min(10, int(ok.sum())), replace=False)   # fewer if even the widest window has <10
print("controls", controls.tolist(), "from", ok.sum())


ones = jnp.ones(F, jnp.float32)
conds = [("base", ones, False), ("recon", ones, True)]
conds += [(f"f{feat}x{s}", alpha_for(feat, s), False) for s in (0.0, 0.5, 2.0, 4.0)]
conds += [(f"c{c}x{s}", alpha_for(c, s), False) for c in controls for s in (0.0, 4.0)]

# ---- geometry: grid lat weights, nearest mesh node of each grid point ----
glat, glon = np.arange(-90, 91, 1.0), np.arange(0, 360, 1.0)
w = np.cos(np.deg2rad(glat))[:, None] * np.ones((1, 360))
ml = np.load(f"{ROOT}/data/mesh_latlon_mesh{ckpt.model_config.mesh_size}.npy")
def xyz(la, lo):
  la, lo = np.deg2rad(la), np.deg2rad(lo); return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
G2, GL = np.meshgrid(glat, glon, indexing="ij")
nearest = cKDTree(xyz(ml[:, 0], ml[:, 1])).query(xyz(G2.ravel(), GL.ravel()))[1].reshape(181, 360)
LAT = G2


def wmean(x, m):
  return float((x * w * m).sum() / max((w * m).sum(), 1e-9))


# ---- check: JAX SAE codes vs torch codes, and the no-op splice ----
start = np.datetime64(f"{month}-01T00")
end = np.datetime64((pd.Timestamp(start) + pd.offsets.MonthBegin(1)).to_datetime64(), "h")
inits = np.arange(start, end, np.timedelta64(6, "h"))
i, t, f = stream_example(ckpt.task_config, inits[0])
tmpl = t * np.nan
check = {}
if month == cfg["month"]:
  assert str(W["check_file"]).endswith(f"_{str(inits[0])[:13]}.npy")
  _, code_jax, _ = run(i, tmpl, f, ones, False, return_code=True)
  code_jax, code_t = np.asarray(code_jax), W["check_code"]
  same_set = np.mean([(set(np.flatnonzero(a)) == set(np.flatnonzero(b))) for a, b in zip(code_jax[:2000], code_t[:2000])])
  check = dict(topk_set_match_frac=float(same_set), feat_act_corr=float(np.corrcoef(code_jax[:, feat], code_t[:, feat])[0, 1]),
               max_abs_code_diff=float(np.abs(code_jax - code_t).max()))
  saved = jnp.asarray(np.load(str(W["check_file"])).astype(np.float32))[:, None, :]
  code_saved = np.asarray(sae_codes(saved)[0][:, 0])           # same JAX SAE, on the dumped activations
  check["jax_on_saved_vs_torch_topk_set_match_frac"] = float(np.mean(
      [(set(np.flatnonzero(a)) == set(np.flatnonzero(b))) for a, b in zip(code_saved[:2000], code_t[:2000])]))
sae_splice.uninstall()       # unhooked reference for the no-op check
plain = jax.jit(lambda i, t, f: forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0])
p0 = plain(i, tmpl, f)
sae_splice.install(d, feat)
b, _, _ = run(i, tmpl, f, ones, False)
du = np.asarray(b["u"]) - np.asarray(xarray_jax.unwrap_data(p0["u_component_of_wind"].sel(level=250).isel(batch=0, time=0)))
check.update(noop_max_abs_diff_u250=float(np.abs(du).max()), noop_rms_diff_u250=float(np.sqrt(wmean(du ** 2, np.ones_like(du)))))
print(json.dumps(check))
if len(sys.argv) > 4 and sys.argv[4] == "check":
  sys.exit()

# ---- main loop ----
log = open(f"{ROOT}/results/intervene_{feat}{suf}.jsonl", "w")
maps = {c[0]: np.zeros((181, 360)) for c in conds}
snap_init, snap = f"{month}-08T00", {}
t0 = time.perf_counter()
for init in inits:
  tag = str(init)[:13]
  i, t, f = stream_example(ckpt.task_config, init)
  tmpl = t * np.nan
  res = {}
  for name, alpha, recon in conds:
    flds, act, enorm = run(i, tmpl, f, alpha, jnp.bool_(recon))
    res[name] = ({k: np.asarray(v) for k, v in flds.items()}, np.asarray(act), float(enorm))
  base = res["base"][0]
  ws0 = np.hypot(base["u"], base["v"])
  foot = (res["base"][1] > 0)[nearest]
  masks = dict(nh_jet=(LAT >= 15) & (ws0 >= 40), sh_jet=(LAT <= -15) & (ws0 >= 40),
               footprint=foot, nh_jet_in_footprint=(LAT >= 15) & (ws0 >= 40) & foot,
               sh_jet_in_footprint=(LAT <= -15) & (ws0 >= 40) & foot, elsewhere=~foot & (ws0 < 40))
  for name, (flds, act, enorm) in res.items():
    dws = np.hypot(flds["u"], flds["v"]) - ws0
    maps[name] += dws / len(inits)
    if tag == snap_init:
      snap[name] = dws
    rec = dict(init=tag, cond=name, edit_norm=enorm,
               **{f"dws_{k}": wmean(dws, m) for k, m in masks.items()},
               rms_dws=float(np.sqrt(wmean(dws ** 2, np.ones_like(ws0)))),
               rms_dz500=float(np.sqrt(wmean((flds["z"] - base["z"]) ** 2, np.ones_like(ws0)))),
               rms_dt850=float(np.sqrt(wmean((flds["t"] - base["t"]) ** 2, np.ones_like(ws0)))),
               frac_nh_jet_in_footprint=float(masks["nh_jet_in_footprint"].sum() / max(masks["nh_jet"].sum(), 1)),
               frac_sh_jet_in_footprint=float(masks["sh_jet_in_footprint"].sum() / max(masks["sh_jet"].sum(), 1)))
    log.write(json.dumps(rec) + "\n")
  if tag == snap_init:
    snap["base_ws"], snap["feat_act_grid"] = ws0, res["base"][1][nearest]
  log.flush()
print(f"{len(inits)} inits x {len(conds)} conditions in {time.perf_counter() - t0:.0f} s")
np.savez(f"{ROOT}/results/intervene_{feat}{suf}_maps.npz", **{f"mean_{k}": v for k, v in maps.items()},
         **{f"snap_{k}": v for k, v in snap.items()}, controls=controls, check=json.dumps(check))
