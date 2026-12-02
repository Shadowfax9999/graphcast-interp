"""Hakim & Masanam (2309.10867) style jet disturbance in GraphCast_small, read through the SAE.

Usage: python scripts/hm_jet_perturbation.py <sae_dir> [month=2020-01] [lat=40] [lon=150] [n_steps=20]
                                              [ablate=2788,325,2795,1535] [also_track=3189,262,3254]
(outputs from a Matryoshka SAE get a _mat suffix)
Background x_bar: the month's ERA5 mean (all 6 h times in data/era5_1deg_stream), or with month = djf2010-2019 /
jja2011-2020 the mean of the samples in data/era5_1deg_<month> (forcing dates then from 2020-01-15 /
2020-07-15), used for both input
times. As in H&M, the model is run as x(t+1) = N(x(t)) - [N(x_bar) - x_bar], with the correction
computed at every step under the same forcing (solar, date), so x_bar is an exact steady state and
only the anomaly evolves. Forcings follow real dates from <month>-15T00.
Anomaly x': every state field (all levels, plus MSLP, 2 m T, 10 m wind; not precipitation) regressed
onto the standardized 500 hPa height at (lat, lon) over the month, times a Gaspari-Cohn taper of
half-width 2000 km. Amplitude a (in index standard deviations): x0 = x_bar + a x'. a < 0 is a trough.
The SAE (error-preserving splice) is hooked in at its layer; its codes are read for the perturbed and
the background run at every step.
Conditions: a = -2, -1, +1 with no edit; a = -1 with a feature switched off at every step, in both the
perturbed and the background run (so the correction stays consistent), for the jet features
(2788 NH jet, 325 NH winter subtropical jet, 2795 SH jet) and control 1535.
Per step it records the anomaly's z500 minimum, MSLP minimum, z500 anomaly energy and |V250| anomaly
range in the hemisphere of (lat, lon); the anomaly's eddy heat and momentum fluxes and kinetic energy
(eddy_terms, 20-70 deg of that hemisphere); for each tracked feature, the summed activation change and the
correlation of the activation change with the |V250| change across mesh nodes (nearest 1 deg point);
and the 10 features whose activation changes most. At the first step (the encoded initial state) it
also ranks all features by that correlation. Maps at days 0-5 go to an npz.
Writes results/hm_jet_<month>_<lat>_<lon>.jsonl and _maps.npz.
"""
import json, os, sys, time, warnings
import jax, jax.numpy as jnp, numpy as np, xarray, xarray_jax
import sae_splice
from sae_splice import STATE
from gc_common import ROOT, STREAM, load_checkpoint, load_stats, make_one_step_fn, one_step_split, stream_window, write_prediction

warnings.filterwarnings("ignore")
d = sys.argv[1]
month = sys.argv[2] if len(sys.argv) > 2 else "2020-01"
P_LAT = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
P_LON = float(sys.argv[4]) if len(sys.argv) > 4 else 150.0
N = int(sys.argv[5]) if len(sys.argv) > 5 else 20
ABLATE = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else [2788, 325, 2795, 1535]
TRACK = list(dict.fromkeys(ABLATE + ([int(x) for x in sys.argv[7].split(",")] if len(sys.argv) > 7 else [3189, 262, 3254])))
G, R_EARTH, L_GC = 9.80665, 6.371e6, 2.0e6

cfg, _ = sae_splice.install(d, TRACK[0])
STAG = (("_mat" if cfg.get("matryoshka_prefixes") else "") + (f"_L{int(cfg['layer_prefix'][5:9])}" if cfg["layer_prefix"] != "layer0012_" else "")
        + (f"_s{cfg['seed']}" if "seed" in cfg else ""))
STAG += os.environ.get("HM_TAG", "")   # e.g. "_ctrl" for a run with a different ablation list
F = sae_splice.SAE["n_features"]
ckpt = load_checkpoint()
tc = ckpt.task_config
forward = make_one_step_fn(ckpt.model_config, tc, load_stats())


@jax.jit
def step(i, t, f, alpha):
  sae_splice.reset(alpha, False)
  pred = forward.apply(ckpt.params, {}, jax.random.PRNGKey(0), i, t, f)[0]
  return pred, STATE["out"]["code"][:, 0]


# ---- month mean and regression onto the z500 index ----
SEASON = month[:3] in ("djf", "jja")   # multi-year background from data/era5_1deg_<month> (season_samples.py)
BG_DIR = f"{ROOT}/data/era5_1deg_{month}" if SEASON else STREAM
files = sorted(f for f in os.listdir(BG_DIR) if (SEASON or f.startswith(month)) and f.endswith(".nc") and f != "static.nc")
first = xarray.load_dataset(f"{BG_DIR}/{files[0]}")
STATE_VARS = [v for v in first.data_vars if v != "toa_incident_solar_radiation"]
PERTURB = [v for v in STATE_VARS if v != "total_precipitation_6hr"]
glat, glon = first.lat.values, first.lon.values
ip, jp = int(np.argmin(np.abs(glat - P_LAT))), int(np.argmin(np.abs(glon - P_LON % 360)))
idx, sums, sq = [], {v: 0.0 for v in STATE_VARS}, {}
for fn in files:
  ds = xarray.load_dataset(f"{BG_DIR}/{fn}")
  idx.append(float(ds.geopotential.sel(level=500).values[ip, jp]) / G)
  for v in STATE_VARS:
    sums[v] = sums[v] + ds[v].values
idx = np.array(idx); T = len(files)
xbar = {v: sums[v] / T for v in STATE_VARS}
z = (idx - idx.mean()) / idx.std()
cov = {v: 0.0 for v in PERTURB}
for k, fn in enumerate(files):
  ds = xarray.load_dataset(f"{BG_DIR}/{fn}")
  for v in PERTURB:
    cov[v] = cov[v] + (ds[v].values - xbar[v]) * z[k]
dims = {v: first[v].dims for v in STATE_VARS}


def gaspari_cohn(r, c):
  x = np.abs(r) / c
  out = np.zeros_like(x)
  a = x <= 1; b = (x > 1) & (x < 2)
  xa, xb = x[a], x[b]
  out[a] = -0.25 * xa ** 5 + 0.5 * xa ** 4 + 0.625 * xa ** 3 - 5 / 3 * xa ** 2 + 1
  out[b] = xb ** 5 / 12 - 0.5 * xb ** 4 + 0.625 * xb ** 3 + 5 / 3 * xb ** 2 - 5 * xb + 4 - 2 / (3 * xb)
  return out


LA, LO = np.meshgrid(np.deg2rad(glat), np.deg2rad(glon), indexing="ij")
p1, l1 = np.deg2rad(P_LAT), np.deg2rad(P_LON)
dist = R_EARTH * np.arccos(np.clip(np.sin(LA) * np.sin(p1) + np.cos(LA) * np.cos(p1) * np.cos(LO - l1), -1, 1))
taper = gaspari_cohn(dist, L_GC)
xprime = {v: cov[v] / T * taper for v in PERTURB}      # per index std, lat/lon are the last two dims
print(f"index at ({glat[ip]}, {glon[jp]}): z500 mean {idx.mean():.0f} gpm, std {idx.std():.0f} gpm; "
      f"x' z500 at point {xprime['geopotential'][list(first.level.values).index(500), ip, jp] / G:.0f} gpm", flush=True)

# ---- windows ----
start = np.datetime64({"djf": "2020-01", "jja": "2020-07"}.get(month[:3], month) + "-15T00")   # forcing dates
template = stream_window(start, N)


def set_state(win, state, k):
  for v in STATE_VARS:
    ax = win[v].dims.index("time")
    src = xarray.DataArray(state[v], dims=dims[v]).transpose(*[x for x in win[v].dims if x not in ("time", "batch")]).values
    win[v].data[(slice(None),) * ax + (k,)] = np.expand_dims(src, 0) if win[v].dims[0] == "batch" else src


def get_state(win, k):
  return {v: win[v].isel(batch=0, time=k).transpose(*dims[v]).values for v in STATE_VARS}


background = template.copy(deep=True)
for k in range(N + 2):
  set_state(background, xbar, k)
ml = np.load(f"{ROOT}/data/mesh_latlon_mesh{ckpt.model_config.mesh_size}.npy")
nlat = np.argmin(np.abs(glat[None, :] - ml[:, :1]), 1)
nlon = np.rint(np.mod(ml[:, 1], 360) / (glon[1] - glon[0])).astype(int) % len(glon)
hemi_grid = (LA >= 0) if P_LAT >= 0 else (LA < 0)
hemi_mesh = (ml[:, 0] >= 0) if P_LAT >= 0 else (ml[:, 0] < 0)
w = np.cos(LA)
lev500 = list(first.level.values).index(500); lev250 = list(first.level.values).index(250)
lev850 = list(first.level.values).index(850)
band = hemi_grid & (np.abs(LA) >= np.deg2rad(20)) & (np.abs(LA) <= np.deg2rad(70))
HS = 1.0 if P_LAT >= 0 else -1.0   # sign that makes poleward positive


def eddy_terms(st):
  """Area means over 20-70 deg of the hemisphere of the anomaly's eddy fluxes and energies (anomaly = state - x_bar).
  vT: poleward heat flux (baroclinic conversion), uv250: poleward momentum flux (barotropic), ke: kinetic energy."""
  u, v, T = (st[k] - xbar[k] for k in ("u_component_of_wind", "v_component_of_wind", "temperature"))
  wm = lambda f: float((f * w * band).sum() / (w * band).sum())
  return dict(vT850=wm(HS * v[lev850] * T[lev850]), vT500=wm(HS * v[lev500] * T[lev500]),
              uv250=wm(HS * u[lev250] * v[lev250]), ke250=wm(0.5 * (u[lev250] ** 2 + v[lev250] ** 2)),
              ke850=wm(0.5 * (u[lev850] ** 2 + v[lev850] ** 2)), tvar850=wm(T[lev850] ** 2))


def background_run(alpha):
  """Corrections N(x_bar) - x_bar and background codes at every step, under alpha."""
  corr, codes = [], []
  for s in range(N):
    i, t, f = one_step_split(tc, background, s)
    pred, code = step(i, t * np.nan, f, alpha)
    scratch = background.copy(deep=True)
    write_prediction(scratch, pred, s + 2)
    nb = get_state(scratch, s + 2)
    corr.append({v: nb[v] - xbar[v] for v in STATE_VARS}); codes.append(np.asarray(code))
  return corr, codes


def speed250(st):
  return np.hypot(st["u_component_of_wind"][lev250], st["v_component_of_wind"][lev250])


ws_bar = speed250(xbar)
log = open(f"{ROOT}/results/hm_jet_{month}_{int(P_LAT)}_{int(P_LON)}{STAG}.jsonl", "w")
maps = {}
ones = jnp.ones(F, jnp.float32)
conds = [("none", ones, a) for a in (-2.0, -1.0, 1.0)] + [(f"ablate{f_}", sae_splice.alpha_for(f_, 0.0), -1.0) for f_ in ABLATE]
cache, t0 = {}, time.perf_counter()
for name, alpha, amp in conds:
  if name not in cache:
    cache = {name: background_run(alpha)}
  corr, bcodes = cache[name]
  win = template.copy(deep=True)
  x0 = {v: xbar[v] + (amp * xprime[v] if v in xprime else 0.0) for v in STATE_VARS}
  for k in (0, 1):
    set_state(win, x0, k)
  for s in range(N):
    i, t, f = one_step_split(tc, win, s)
    pred, code = step(i, t * np.nan, f, alpha)
    write_prediction(win, pred, s + 2)
    st = get_state(win, s + 2)
    st = {v: st[v] - corr[s][v] for v in STATE_VARS}
    set_state(win, st, s + 2)
    # the codes at step s encode the input state at time s+1 (the step's current state)
    dcode = np.asarray(code) - bcodes[s]
    st_in = get_state(win, s + 1)
    dws_in = speed250(st_in) - ws_bar
    dws_node = dws_in[nlat, nlon]
    za = (st["geopotential"][lev500] - xbar["geopotential"][lev500]) / G
    pa = (st["mean_sea_level_pressure"] - xbar["mean_sea_level_pressure"]) / 100
    dws = speed250(st) - ws_bar
    m = hemi_grid
    feat = {}
    for f_ in TRACK:
      dc = dcode[:, f_]
      ok = hemi_mesh & ((np.abs(dc) > 0) | (np.abs(dws_node) > 0.5))
      cc = float(np.corrcoef(dc[ok], dws_node[ok])[0, 1]) if ok.sum() > 10 and dc[ok].std() > 0 else 0.0
      feat[str(f_)] = dict(sum_dact=float(dc.sum()), corr_with_dws=cc, max_dact=float(dc.max()), min_dact=float(dc.min()))
    tot = np.abs(dcode).sum(0)
    top = np.argsort(-tot)[:10]
    if s == 0:   # every feature: corr of its activation change with the |V250| change, over the hemisphere
      X = dcode[hemi_mesh]; y = dws_node[hemi_mesh]
      Xc = X - X.mean(0); yc = y - y.mean()
      call = (Xc * yc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum() + 1e-20)
      order = np.argsort(-call)
      feat_rank = {str(f_): int(np.flatnonzero(order == f_)[0]) + 1 for f_ in TRACK}
      top_corr = [(int(j), round(float(call[j]), 3)) for j in order[:8]]
    rec = dict(cond=name, amp=amp, lead_h=6 * (s + 1), input_lead_h=6 * s,
               z500_min=float(za[m].min()), z500_max=float(za[m].max()), mslp_min=float(pa[m].min()),
               z500_energy=float((za ** 2 * w * m).sum() / (w * m).sum()),
               dws250_min=float(dws[m].min()), dws250_max=float(dws[m].max()),
               **eddy_terms(st), features=feat, top_changed=[(int(j), round(float(tot[j]), 3)) for j in top])
    if s == 0:
      rec.update(rank_by_corr=feat_rank, top_by_corr=top_corr)
    log.write(json.dumps(rec) + "\n"); log.flush()
    if (s + 1) % 4 == 0 or s == 0:
      key = f"{name}_a{amp:+.0f}_h{6 * (s + 1)}"
      maps[f"{key}_z500"], maps[f"{key}_mslp"], maps[f"{key}_dws250"] = za, pa, dws
      if name == "none":
        for f_ in ABLATE:
          maps[f"{key}_dact{f_}"] = dcode[:, f_]
  print(f"{name} a={amp:+.0f} done, {time.perf_counter() - t0:.0f} s", flush=True)
np.savez(f"{ROOT}/results/hm_jet_{month}_{int(P_LAT)}_{int(P_LON)}{STAG}_maps.npz", **maps,
         xprime_z500=xprime["geopotential"][lev500] / G, mesh_latlon=ml, ws_bar=ws_bar, lat=glat, lon=glon)
