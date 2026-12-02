"""What does a feature follow? Correlate SAE features with many ERA5 fields, ranked against all features.

Usage (in .venv-sae): python scripts/feature_probe.py <sae_dir> <features e.g. 0,42> [month=2020-01] [fields, default all]
Uses <sae_dir>/fields_<month>/codes.npz and its inits (from feature_fields.py). At each init (the
last input time of the step) samples, at every mesh node (nearest 1 deg point): z500, MSLP, T850,
T500, 1000-500 hPa thickness, q850, q700, omega700 (Pa/s, ascent < 0), |V850|, |V250|, relative
vorticity at 850 hPa, |grad T850| (front / baroclinic zone strength), 2 m T, 6 h precipitation,
TOA solar radiation, v at 850/500/250 hPa, u850, temperature advection at 850 hPa
(-V.grad T, K per 6 h), the poleward wind v*sign(lat) at 850 hPa, and the 6 h z500 and MSLP tendencies (t+6h - t).
Per field and region (glob, NH 20-70, tropics |lat| < 20, SH 20-70): the anomaly correlation (each
node's time mean removed from both) of every feature, and for the requested features their
signed corr and rank by |corr| among all 4096, plus the top 3 features. Also each requested
feature's density and mean activation by latitude band and by local solar time (6 h bins).
Writes results/feature_probe_<month>_<sae tag>.json.
"""
import json, os, sys
import numpy as np, scipy.sparse as sp, xarray

ROOT = os.path.expanduser("~/graphcast-interp")
d = sys.argv[1]
FEATS = [int(x) for x in sys.argv[2].split(",")]
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None   # restrict to these fields
month = sys.argv[3] if len(sys.argv) > 3 else "2020-01"
tag = os.path.basename(d.rstrip("/")).replace("2020-01+2020-07_", "").replace("_k32_lat4096", "")
fd = f"{d}/fields_{month}"
A = sp.load_npz(f"{fd}/codes.npz").tocsr()
inits = [str(x) for x in np.load(f"{fd}/fields_on_mesh.npz")["inits"]]
T = len(inits)
latlon = np.load(f"{ROOT}/data/mesh_latlon_mesh5.npy")
lat, lon = latlon[:, 0], latlon[:, 1]
n = len(lat)
ilat = np.rint(lat + 90).astype(int); ilon = np.rint(np.mod(lon, 360)).astype(int) % 360
R, G = 6.371e6, 9.80665
glat = np.deg2rad(np.arange(-90, 91, 1.0))[:, None]


def ddx(f):   # zonal derivative on the 1 deg grid, periodic
  return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * np.deg2rad(1.0) * R * np.maximum(np.cos(glat), 0.05))


def ddy(f):
  return np.gradient(f, np.deg2rad(1.0) * R, axis=0)


def sample(init):
  ds = xarray.load_dataset(f"{ROOT}/data/era5_1deg_stream/{init}.nc")
  L = lambda v, p: ds[v].sel(level=p).values
  u850, v850 = L("u_component_of_wind", 850), L("v_component_of_wind", 850)
  t850 = L("temperature", 850)
  g = dict(z500=L("geopotential", 500) / G, mslp=ds.mean_sea_level_pressure.values / 100, t850=t850,
           t500=L("temperature", 500), thick=(L("geopotential", 500) - L("geopotential", 1000)) / G,
           q850=L("specific_humidity", 850) * 1e3, q700=L("specific_humidity", 700) * 1e3,
           w700=L("vertical_velocity", 700), ws850=np.hypot(u850, v850),
           ws250=np.hypot(L("u_component_of_wind", 250), L("v_component_of_wind", 250)),
           vort850=(ddx(v850) - ddy(u850)) * 1e5, gradt850=np.hypot(ddx(t850), ddy(t850)) * 1e5,
           t2m=ds["2m_temperature"].values, tp6=ds.total_precipitation_6hr.values * 1e3,
           toa=ds.toa_incident_solar_radiation.values / 3600,
           v850=v850, u850=u850, v500=L("v_component_of_wind", 500), v250=L("v_component_of_wind", 250),
           tadv850=-(u850 * ddx(t850) + v850 * ddy(t850)) * 21600)   # K per 6 h
  return {k: np.squeeze(v)[ilat, ilon] for k, v in g.items()}


X = {}
for t, init in enumerate(inits):
  s = sample(init)
  nxt = sample(str(np.datetime64(init) + np.timedelta64(6, "h"))[:13])
  s["dz500_6h"], s["dmslp_6h"] = nxt["z500"] - s["z500"], nxt["mslp"] - s["mslp"]
  s["vpole850"] = s["v850"] * np.sign(lat)
  for k, v in s.items():
    X.setdefault(k, np.zeros((T, n), np.float32))[t] = v
REGIONS = dict(glob=np.ones(n, bool), nh=(lat >= 20) & (lat <= 70), trop=np.abs(lat) < 20, sh=(lat <= -20) & (lat >= -70))


def anom_corr(y, msk):
  rows = np.flatnonzero(np.tile(msk, T)); Ah = A[rows]
  y = y[:, msk].astype(np.float64); y = (y - y.mean(0)).ravel()
  S = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), np.tile(np.arange(msk.sum()), T))), shape=(len(rows), msk.sum()))
  node_mean = (S.T @ Ah).toarray() / T
  var = np.asarray(Ah.multiply(Ah).sum(0)).ravel() - T * (node_mean ** 2).sum(0)
  return np.asarray(Ah.T @ y).ravel() / np.sqrt(np.maximum(var, 1e-12) * (y ** 2).sum())


out = {"month": month, "sae": d, "corr": {}}
for k, y in X.items():
  if ONLY and k not in ONLY:
    continue
  for r, msk in REGIONS.items():
    c = anom_corr(y, msk)
    order = np.argsort(-np.abs(c))
    out["corr"][f"{k} {r}"] = dict(feats={str(f): [round(float(c[f]), 3), int(np.flatnonzero(order == f)[0]) + 1] for f in FEATS},
                                   top3=[(int(j), round(float(c[j]), 3)) for j in order[:3]])
# where and when each feature is active
code = {f: np.asarray(A[:, f].todense()).ravel().reshape(T, n) for f in FEATS}
hours = np.array([int(i[11:13]) for i in inits])
local = (hours[:, None] + np.mod(lon, 360)[None, :] / 15) % 24
bands = [(-90, -60), (-60, -40), (-40, -20), (-20, 0), (0, 20), (20, 40), (40, 60), (60, 90)]
for f in FEATS:
  a = code[f]
  out[f"feature {f}"] = dict(
    density=float((a > 0).mean()), mean=float(a.mean()),
    by_lat={f"{lo}..{hi}": [round(float((a[:, (lat >= lo) & (lat < hi)] > 0).mean()), 3), round(float(a[:, (lat >= lo) & (lat < hi)].mean()), 3)] for lo, hi in bands},
    by_local_time={f"{h:02d}-{h + 6:02d}": round(float(a[(local >= h) & (local < h + 6)].mean()), 3) for h in (0, 6, 12, 18)},
    by_utc={f"{h:02d}": round(float(a[hours == h].mean()), 3) for h in (0, 6, 12, 18)})
json.dump(out, open(f"{ROOT}/results/feature_probe_{month}_{tag}.json", "w"), indent=1)
print(f"== {tag} {month}: anomaly corr (rank of 4096 by |corr|), and the top feature")
for key, r in out["corr"].items():
  print(f"{key:>16}: " + "  ".join(f"{f}: {v[0]:+.2f} ({v[1]})" for f, v in r["feats"].items()) + f"   top {r['top3'][0]}")
for f in FEATS:
  print(f"feature {f}:", json.dumps(out[f"feature {f}"]))
