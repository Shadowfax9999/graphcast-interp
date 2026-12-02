"""Compare rollout_balance.py runs: jet change and geostrophic balance vs lead.

Usage: python scripts/summ_rollouts.py <label>=<results jsonl>:<NH|SH> [...]
For each run, at leads 6, 12, 24, 48, 72, 120 h: mean delta |V250| on the run's own-hemisphere
jet for pulse_x0 / sust_x0 / pulse_x4 / ctrl_pulse_x4, and the balance corr of the pulse_x0
change in that hemisphere's 20-70 band against natural forecast anomalies. Also the
fraction of the 6 h pulse_x0 jet change left at 24 h and 120 h. Each jet measure (base jet
points, own jet points, band-mean speed and speed^2, zonal-mean maximum and its latitude)
is split into the part that follows the edit's sign (L, per unit of edit) and the part that
doesn't (E), with the control x4 pulse alongside.
Writes results/summ_rollouts.json.
"""
import collections, json, os, sys
import numpy as np

ROOT = os.path.expanduser("~/graphcast-interp")
LEADS = (6, 12, 24, 48, 72, 120)
out = {}
for arg in sys.argv[1:]:
  label, rest = arg.split("=", 1)
  path, hemi = rest.rsplit(":", 1)
  jet, bal, ref = ("dws_nh_jet", "balance", "ref_forecast_anom") if hemi == "NH" else ("dws_sh_jet", "balance_sh", "ref_forecast_anom_sh")
  by = collections.defaultdict(list)
  for l in open(path if path.startswith("/") else f"{ROOT}/{path}"):
    by[(json.loads(l)["cond"], json.loads(l)["lead_h"])].append(json.loads(l))
  r = {"hemi": hemi}
  for c in ("pulse_x0", "sust_x0", "pulse_x4", "ctrl_pulse_x4"):
    r[c] = {L: round(float(np.mean([x[jet] for x in by[(c, L)]])), 2) for L in LEADS if by[(c, L)]}
  r["balance_corr_pulse_x0"] = {L: round(float(np.mean([x[bal]["corr"] for x in by[("pulse_x0", L)]])), 2) for L in LEADS if by[("pulse_x0", L)]}
  r["balance_corr_natural"] = {L: round(float(np.mean([x[ref]["corr"] for x in by[("base", L)]])), 2) for L in LEADS if by[("base", L)]}
  p = r["pulse_x0"]
  r["pulse_x0_left_at_24h"] = round(p[24] / p[6], 2)
  r["pulse_x0_left_at_120h"] = round(p[120] / p[6], 2)
  # split the pulse response into a part that follows the sign of the edit and one that doesn't:
  # x0 is a change of -1 in the feature's scale, x4 of +3, so with dV(a) = L a + E,
  # L = (dV_x4 - dV_x0) / 4 per unit of edit, E = (3 dV_x0 + dV_x4) / 4 (same sign for both edits)
  q = r["pulse_x4"]
  r["linear_per_unit"] = {L: round((q[L] - p[L]) / 4, 2) for L in LEADS if L in p and L in q}
  r["sign_independent"] = {L: round((3 * p[L] + q[L]) / 4, 2) for L in LEADS if L in p and L in q}
  r["linear_left"] = {L: round(r["linear_per_unit"][L] / r["linear_per_unit"][6], 2) for L in r["linear_per_unit"]}
  # the same split for jet measures a sideways shift of the jet wouldn't register as slowing
  h = hemi.lower()
  r["split"] = {}
  for name, key in (("base jet points", jet), ("own jet points", f"dws_ownjet_{h}"), ("band mean speed", f"dmean_ws_{h}"),
                    ("band mean speed^2", f"dke_{h}"), ("zonal-mean max", f"dzmax_{h}"), ("zonal-max latitude", f"dzlat_{h}")):
    if key not in by[("pulse_x0", 6)][0]:
      continue
    m = lambda c, L: float(np.mean([x[key] for x in by[(c, L)]]))
    r["split"][name] = {"L": {L: round((m("pulse_x4", L) - m("pulse_x0", L)) / 4, 3) for L in LEADS},
                        "E": {L: round((3 * m("pulse_x0", L) + m("pulse_x4", L)) / 4, 3) for L in LEADS},
                        "ctrl": {L: round(m("ctrl_pulse_x4", L), 3) for L in LEADS}}
  out[label] = r

json.dump(out, open(f"{ROOT}/results/summ_rollouts.json", "w"), indent=1)
for label, r in out.items():
  print(f"== {label} ({r['hemi']} jet), lead h: {LEADS}")
  for k, v in r.items():
    if isinstance(v, dict) and k != "split":
      print(f"  {k:24s}", "  ".join(f"{v.get(L, float('nan')):+6.2f}" for L in LEADS))
  print(f"  left of 6 h pulse at 24 h {r['pulse_x0_left_at_24h']}, at 120 h {r['pulse_x0_left_at_120h']}")
  for name, s in r["split"].items():
    for part in ("L", "E", "ctrl"):
      print(f"  {name + ' ' + part:30s}", "  ".join(f"{s[part][L]:+7.2f}" for L in LEADS))
