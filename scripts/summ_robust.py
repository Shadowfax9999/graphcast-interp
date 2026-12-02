"""Summarise the seed/layer robustness check: shared jet features and their Hakim-Masanam tests.

Usage: python scripts/summ_robust.py
Reads results/robust_jet.json and, for every SAE in it, results/hm_jet_<month>_<lat>_<lon><tag>.jsonl
for the NH January and SH July disturbances. Per SAE and disturbance: the shared candidates' and the
control's rank among all features at reading the initial jet change (a = -1 and +1), and the z500
anomaly energy at days 2 and 5 at a = -1, unedited vs each feature switched off.
Writes results/summ_robust.json.
"""
import json, os
ROOT = os.path.expanduser("~/graphcast-interp")
R = json.load(open(f"{ROOT}/results/robust_jet.json"))


def tag(name, r):
  layer = int(r["layer"][5:9])
  return "_mat" + (f"_L{layer}" if layer != 12 else "") + (f"_s{r['seed']}" if r["seed"] is not None else "")


out = {}
for name, r in R.items():
  feats = [s["feature"] for s in r["shared"]] + ([r["control"]] if r["control"] is not None else [])
  res = {"layer": int(r["layer"][5:9]), "seed": r["seed"], "shared": r["shared"], "control": r["control"],
         "closest_to_ref": r.get("closest_to_ref")}
  for case, f in (("NH Jan", "2020-01_40_150"), ("SH Jul", "2020-07_-40_150")):
    p = f"{ROOT}/results/hm_jet_{f}{tag(name, r)}.jsonl"
    if not os.path.exists(p):
      continue
    rows = [json.loads(l) for l in open(p)]
    c = {"rank_trough": {}, "rank_ridge": {}, "energy_d2_d5": {}}
    for x in rows:
      if x["lead_h"] == 6 and x["cond"] == "none" and x["amp"] in (-1.0, 1.0):
        c["rank_trough" if x["amp"] < 0 else "rank_ridge"] = {k: v for k, v in x["rank_by_corr"].items() if int(k) in feats}
      if x["amp"] == -1.0 and x["lead_h"] in (48, 120):
        c["energy_d2_d5"].setdefault(x["cond"], []).append(round(x["z500_energy"], 1))
    res[case] = c
  out[name] = res
json.dump(out, open(f"{ROOT}/results/summ_robust.json", "w"), indent=1)
for name, r in out.items():
  sh = ", ".join(f"{s['feature']} (min corr {s['min_corr']:.2f}, dens {s['density']:.2f})" for s in r["shared"])
  print(f"== L{r['layer']} seed {r['seed']}: shared {sh}; control {r['control']}; closest to ref {r['closest_to_ref']}")
  for case in ("NH Jan", "SH Jul"):
    if case in r:
      c = r[case]
      print(f"   {case}: rank trough {c['rank_trough']} ridge {c['rank_ridge']}; energy d2/d5 {c['energy_d2_d5']}")
