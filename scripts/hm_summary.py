"""Summarise Hakim-Masanam runs: growth with features off, and the eddy terms behind it.

Usage: python scripts/hm_summary.py <stem> [<stem> ...]   (stem: results/hm_jet_<stem>.jsonl without .jsonl,
       e.g. djf2010-2019_40_300_mat)
Per run: the tracked features' rank at reading the initial jet change (a = -1 / +1); at a = -1 and
per condition, z500 anomaly energy at days 1-5, MSLP minimum at day 4, and (if recorded) the eddy
terms at days 1, 3 and 5: poleward heat flux at 850 hPa (vT850, K m/s), poleward momentum flux at
250 hPa (uv250, m2/s2) and 250 / 850 hPa kinetic energy. Writes results/hm_summary.json (merged
with what is there).
"""
import json, os, sys
ROOT = os.path.expanduser("~/graphcast-interp")
p_out = f"{ROOT}/results/hm_summary.json"
out = json.load(open(p_out)) if os.path.exists(p_out) else {}
EDDY = ("vT850", "uv250", "ke250", "ke850")
for stem in sys.argv[1:]:
  rows = [json.loads(l) for l in open(f"{ROOT}/results/hm_jet_{stem}.jsonl")]
  r = {"rank": {}, "energy": {}, "mslp_min_d4": {}, "eddy": {}}
  for x in rows:
    if x["lead_h"] == 6 and x["cond"] == "none" and x["amp"] in (-1.0, 1.0):
      r["rank"]["trough" if x["amp"] < 0 else "ridge"] = x["rank_by_corr"]
    if x["amp"] != -1.0:
      continue
    if x["lead_h"] % 24 == 0:
      r["energy"].setdefault(x["cond"], []).append(round(x["z500_energy"], 1))
    if x["lead_h"] == 96:
      r["mslp_min_d4"][x["cond"]] = round(x["mslp_min"], 1)
    if x["lead_h"] in (24, 72, 120) and "vT850" in x:
      for k in EDDY:
        r["eddy"].setdefault(x["cond"], {}).setdefault(k, []).append(round(x[k], 3))
  out[stem] = r
  print(f"== {stem}\n   rank trough {r['rank'].get('trough')}\n   rank ridge  {r['rank'].get('ridge')}")
  for c, e in r["energy"].items():
    ed = r["eddy"].get(c, {})
    print(f"   {c:>12}: energy d1-5 {e}  mslp d4 {r['mslp_min_d4'].get(c)}"
          + ("  | d1/3/5 " + " ".join(f"{k} {ed[k]}" for k in EDDY) if ed else ""))
json.dump(out, open(p_out, "w"), indent=1)
