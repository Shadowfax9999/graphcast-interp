"""Hakim-Masanam results with the one-month vs the multi-year seasonal background, side by side.

Usage: python scripts/hm_bg_compare.py <tag> [<tag> ...]   (tag: "" standard, _mat, _mat_s1, _mat_L16_s1, ...)
For NH (2020-01 vs djf2010-2019, 40N 150E) and SH (2020-07 vs jja2011-2020, 40S 150E): the tracked
features' rank at reading the initial jet change (a = -1 / +1), the a = -1 z500 anomaly energy at
days 1-5 per condition, and the MSLP minimum at day 4. Writes results/hm_bg_compare.json.
"""
import json, os, sys
ROOT = os.path.expanduser("~/graphcast-interp")
CASES = {"NH": ("2020-01_40_150", "djf2010-2019_40_150"), "SH": ("2020-07_-40_150", "jja2011-2020_-40_150")}
out = {}
for tag in [t if t != '""' else "" for t in (sys.argv[1:] or [""])]:
  for h, pair in CASES.items():
    for bg in pair:
      p = f"{ROOT}/results/hm_jet_{bg}{tag}.jsonl"
      if not os.path.exists(p):
        continue
      rows = [json.loads(l) for l in open(p)]
      r = {"rank": {}, "energy": {}, "mslp_min_d4": {}}
      for x in rows:
        if x["lead_h"] == 6 and x["cond"] == "none" and x["amp"] in (-1.0, 1.0):
          r["rank"]["trough" if x["amp"] < 0 else "ridge"] = x["rank_by_corr"]
        if x["amp"] == -1.0 and x["lead_h"] % 24 == 0:
          r["energy"].setdefault(x["cond"], []).append(round(x["z500_energy"], 1))
        if x["amp"] == -1.0 and x["lead_h"] == 96:
          r["mslp_min_d4"][x["cond"]] = round(x["mslp_min"], 1)
      out[f"{tag or 'std'} {h} {bg.split('_')[0]}"] = r
json.dump(out, open(f"{ROOT}/results/hm_bg_compare.json", "w"), indent=1)
for k, r in out.items():
  print(f"== {k}\n   rank trough {r['rank'].get('trough')}\n   rank ridge  {r['rank'].get('ridge')}")
  for c, e in r["energy"].items():
    print(f"   {c:>12}: energy d1-5 {e}  mslp min d4 {r['mslp_min_d4'].get(c)}")
