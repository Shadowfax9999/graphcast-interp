"""Compare every number in two results files (json or jsonl); report the largest differences.

Usage: python scripts/compare_results.py <old> <new>
"""
import json, sys


def load(p):
  txt = open(p).read()
  return json.loads(txt) if p.endswith(".json") else [json.loads(l) for l in txt.splitlines() if l.strip()]


def walk(a, b, path, out):
  if isinstance(a, dict) and isinstance(b, dict):
    for k in set(a) | set(b):
      if k not in a or k not in b:
        out.append((float("inf"), f"{path}/{k} missing in {'old' if k not in a else 'new'}"))
      else:
        walk(a[k], b[k], f"{path}/{k}", out)
  elif isinstance(a, list) and isinstance(b, list):
    if len(a) != len(b):
      out.append((float("inf"), f"{path} length {len(a)} vs {len(b)}"))
    for i, (x, y) in enumerate(zip(a, b)):
      walk(x, y, f"{path}[{i}]", out)
  elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
    out.append((abs(a - b) / max(abs(a), abs(b), 1e-9), f"{path}: {a} vs {b}"))
  elif a != b:
    out.append((float("inf"), f"{path}: {a!r} vs {b!r}"))


diffs = []
walk(load(sys.argv[1]), load(sys.argv[2]), "", diffs)
diffs.sort(reverse=True)
n = len(diffs)
print(f"{sys.argv[2]}: {n} values; max rel diff {diffs[0][0] if diffs else 0:.2e}; "
      f"{sum(d > 1e-4 for d, _ in diffs)} above 1e-4")
for d, s in diffs[:3]:
  print(f"   {d:.2e}  {s[:160]}")
