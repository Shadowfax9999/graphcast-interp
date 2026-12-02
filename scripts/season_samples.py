"""Sample times for a multi-year seasonal background (Hakim & Masanam use a DJF climatology).

Usage: python scripts/season_samples.py djf|jja [first_year=2010] [n_years=10] [per_year=8]
Prints a times: list for fetch_era5_month.py. Per season (DJF: Dec Y - Feb Y+1; JJA: Jun-Aug Y+1),
per_year dates evenly spaced (~11 days apart, beyond synoptic decorrelation) with a per-year offset;
the hour cycles through 00/06/12/18 so the mean has no diurnal bias. 237 MB downloaded per time.
"""
import sys
import numpy as np

season = sys.argv[1]
y0 = int(sys.argv[2]) if len(sys.argv) > 2 else 2010
ny = int(sys.argv[3]) if len(sys.argv) > 3 else 10
per = int(sys.argv[4]) if len(sys.argv) > 4 else 8
times, k = [], 0
for y in range(y0, y0 + ny):
  a, b = (f"{y}-12-01", f"{y + 1}-03-01") if season == "djf" else (f"{y + 1}-06-01", f"{y + 1}-09-01")
  a, b = np.datetime64(a), np.datetime64(b)
  gap = (b - a).astype(int) // per
  for i in range(per):
    times.append(f"{a + np.timedelta64(i * gap + (y % gap), 'D')}T{6 * (k % 4):02d}"); k += 1
print("times:" + ",".join(times))
