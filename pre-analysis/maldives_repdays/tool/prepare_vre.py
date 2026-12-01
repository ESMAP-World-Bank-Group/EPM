"""Make the VRE input for the representative days: weather year 2019, wind at its long-term level.

2019 matches the load year, but its wind was 16% below the 2015-2023 mean (2nd lowest of 9 years).
Agreed with the data provider (email of 13 Nov 2026): keep the 2019 hours, scale wind to the
2015-2023 mean. For each zone and wind tech:

    cf_new = min(k * cf_2019, cap)

cap = the highest hourly CF in 2015-2023 (the turbine's farm-level maximum), and k is solved so
that the 2019 mean equals the 2015-2023 mean. Solar is not changed (2019 is 2% below the mean).

Input : vre_hourly_2015_2023.csv (pre-analysis/maldives_vre build_profiles.py output)
Output: inputs/vre_hourly_2019_windLT.csv (same layout as vre_hourly_2020.csv)
        inputs/vre_hourly_2019_windLT_scaling.csv (k, cap, means, capped hours)

    C:\\GAMS\\52\\GMSPython\\python.exe prepare_vre.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

# output of pre-analysis/maldives_vre/scripts/build_profiles.py (out/ is not committed; rebuild it first)
MULTI_YEAR = cfg.REPO / "pre-analysis" / "maldives_vre" / "scripts" / "out" / "vre_hourly_2015_2023.csv"
YEAR = 2019
OUT = cfg.INPUTS / f"vre_hourly_{YEAR}_windLT.csv"


def solve_k(cf, target, cap):
    """k such that mean(min(k * cf, cap)) == target (bisection; the mean rises with k)."""
    lo, hi = 1.0, 3.0
    for _ in range(100):
        k = (lo + hi) / 2
        if np.minimum(k * cf, cap).mean() < target:
            lo = k
        else:
            hi = k
    return (lo + hi) / 2


def main():
    a = pd.read_csv(MULTI_YEAR, index_col=0, parse_dates=True)
    y = a[a.index.year == YEAR].copy()
    assert len(y) == 8760 and not y.isna().any().any(), f"{YEAR} incomplete"
    rows = []
    for c in y.columns:
        if "Wind" not in c:
            continue
        target, cap = a[c].mean(), a[c].max()
        k = solve_k(y[c].to_numpy(), target, cap)
        new = np.minimum(k * y[c], cap)
        rows.append({"series": c, "mean_2015_2023": target, "mean_2019": y[c].mean(), "k": k, "cap": cap,
                     "hours_capped": int((k * y[c] > cap).sum()), "mean_2019_scaled": new.mean()})
        y[c] = new
    y.round(4).to_csv(OUT)
    s = pd.DataFrame(rows)
    s.to_csv(OUT.with_name(OUT.stem + "_scaling.csv"), index=False)
    print(s.round(4).to_string(index=False))
    print(f"[prepare_vre] wrote {OUT}")


if __name__ == "__main__":
    main()
