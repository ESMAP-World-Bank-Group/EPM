"""Renewable floor of the sensitivity B1_refloor, from the capacity mix of the baseline run B1 in 2030.

Target: Mission 300 National Energy Compact of Ghana (2025), PDF p. 7: "Increasing renewable energy generation from 4%
to 10% by 2030"; PDF p. 8: "deploy 200MW of battery energy storage capacity by 2030". The 4% is the share of the
installed capacity of renewables other than large hydro in 2025 (Medium-Term Development Plan, PDF p. 21: "205 MW
(4%)"); as a share of generation 2025 would be 0.8% (207 of 27,015 GWh, Energy Outlook 2026). So the floor is read
as capacity: solar and wind at 10% of the installed capacity in 2030 (storage left out), plus 200 MW of batteries.

The solar to add, X, solves (R + X) / (T + X) = 0.10 with R and T the non-hydro renewable and total capacity of B1 in
2030; it enters as a committed plant of 2030 at the candidate's costs. Batteries: 200 MW, 4 hours (the candidate's
duration; the Compact gives none).

Usage (epm_env): python -I gha_re_floor.py B1_RUN_DIR   ->  extracted/gha_RE_floor.csv
"""
import csv, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import gams.transfer as gt

run = Path(sys.argv[1])
d = gt.Container(str(run / "epmresults.gdx"))["pCapacityTechFuel"].records
d = d[d.iloc[:, 0].astype(str).str.startswith("Ghana") & (d.iloc[:, 3] == "2030")]   # both zones
cap = {}
for _, r in d.iterrows():
    k = (str(r.iloc[1]), str(r.iloc[2])); cap[k] = cap.get(k, 0.0) + float(r.iloc[-1])
T = sum(v for (t, f), v in cap.items() if t != "Storage")
R = sum(v for (t, f), v in cap.items() if f in ("Solar", "Wind", "Biomass"))
X = max(0.0, (0.10 * T - R) / 0.90)
out = Path(__file__).parent / "extracted" / "gha_RE_floor.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["item", "value"])
    for k, v in (("total_capacity_2030_mw", T), ("non_hydro_re_2030_mw", R), ("share_2030", R / T),
                 ("solar_to_add_mw", X), ("battery_mw", 200.0), ("battery_mwh", 800.0)):
        w.writerow([k, round(v, 4)])
print(f"B1 2030: {R:.0f} of {T:.0f} MW ({R / T:.1%}); solar to add {X:.1f} MW -> {out.name}")
