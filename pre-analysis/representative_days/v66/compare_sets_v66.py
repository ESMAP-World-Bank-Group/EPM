"""One comparison table of the day sets from reports/validation.json (and the rescaling factors when staged).

    python compare_sets_v66.py

Columns: quarterly mean error of wind and solar before rescaling (mean over zones and quarters), mean absolute error of
the hourly correlations, residual demand curve error (mean of the three regions), share of the yearly highest and
lowest residual demand of Türkiye and of Romania with Bulgaria and Hungary reached on the days, price curve error and
daily price spread gap, median rescaling factor gap of wind and solar profiles. Written to reports/compare_sets.md.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
BS = HERE.parents[4]
REP = BS / "Data" / "repdays_v66" / "reports"
STAGING = BS / "Data" / "repdays_v66" / "staging"


def factors(tag):
    p = STAGING / tag / ("vre_for_days_%s.json" % tag)
    if not p.exists():
        return None, None
    f = json.load(open(p))["factors"]
    out = []
    for tech in ("OnshoreWind", "PV"):
        v = np.array([x for k, x in f.items() if ("|%s|" % tech) in k and x is not None and not k.startswith("GEC")])
        out.append(float(np.median(np.abs(v - 1))))
    return out


def main():
    d = json.load(open(REP / "validation.json", encoding="utf-8"))
    L = ["| set | wind mean err | solar mean err | corr MAE | residual curve | TR peak / surplus reached | EU3 peak / surplus reached | price curve | price spread gap | rescale wind / solar |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in d["sets"].items():
        su, de = s["summary"], s["detail"]
        r = de["residual"]
        tr, eu = r["Türkiye"], r["RO+BG+HU"]
        fw, fs = factors(name)
        L.append("| %s | %.1f%% | %.1f%% | %.3f | %.4f | %.2f / %.2f | %.2f / %.2f | %.4f | %+.1f%% | %s |" % (
            name, 100 * su["families"]["Wind"]["mean_abs_err"], 100 * su["families"]["PV"]["mean_abs_err"], su["corr_mae"],
            float(np.mean(list(su["residual_curve"].values()))), tr["max_days_MW"] / tr["max_full_MW"],
            tr["min_days_MW"] / tr["min_full_MW"], eu["max_days_MW"] / eu["max_full_MW"], eu["min_days_MW"] / eu["min_full_MW"],
            su["price_curve"], 100 * su["price_daily_spread_gap"],
            "n/a" if fw is None else "%.3f / %.3f" % (fw, fs)))
    (REP / "compare_sets.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
