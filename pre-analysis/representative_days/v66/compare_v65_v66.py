"""What the model sees in v6.5, in the current v6.6 columns and with each new day set, against the full year 2023.

    python compare_v65_v66.py

Sets compared (profiles as the model reads them: pVREProfile times the availability of the zone's rows):
  v65   current days, supply/pVREProfile_v6.csv, availability of v6.5 (flat 0.685 / 0.685 / 0.733 on the onshore
        wind of Romania, Bulgaria, Hungary), Int_Base_v65_5y
  v66   current days, supply/pVREProfile_v66.csv, availability of v6.6, Int_Base_v66 (current test runs)
  old   current days, corrected series (staging/old), wind availability of Romania, Bulgaria, Hungary at 1
  d0 d2 d0p d1p d2p   new days, corrected series (staging/<set>)
Demand and border prices are rebuilt by the same method for every set (byte for byte equal to the installed files on
the current days), so v65, v66 and old share them.

Reference: the corrected full-year 2023 series of series_v66.py (observed hourly wind for the nine Turkish zones,
Romania, Bulgaria and Hungary; Renewables Ninja at Kartli for Georgia and at the centroid for Armenia and Azerbaijan;
solar = Ninja 2023 with the Global Solar Atlas months and the observed daily width) at the v6.6 levels, and the demand
series of demand_for_days.py (Bulgarian daylight saving hours repaired).

Metrics by country (zones weighted by the 2036 capacity of the v6.6 test Base for wind and solar, by the 2036
energy for demand): yearly and quarterly capacity factor, correlation with the reference on the same hours, mean daily
cycle, share of calm hours, duration curve error (raw, and after scaling each quarter to the reference mean), peak
demand captured, hourly correlations between series, regional residual demand at the 2036 fleet.

Files: Data/repdays_v66/reports/compare_v65.json and compare_v65.md.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EPM = HERE.parents[3]
BS = EPM.parent
ROOT = BS / "Data" / "repdays_v66"
SER, SETS, STAGING, REPORTS = ROOT / "series", ROOT / "sets", ROOT / "staging", ROOT / "reports"
DATA = EPM / "epm" / "input" / "data_blacksea"
BASE_RUN = EPM / "epm" / "output_view" / "v66r_20261225" / "Int_Base_v66" / "output_csv"  # freeze candidate b714c5fd
YEAR = 2023
IDX = pd.date_range("%d-01-01" % YEAR, periods=8760, freq="h", tz="UTC")
Q = ((IDX.month - 1) // 3 + 1).to_numpy()
HOURS = ["t%02d" % i for i in range(1, 25)]
QSTART = {1: "01-01", 2: "04-01", 3: "07-01", 4: "10-01"}
TR = ["Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"]
EU3 = ["Romania", "Bulgaria", "Hungary"]
CAU = ["Georgia", "Armenia", "AzerbaijanMain", "Nakhchivan"]
ZONES = TR + EU3 + CAU
COUNTRIES = {"Türkiye": TR, "Romania": ["Romania"], "Bulgaria": ["Bulgaria"], "Hungary": ["Hungary"],
             "Georgia": ["Georgia"], "Armenia": ["Armenia"], "Azerbaijan": ["AzerbaijanMain", "Nakhchivan"]}
REGIONS = {"Türkiye": TR, "RO+BG+HU": EU3, "Caucasus": CAU}
TECHS = {"Wind": "OnshoreWind", "PV": "PV"}
CALM = 0.05
SETDEF = {
    "v65": dict(days=SETS / "old", prof=DATA / "supply" / "pVREProfile_v6.csv",
                avail=DATA / "supply" / "pAvailabilityCustom_v6.csv", default=DATA / "supply" / "pAvailabilityDefault_v6.csv",
                gen=DATA / "supply" / "pGenDataInput_v63_s5.csv"),
    "v66": dict(days=SETS / "old", prof=DATA / "supply" / "pVREProfile_v66.csv",
                avail=DATA / "supply" / "pAvailabilityCustom_v66.csv", default=DATA / "supply" / "pAvailabilityDefault_v66.csv",
                gen=DATA / "supply" / "pGenDataInput_v66.csv"),
}
TAGS = ("old", "d0", "d1", "d2", "p0", "p1", "p2", "c0", "c1", "c2", "c3")
METHOD = {"v65": "v6.5", "v66": "v6.6 current days", "old": "v6.5 days", "d": "usual", "p": "corridors",
          "c": "corridors + imposed"}
for _t in [t for t in TAGS if (STAGING / t / "supply" / ("pVREProfile_v66%s.csv" % t)).exists()]:
    SETDEF[_t] = dict(days=SETS / _t, prof=STAGING / _t / "supply" / ("pVREProfile_v66%s.csv" % _t),
                      avail=STAGING / _t / "supply" / ("pAvailabilityCustom_v66%s.csv" % _t),
                      default=DATA / "supply" / "pAvailabilityDefault_v66.csv", gen=DATA / "supply" / "pGenDataInput_v66.csv")


def fail(msg):
    sys.exit("compare_v65_v66: " + msg)


def day_rows(folder):
    rd = pd.read_csv(folder / "repr_days.csv")
    rows = []
    for r in rd.itertuples(index=False):
        qi = int(r.season[1])
        start = pd.Timestamp("%d-%s" % (YEAR, QSTART[qi]), tz="UTC") + pd.Timedelta(days=int(r.day) - 1)
        j0 = int((start - IDX[0]) / pd.Timedelta(hours=1))
        if Q[j0] != qi:
            fail("%s: day %s outside %s" % (folder.name, r.day, r.season))
        rows.append((r.season, r.daytype, qi, j0, float(r.weight), str(start.date())))
    pos = np.concatenate([np.arange(r[3], r[3] + 24) for r in rows])
    w = np.repeat([r[4] for r in rows], 24)
    q = np.repeat([r[2] for r in rows], 24)
    return rows, pos, w, q


def availability(d, zone, tech):
    """Quarterly availability (4 values) of the zone's rows of a technology; must be the same on every row."""
    gen = pd.read_csv(d["gen"])
    av = pd.read_csv(d["avail"], encoding="utf-8-sig")
    av = av.rename(columns={av.columns[0]: "g"}).set_index("g")
    de = pd.read_csv(d["default"], encoding="utf-8-sig")
    names = gen[(gen["z"] == zone) & (gen["tech"] == tech)]["g"]
    dflt = de[(de["z"] == zone) & (de["tech"] == tech)][["Q1", "Q2", "Q3", "Q4"]]
    dv = dflt.iloc[0].to_numpy(float) if len(dflt) else np.ones(4)
    vals = [tuple(av.loc[g, ["Q1", "Q2", "Q3", "Q4"]].to_numpy(float)) if g in av.index else tuple(dv) for g in names]
    uniq = sorted(set(vals))
    if not uniq:
        return dv, "default"
    if len(uniq) > 1:
        return np.array(uniq[-1]), "mixed %s" % uniq      # the value of the new builds (default 1) is reported
    return np.array(uniq[0]), "uniform"


def wq(x, w, probs):
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    cw = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return np.interp(probs, cw, xs)


def curve_error(full, sample, w):
    probs = np.linspace(0.005, 0.995, 100)
    rng = full.max() - full.min()
    return float(np.sqrt(np.mean((np.quantile(full, probs) - wq(sample, w, probs)) ** 2)) / rng) if rng > 0 else 0.0


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    c = np.average((x - mx) * (y - my), weights=w)
    return float(c / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def gate_g2bis(tag):
    """Worst P90 gap of gate G2bis (Greece, Hungary) in the price log of a set, percent of the mean."""
    import re
    log = STAGING / tag / "prices_for_days" / "prices_for_days.log"
    if not log.exists():
        return None
    vals = [float(m) for m in re.findall(r"gate G2bis \S+\s+\w+, worst P[0-9]+ ([0-9.]+) percent", log.read_text(encoding="utf-8"))]
    return max(vals) if vals else None


def write_matrix(out):
    """One table: criteria in rows, sets in columns (reports/matrix.md)."""
    S = list(out["sets"])
    val = {}
    vpath = REPORTS / "validation.json"
    if vpath.exists():
        val = json.load(open(vpath, encoding="utf-8"))["sets"]
    cap = out["capacity_2036_MW"]

    def method(s):
        return METHOD.get(s, METHOD.get(s[0], s))

    def weighted(s, f):
        num = den = 0.0
        for cn, c in cap.items():
            if f == "Wind" and cn == "Armenia":
                continue
            num += c[f] * out["sets"][s]["country"]["%s|%s" % (f, cn)]["curve_shape"]
            den += c[f]
        return 100 * num / den

    def pct(a, b):
        return "%d" % round(100 * a / b) if b < 0 and a < 0 else ("%d" % round(100 * a / b) if b > 0 else "0")

    def price_tag(s):
        return "old" if s in ("v65", "v66") else s

    rows = []
    rows.append(("Method", [method(s) for s in S]))
    rows.append(("Wind and solar quarterly energy, worst gap (0 %)", ["%.0f %%" % (100 * max(
        out["sets"][s]["country"]["%s|%s" % (f, cn)]["max_q_energy_gap"] for f in ("Wind", "PV") for cn in cap)) for s in S]))
    rows.append(("Wind shape error, capacity weighted (low)", ["%.1f" % weighted(s, "Wind") for s in S]))
    rows.append(("Solar shape error, capacity weighted (low)", ["%.1f" % weighted(s, "PV") for s in S]))
    r0 = out["sets"][S[0]]["residual"]
    rows.append(("Largest surplus seen, TR / RO+BG+HU / Caucasus (100 %%; year %.1f / %.1f / %.1f GW)" % tuple(
        r0[g]["min_full"] / 1e3 for g in REGIONS), [" / ".join(
            ("%d" % round(100 * out["sets"][s]["residual"][g]["min_days"] / r0[g]["min_full"]))
            if out["sets"][s]["residual"][g]["min_days"] < 0 else "0" for g in REGIONS) for s in S]))
    rows.append(("Hours in surplus, TR / RO+BG+HU (year %.1f / %.1f %%)" % tuple(
        100 * r0[g]["surplus_share_full"] for g in ("Türkiye", "RO+BG+HU")), [" / ".join(
            "%.1f" % (100 * out["sets"][s]["residual"][g]["surplus_share_days"]) for g in ("Türkiye", "RO+BG+HU")) for s in S]))
    rows.append(("Highest net demand seen, TR / RO+BG+HU (100 %)", [" / ".join(
        "%d" % round(100 * out["sets"][s]["residual"][g]["max_days"] / r0[g]["max_full"]) for g in ("Türkiye", "RO+BG+HU"))
        for s in S]))
    rows.append(("Net demand curve error, mean of 3 regions (low)", ["%.1f" % (100 * np.mean(
        [out["sets"][s]["residual"][g]["curve"] for g in REGIONS])) for s in S]))
    rows.append(("Simultaneity between regions, error (low)", ["%.3f" % out["sets"][s]["simultaneity_gap"] for s in S]))
    rows.append(("Correlations of all series, error (low)", ["%.3f" % out["sets"][s]["corr"]["mae_all"] for s in S]))
    lows = []
    for s in S:
        pk = {cn: v["peak_captured"] for cn, v in out["sets"][s]["load"].items()}
        cn = min(pk, key=pk.get)
        lows.append("%.1f %s" % (100 * pk[cn], cn))
    rows.append(("Peak demand reached, lowest country (100 %)", lows))
    spread = []
    for s in S:
        v = val.get(price_tag(s))
        if v is None:
            spread.append("n/a")
            continue
        g = [100 * abs(p["daily_spread_days"] / p["daily_spread_full"] - 1) for p in v["detail"]["prices"].values()]
        spread.append("%.1f %%" % np.mean(g))
    rows.append(("Border prices, mean gap of the daily spread (0 %)", spread))
    pm = pd.read_csv(BASE_RUN / "pPlantMerged.csv").drop_duplicates()
    capzt = pm[(pm["attribute"] == "CapacityPlant") & (pm["y"] == 2036)].groupby(["z", "tech"])["value"].sum()
    resc = []
    for s in S:
        f = STAGING / s / ("vre_for_days_%s.json" % s)
        if not f.exists():
            resc.append("none (no rescale)" if s in ("v65", "v66") else "n/a")
            continue
        fac = json.load(open(f, encoding="utf-8"))["factors"]
        big = [(abs(np.log(x)), x, k) for k, x in fac.items()
               if x and not k.startswith("GEC_") and capzt.get((k.split("|")[0], k.split("|")[1]), 0.0) >= 500]
        _, x, k = max(big)
        z, tech, qq = k.split("|")
        resc.append("%.2f %s %s %s" % (x, z, {"OnshoreWind": "wind", "OffshoreWind": "offshore", "PV": "solar"}[tech], qq))
    rows.append(("Largest wind or solar rescale, zones of 500 MW or more in 2036 (1.00)", resc))
    rows.append(("Price check 2024 and 2025, G2bis worst (under 15)", [
        ("%.1f" % gate_g2bis(price_tag(s))) if gate_g2bis(price_tag(s)) is not None else "n/a" for s in S]))
    L = ["# Matrix of the day sets (v6.6 step 3a, corrected series)", "",
         "| Criterion (target) | " + " | ".join(S) + " |", "|---" * (len(S) + 1) + "|"]
    L += ["| %s | %s |" % (k, " | ".join(v)) for k, v in rows]
    (REPORTS / "matrix.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    fam = {"Load": pd.read_parquet(SER / "load_2023_zones_select.parquet"),
           "Wind": pd.read_parquet(SER / "wind_onshore_2023.parquet"), "PV": pd.read_parquet(SER / "pv_2023.parquet")}
    REF = {(f, z): fam[f][z].to_numpy(float) for f in fam for z in ZONES}
    pm = pd.read_csv(BASE_RUN / "pPlantMerged.csv").drop_duplicates()
    cap = pm[(pm["attribute"] == "CapacityPlant") & (pm["y"] == 2036)].groupby(["z", "tech"])["value"].sum()
    fc = pd.read_csv(DATA / "load" / "pDemandForecast_v63_trzonal.csv")
    energy = fc[fc["type"] == "Energy"].set_index("z")["2036"].astype(float)
    off = pd.read_parquet(SER / "wind_offshore_2023.parquet")

    def cw(zs, tech):
        c = np.array([cap.get((z, tech), 0.0) for z in zs])
        return c / c.sum() if c.sum() > 0 else np.ones(len(zs)) / len(zs)

    # reference country series
    REFC = {}
    for cn, zs in COUNTRIES.items():
        for f, tech in TECHS.items():
            REFC[(f, cn)] = sum(wt * REF[(f, z)] for wt, z in zip(cw(zs, tech), zs))
        REFC[("Load", cn)] = sum(energy.get(z, 0.0) * REF[("Load", z)] / REF[("Load", z)].sum() for z in zs)
    out = {"sets": {}, "days": {}, "availability": {}, "capacity_2036_MW": {}}
    for cn, zs in COUNTRIES.items():
        out["capacity_2036_MW"][cn] = {f: round(float(sum(cap.get((z, t), 0.0) for z in zs))) for f, t in TECHS.items()}
    full_series = {}
    for cn in COUNTRIES:
        for f in ("Load", "Wind", "PV"):
            full_series["%s_%s" % (f, cn)] = REFC[(f, cn)]
    names = list(full_series)
    FULL = np.vstack([full_series[n] for n in names])
    full_corr = np.corrcoef(FULL)
    # residual demand reference, full year (corrected series)
    def residual(get_load, get_wind, get_pv, get_off, n):
        res = {}
        for reg, zs in REGIONS.items():
            r = np.zeros(n)
            for z in zs:
                ld = get_load(z)
                r += energy.get(z, 0.0) * 1e3 * ld - cap.get((z, "OnshoreWind"), 0.0) * get_wind(z) \
                    - cap.get((z, "OffshoreWind"), 0.0) * get_off(z) - cap.get((z, "PV"), 0.0) * get_pv(z)
            res[reg] = r
        return res
    LN = {z: REF[("Load", z)] / REF[("Load", z)].sum() for z in ZONES}
    RES_FULL = residual(lambda z: LN[z], lambda z: REF[("Wind", z)], lambda z: REF[("PV", z)],
                        lambda z: off[z].to_numpy(float) if z in off.columns else np.zeros(8760), 8760)

    for name, d in SETDEF.items():
        rows, pos, w, q = day_rows(d["days"])
        out["days"][name] = [(r[0], r[1], r[5], r[4]) for r in rows]
        prof = pd.read_csv(d["prof"]).set_index(["zone", "tech", "season", "daytype"])[HOURS]
        P = {}
        for z in ZONES:
            for tech in ("OnshoreWind", "OffshoreWind", "PV"):
                if (z, tech, rows[0][0], rows[0][1]) not in prof.index:
                    continue
                x = np.concatenate([prof.loc[(z, tech, r[0], r[1])].to_numpy(float) for r in rows])
                a, kind = availability(d, z, tech)
                out["availability"].setdefault(name, {})["%s|%s" % (z, tech)] = [list(np.round(a, 4)), kind]
                P[(tech, z)] = x * a[q - 1]
        res = {"zone": {}, "country": {}, "corr": {}, "residual": {}, "load": {}}
        # zone level, wind and solar
        for z in ZONES:
            for f, tech in TECHS.items():
                if (tech, z) not in P:
                    continue
                x, ref = P[(tech, z)], REF[(f, z)]
                res["zone"]["%s|%s" % (f, z)] = {
                    "cf": float(np.average(x, weights=w)), "cf_ref": float(ref.mean()),
                    "cf_q": [float(np.average(x[q == k], weights=w[q == k])) for k in (1, 2, 3, 4)],
                    "cf_q_ref": [float(ref[Q == k].mean()) for k in (1, 2, 3, 4)],
                    "corr_same_hours": wcorr(x, ref[pos], w)}
        # hour alignment check of the v6.5 and v6.6 solar profiles (best shift of the labels, hours)
        if name in ("v65", "v66"):
            al = {}
            for z in ZONES:
                if ("PV", z) not in P:
                    continue
                x = P[("PV", z)].reshape(-1, 24)
                ref = REF[("PV", z)][pos].reshape(-1, 24)
                best = max(range(-3, 4), key=lambda s: wcorr(np.roll(x, s, axis=1).ravel(), ref.ravel(), w))
                al[z] = best
            res["pv_label_shift_best"] = al
        # country level
        SC = {}
        for cn, zs in COUNTRIES.items():
            for f, tech in TECHS.items():
                wts = cw(zs, tech)
                x = sum(wt * P[(tech, z)] for wt, z in zip(wts, zs) if (tech, z) in P)
                ref = REFC[(f, cn)]
                SC["%s_%s" % (f, cn)] = x
                xs = x.copy()
                for k in (1, 2, 3, 4):      # shape only: each quarter scaled to the reference mean
                    m = q == k
                    xs[m] = x[m] * ref[Q == k].mean() / np.average(x[m], weights=w[m]) if np.average(x[m], weights=w[m]) > 0 else x[m]
                cyc = np.array([np.average(x.reshape(-1, 24)[:, h], weights=w[::24]) for h in range(24)])
                cyc_ref = ref.reshape(-1, 24).mean(axis=0)
                res["country"]["%s|%s" % (f, cn)] = {
                    "cf": float(np.average(x, weights=w)), "cf_ref": float(ref.mean()),
                    "cf_q": [float(np.average(x[q == k], weights=w[q == k])) for k in (1, 2, 3, 4)],
                    "cf_q_ref": [float(ref[Q == k].mean()) for k in (1, 2, 3, 4)],
                    "corr_same_hours": wcorr(x, ref[pos], w),
                    "cycle_corr": float(np.corrcoef(cyc, cyc_ref)[0, 1]),
                    "cycle_amp_ratio": float((cyc.max() - cyc.min()) / cyc.mean() / ((cyc_ref.max() - cyc_ref.min()) / cyc_ref.mean())),
                    "cycle_peak_hour_utc": [int(cyc.argmax()), int(cyc_ref.argmax())],
                    "calm_share": [float(np.average(x < CALM, weights=w)), float((ref < CALM).mean())],
                    "curve_raw": float(np.mean([curve_error(ref[Q == k], x[q == k], w[q == k]) for k in (1, 2, 3, 4)])),
                    "curve_shape": float(np.mean([curve_error(ref[Q == k], xs[q == k], w[q == k]) for k in (1, 2, 3, 4)])),
                    "max_q_energy_gap": float(max(abs(np.average(x[q == k], weights=w[q == k]) / ref[Q == k].mean() - 1)
                                                  for k in (1, 2, 3, 4)))}
            ld = REFC[("Load", cn)]
            x = ld[pos]
            SC["Load_%s" % cn] = x
            res["load"][cn] = {
                "peak_captured": float(x.max() / ld.max()),
                "min_captured": float(ld.min() / x.min()),
                "max_q_mean_gap": float(max(abs(np.average(x[q == k], weights=w[q == k]) / ld[Q == k].mean() - 1) for k in (1, 2, 3, 4))),
                "curve": float(np.mean([curve_error(ld[Q == k], x[q == k], w[q == k]) for k in (1, 2, 3, 4)]))}
        # correlations between all country series, against the full year
        X = np.vstack([SC[n] for n in names])
        ww = w / w.sum()
        mu = (X * ww).sum(axis=1, keepdims=True)
        cov = ((X - mu) * ww) @ (X - mu).T
        sd = np.sqrt(np.diag(cov))
        smp = cov / np.outer(sd, sd)
        iu = np.triu_indices(len(names), 1)
        res["corr"]["mae_all"] = float(np.mean(np.abs(full_corr[iu] - smp[iu])))
        for cn in COUNTRIES:
            idx = [i for i, n in enumerate(names) if n.endswith("_" + cn)]
            errs = [abs(full_corr[i, j] - smp[i, j]) for i, j in zip(*iu) if i in idx or j in idx]
            res["corr"]["mae_" + cn] = float(np.mean(errs))
        pairs = [("Wind_Türkiye", "Wind_Romania"), ("Wind_Türkiye", "Wind_Bulgaria"), ("Wind_Romania", "Wind_Bulgaria"),
                 ("Wind_Romania", "Wind_Hungary"), ("Wind_Türkiye", "Wind_Georgia"), ("Wind_Georgia", "Wind_Azerbaijan"),
                 ("Load_Türkiye", "Load_Romania"), ("Load_Türkiye", "Wind_Türkiye"), ("Load_Romania", "Wind_Romania"),
                 ("PV_Türkiye", "PV_Romania"), ("Load_Georgia", "Load_Armenia")]
        res["corr"]["pairs"] = {"%s | %s" % (a, b): [round(float(full_corr[names.index(a), names.index(b)]), 3),
                                                    round(float(smp[names.index(a), names.index(b)]), 3)] for a, b in pairs}
        # residual demand on the days with the set's own profiles
        RS = residual(lambda z: LN[z][pos], lambda z: P[("OnshoreWind", z)], lambda z: P[("PV", z)],
                      lambda z: P[("OffshoreWind", z)] if ("OffshoreWind", z) in P else np.zeros(len(pos)), len(pos))
        for reg in REGIONS:
            full, smp_r = RES_FULL[reg], RS[reg]
            res["residual"][reg] = {"max_full": float(full.max()), "max_days": float(smp_r.max()),
                                    "min_full": float(full.min()), "min_days": float(smp_r.min()),
                                    "curve": float(np.mean([curve_error(full[Q == k], smp_r[q == k], w[q == k]) for k in (1, 2, 3, 4)])),
                                    "mean_gap": float(np.average(smp_r, weights=w) / full.mean() - 1),
                                    "surplus_share_full": float((full < 0).mean()),
                                    "surplus_share_days": float(np.average(smp_r < 0, weights=w))}
        # simultaneity: hourly correlation of the regional residual demands, days against the full year
        pairs_r = [("Türkiye", "RO+BG+HU"), ("Türkiye", "Caucasus"), ("Caucasus", "RO+BG+HU")]
        res["simultaneity"] = {"%s | %s" % (a, b): [float(np.corrcoef(RES_FULL[a], RES_FULL[b])[0, 1]),
                                                   wcorr(RS[a], RS[b], w)] for a, b in pairs_r}
        res["simultaneity_gap"] = float(np.mean([abs(v[1] - v[0]) for v in res["simultaneity"].values()]))
        out["sets"][name] = res
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / "compare_v65.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float, ensure_ascii=False)
    write_matrix(out)
    # compact markdown
    S = list(SETDEF)
    L = ["# v6.5, v6.6 and the new day sets against the full year 2023", ""]
    for f in TECHS:
        for key, lab, fmt in [("cf", "yearly CF", "%.3f"), ("corr_same_hours", "correlation with the reference, same hours", "%.2f"),
                              ("cycle_corr", "mean daily cycle, correlation", "%.2f"), ("curve_shape", "duration curve error, shape only", "%.3f"),
                              ("max_q_energy_gap", "largest quarterly energy gap", "%.1%")]:
            L += ["## %s, %s" % (f, lab), "", "| country | ref | " + " | ".join(S) + " |", "|---" * (len(S) + 2) + "|"]
            for cn in COUNTRIES:
                v = [out["sets"][s]["country"]["%s|%s" % (f, cn)] for s in S]
                ref = "%.3f" % v[0]["cf_ref"] if key == "cf" else ""
                cells = [("%.1f%%" % (100 * x[key])) if fmt == "%.1%" else (fmt % x[key]) for x in v]
                L.append("| %s | %s | %s |" % (cn, ref, " | ".join(cells)))
            L.append("")
    L += ["## Demand: peak captured / curve error", "", "| country | " + " | ".join(S) + " |", "|---" * (len(S) + 1) + "|"]
    for cn in COUNTRIES:
        L.append("| %s | %s |" % (cn, " | ".join("%.3f / %.3f" % (out["sets"][s]["load"][cn]["peak_captured"], out["sets"][s]["load"][cn]["curve"]) for s in S)))
    L += ["", "## Residual demand at the 2036 fleet: max and min on the days (GW), full year in the header", ""]
    for reg in REGIONS:
        r0 = out["sets"]["v65"]["residual"][reg]
        L.append("- %s (year: max %.1f, min %.1f): %s" % (reg, r0["max_full"] / 1e3, r0["min_full"] / 1e3, ", ".join(
            "%s %.1f / %.1f" % (s, out["sets"][s]["residual"][reg]["max_days"] / 1e3, out["sets"][s]["residual"][reg]["min_days"] / 1e3) for s in S)))
    L += ["", "## Correlation error by country (mean absolute gap over all pairs that involve it)", "",
          "| country | " + " | ".join(S) + " |", "|---" * (len(S) + 1) + "|"]
    for cn in COUNTRIES:
        L.append("| %s | %s |" % (cn, " | ".join("%.3f" % out["sets"][s]["corr"]["mae_" + cn] for s in S)))
    L += ["", "PV label shift check (best shift in hours, 0 = labels aligned): v65 %s, v66 %s" % (
        out["sets"]["v65"].get("pv_label_shift_best"), out["sets"]["v66"].get("pv_label_shift_best"))]
    (REPORTS / "compare_v65.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
