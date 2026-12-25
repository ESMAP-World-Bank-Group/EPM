"""How well each set of representative days reproduces the full year (v6.6, step 3a).

    python validate_v66.py [--sets old d0 d1 d2] [--load PATH]

Every set is scored on the same full-year 2023 series (the corrected series of series_v66.py and demand_for_days.py),
so the current days ("old") and the new sets compare on equal terms. A set reproduces the year through its days and
weights: each hour of a day stands for weight hours of its quarter.

Scores, by quarter and series (16 zones; demand, onshore wind, solar):
  mean     relative error of the quarterly mean before any rescaling (for wind and solar it is the factor the
           profiles of the set will need to keep the quarterly energy exact);
  curve    error of the duration curve: root mean square gap over 100 quantiles, in share of the series' range;
  corr     mean absolute error of the hourly correlations between all pairs of series, and named key pairs;
  peak     highest demand of each zone on the days, in share of its 2023 maximum;
  residual demand minus wind and solar at the 2036 fleet and demand of the v6.6 test Base (Int_Base_v66 of
           output_view/v66r_20261225, freeze candidate), for Türkiye, Romania with Bulgaria and Hungary, and the Caucasus: curve error,
           highest and lowest hour captured;
  prices   TYNDP 2026 NT+ hourly prices of the external nodes in 2035 and 2040, read as the border price files read
           them (three weather scenarios weighted, capped at 300 EUR/MWh, UTC, the day positions on the 2025 calendar):
           curve error and the mean daily spread (highest minus lowest hour of a day) against the full year.

Files: Data/repdays_v66/reports/validation.json and validation.md.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EPM = HERE.parents[3]
BS = EPM.parent
SER = BS / "Data" / "repdays_v66" / "series"
SETS = BS / "Data" / "repdays_v66" / "sets"
REPORTS = BS / "Data" / "repdays_v66" / "reports"
DATA = EPM / "epm" / "input" / "data_blacksea"
BASE_RUN = EPM / "epm" / "output_view" / "v66r_20261225" / "Int_Base_v66" / "output_csv"  # freeze candidate b714c5fd
TYNDP = EPM / "pre-analysis" / "output_tyndp" / "hourly"
YEAR = 2023
IDX = pd.date_range("%d-01-01" % YEAR, periods=8760, freq="h", tz="UTC")
Q = ((IDX.month - 1) // 3 + 1).to_numpy()
QSTART = {1: "01-01", 2: "04-01", 3: "07-01", 4: "10-01"}
TR = ["Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"]
EU3 = ["Romania", "Bulgaria", "Hungary"]
CAU = ["Georgia", "Armenia", "AzerbaijanMain", "Nakhchivan"]
ZONES = TR + EU3 + CAU
REGIONS = {"Türkiye": TR, "RO+BG+HU": EU3, "Caucasus": CAU}
NODES = {"Serbia": "RS00", "NorthMacedonia": "MK00", "Greece": "GR00", "Moldova": "MD00", "Ukraine": "UA00",
         "Austria": "AT00", "Slovakia": "SK00", "Croatia": "HR00", "Slovenia": "SI00"}
PRICE_CAP_EUR, CLOCK_SHIFT = 300.0, 1
KEY_PAIRS = [("Wind_Romania", "Wind_Bulgaria"), ("Wind_Romania", "Wind_Hungary"), ("Wind_WestAna", "Wind_Bulgaria"),
             ("Wind_Trakia", "Wind_Bulgaria"), ("Wind_WestAna", "Wind_Romania"), ("Wind_Georgia", "Wind_WestAna"),
             ("PV_CenterAna", "PV_Romania"), ("Load_CenterAna", "Load_Romania"), ("Load_NorthWest", "PV_NorthWest"),
             ("Load_NorthWest", "Wind_WestAna"), ("Load_Georgia", "Load_Armenia")]


def fail(msg):
    sys.exit("validate_v66: " + msg)


def day_hours(folder):
    """Positions in the 8,760 hours and weights of the hours of a set."""
    rd = pd.read_csv(folder / "repr_days.csv")
    pos, w, q, key = [], [], [], []
    for r in rd.itertuples(index=False):
        qi = int(r.season[1])
        start = pd.Timestamp("%d-%s" % (YEAR, QSTART[qi]), tz="UTC") + pd.Timedelta(days=int(r.day) - 1)
        j0 = int((start - IDX[0]) / pd.Timedelta(hours=1))
        if Q[j0] != qi:
            fail("%s: day %s of %s falls outside its quarter" % (folder.name, r.day, r.season))
        pos += list(range(j0, j0 + 24))
        w += [float(r.weight)] * 24
        q += [qi] * 24
        key += [(r.season, r.daytype)] * 24
    return np.array(pos), np.array(w), np.array(q)


def wquantiles(x, w, probs):
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    cw = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return np.interp(probs, cw, xs)


def curve_error(full, sample, w):
    probs = np.linspace(0.005, 0.995, 100)
    a = np.quantile(full, probs)
    b = wquantiles(sample, w, probs)
    rng = full.max() - full.min()
    return float(np.sqrt(np.mean((a - b) ** 2)) / rng) if rng > 0 else 0.0


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


def load_series(load_path):
    fam = {"Load": pd.read_parquet(load_path), "PV": pd.read_parquet(SER / "pv_2023.parquet"),
           "Wind": pd.read_parquet(SER / "wind_onshore_2023.parquet")}
    cols = {}
    for f, df in fam.items():
        for z in ZONES:
            cols["%s_%s" % (f, z)] = df[z].to_numpy(dtype=float)
    return pd.DataFrame(cols, index=IDX)


def residual_series(S):
    """Hourly residual demand (MW) by region at the 2036 fleet and demand of the v6.6 test Base."""
    pm = pd.read_csv(BASE_RUN / "pPlantMerged.csv").drop_duplicates()
    cap = pm[(pm["attribute"] == "CapacityPlant") & (pm["y"] == 2036)].groupby(["z", "tech"])["value"].sum()
    fc = pd.read_csv(DATA / "load" / "pDemandForecast_v63_trzonal.csv")
    energy = fc[fc["type"] == "Energy"].set_index("z")["2036"].astype(float)  # GWh
    off = pd.read_parquet(SER / "wind_offshore_2023.parquet")
    out, info = {}, {}
    for reg, zs in REGIONS.items():
        r = np.zeros(8760)
        for z in zs:
            ld = S["Load_%s" % z].to_numpy()
            dem = energy.get(z, 0.0) * 1e3 * ld / ld.sum()
            wind = cap.get((z, "OnshoreWind"), 0.0) * S["Wind_%s" % z].to_numpy()
            if z in off.columns:
                wind = wind + cap.get((z, "OffshoreWind"), 0.0) * off[z].to_numpy()
            pv = cap.get((z, "PV"), 0.0) * S["PV_%s" % z].to_numpy()
            r += dem - wind - pv
        out[reg] = r
        info[reg] = {"demand_TWh_2036": round(float(sum(energy.get(z, 0.0) for z in zs)) / 1e3, 1),
                     "wind_GW": round(float(sum(cap.get((z, t), 0.0) for z in zs for t in ("OnshoreWind", "OffshoreWind"))) / 1e3, 1),
                     "pv_GW": round(float(sum(cap.get((z, "PV"), 0.0) for z in zs)) / 1e3, 1)}
    return pd.DataFrame(out, index=IDX), info


def price_series():
    """TYNDP 2026 NT+ hourly prices of the external nodes, 2035 and 2040, as the border price files read them."""
    hourly = pd.read_parquet(TYNDP / "tyndp26_ntplus_hourly.parquet")
    hourly = hourly[(hourly["kind"] == "price") & hourly["node"].isin(NODES.values())]
    wts = pd.read_csv(TYNDP / "ws_weights.csv", dtype={"ws": str})
    wts["ws"] = wts["ws"].str.zfill(3)
    out = {}
    for zone, node in NODES.items():
        for year in (2035, 2040):
            v = np.zeros(8760)
            for ws, wt in zip(wts.loc[wts["year"] == year, "ws"], wts.loc[wts["year"] == year, "weight"]):
                g = hourly[(hourly["node"] == node) & (hourly["year"] == year) & (hourly["ws"].astype(str).str.zfill(3) == ws)]
                s = g.sort_values("hour")["value"].to_numpy(float)
                if len(s) != 8760:
                    fail("TYNDP %s %d WS%s: %d hours" % (node, year, ws, len(s)))
                v = v + wt * np.minimum(s, PRICE_CAP_EUR)
            out["%s_%d" % (zone, year)] = np.roll(v, -CLOCK_SHIFT)
    return pd.DataFrame(out, index=IDX)


def score(name, S, R, P):
    pos, w, q = day_hours(SETS / name)
    res = {"mean": {}, "curve": {}, "peak": {}, "residual": {}, "prices": {}}
    for c in S.columns:
        x = S[c].to_numpy()
        res["mean"][c], res["curve"][c] = {}, {}
        for qi in (1, 2, 3, 4):
            m = q == qi
            full = x[Q == qi]
            smp = x[pos[m]]
            res["mean"][c]["Q%d" % qi] = float(np.average(smp, weights=w[m]) / full.mean() - 1) if full.mean() > 0 else 0.0
            res["curve"][c]["Q%d" % qi] = curve_error(full, smp, w[m])
        if c.startswith("Load_"):
            res["peak"][c[5:]] = float(x[pos].max() / x.max())
    # correlations on the whole year (hourly), all pairs and key pairs
    X = S.to_numpy()
    full_c = np.corrcoef(X.T)
    smp = X[pos]
    ww = w / w.sum()
    mu = (smp * ww[:, None]).sum(axis=0)
    cov = ((smp - mu) * ww[:, None]).T @ (smp - mu)
    sd = np.sqrt(np.diag(cov))
    smp_c = cov / np.outer(sd, sd)
    iu = np.triu_indices(len(S.columns), 1)
    res["corr_mae_all_pairs"] = float(np.nanmean(np.abs(full_c[iu] - smp_c[iu])))
    cols = list(S.columns)
    res["corr_key_pairs"] = {"%s | %s" % (a, b): [round(float(full_c[cols.index(a), cols.index(b)]), 3),
                                                  round(float(smp_c[cols.index(a), cols.index(b)]), 3)]
                             for a, b in KEY_PAIRS if a in cols and b in cols}
    for reg in R.columns:
        x = R[reg].to_numpy()
        res["residual"][reg] = {"curve_by_quarter": {"Q%d" % qi: curve_error(x[Q == qi], x[pos[q == qi]], w[q == qi])
                                                     for qi in (1, 2, 3, 4)},
                                "max_captured": float(x[pos].max() / x.max()),
                                "min_full_MW": float(x.min()), "min_days_MW": float(x[pos].min()),
                                "max_full_MW": float(x.max()), "max_days_MW": float(x[pos].max())}
    for c in P.columns:
        x = P[c].to_numpy()
        full_spread = np.mean([x[i:i + 24].max() - x[i:i + 24].min() for i in range(0, 8760, 24)])
        smp_spread = np.average([x[pos[i:i + 24]].max() - x[pos[i:i + 24]].min() for i in range(0, len(pos), 24)],
                                weights=w[::24])
        res["prices"][c] = {"curve_by_quarter": {"Q%d" % qi: curve_error(x[Q == qi], x[pos[q == qi]], w[q == qi])
                                                 for qi in (1, 2, 3, 4)},
                            "daily_spread_full": float(full_spread), "daily_spread_days": float(smp_spread),
                            "mean_ratio_before_rescale": float(np.average(x[pos], weights=w) / x.mean())}
    return res


def summary(res):
    fam = {}
    for f in ("Load", "Wind", "PV"):
        ms = [abs(v) for c, d in res["mean"].items() if c.startswith(f + "_") for v in d.values()]
        cs = [v for c, d in res["curve"].items() if c.startswith(f + "_") for v in d.values()]
        fam[f] = {"mean_abs_err": float(np.mean(ms)), "mean_max_err": float(np.max(ms)), "curve_err": float(np.mean(cs))}
    reg = {r: float(np.mean(list(v["curve_by_quarter"].values()))) for r, v in res["residual"].items()}
    pr = float(np.mean([np.mean(list(v["curve_by_quarter"].values())) for v in res["prices"].values()]))
    spread = float(np.mean([v["daily_spread_days"] / v["daily_spread_full"] - 1 for v in res["prices"].values()]))
    peaks = res["peak"]
    return {"families": fam, "corr_mae": res["corr_mae_all_pairs"], "residual_curve": reg, "price_curve": pr,
            "price_daily_spread_gap": spread, "peak_min": float(min(peaks.values())),
            "peak_zone_min": min(peaks, key=peaks.get)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["old", "d0", "d1", "d2"])
    ap.add_argument("--load", default=str(SER / "load_2023_zones.parquet"))
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    S = load_series(args.load)
    R, info = residual_series(S)
    P = price_series()
    out = {"residual_fleet_2036": info, "sets": {}}
    for name in args.sets:
        if not (SETS / name / "repr_days.csv").exists():
            print("skip", name)
            continue
        res = score(name, S, R, P)
        out["sets"][name] = {"summary": summary(res), "detail": res}
    with open(REPORTS / "validation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    L = ["# Representative days: how well each set reproduces 2023", "",
         "Residual demand at the 2036 fleet of the v6.6 test Base: %s" % info, "",
         "| set | demand mean err | wind mean err | solar mean err | demand curve | wind curve | solar curve | corr MAE |"
         " residual curve TR / EU3 / CAU | price curve | price daily spread gap | lowest peak captured |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, d in out["sets"].items():
        s = d["summary"]
        f = s["families"]
        L.append("| %s | %.2f%% (max %.1f%%) | %.2f%% (max %.1f%%) | %.2f%% (max %.1f%%) | %.4f | %.4f | %.4f | %.4f | %s | %.4f | %+.1f%% | %.3f %s |" % (
            name, 100 * f["Load"]["mean_abs_err"], 100 * f["Load"]["mean_max_err"], 100 * f["Wind"]["mean_abs_err"],
            100 * f["Wind"]["mean_max_err"], 100 * f["PV"]["mean_abs_err"], 100 * f["PV"]["mean_max_err"],
            f["Load"]["curve_err"], f["Wind"]["curve_err"], f["PV"]["curve_err"], s["corr_mae"],
            " / ".join("%.4f" % v for v in s["residual_curve"].values()), s["price_curve"],
            100 * s["price_daily_spread_gap"], s["peak_min"], s["peak_zone_min"]))
    L += ["", "## Key hourly correlations (full year, days)", ""]
    for name, d in out["sets"].items():
        L.append("- %s: %s" % (name, d["detail"]["corr_key_pairs"]))
    L += ["", "## Residual demand extremes (MW, full year against days)", ""]
    for name, d in out["sets"].items():
        L.append("- %s: %s" % (name, {r: (round(v["max_full_MW"]), round(v["max_days_MW"]), round(v["min_full_MW"]),
                                         round(v["min_days_MW"])) for r, v in d["detail"]["residual"].items()}))
    (REPORTS / "validation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:6 + len(out["sets"])]))


if __name__ == "__main__":
    main()
