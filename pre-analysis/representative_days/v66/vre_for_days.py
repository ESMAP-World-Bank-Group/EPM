"""Wind and solar profiles, hours and companion availability file of the model for one set of representative days.

    python vre_for_days.py --days DIR --tag TAG [--outdir DIR2] [--availability FILE]

DIR holds repr_days.csv and pHours.csv of the set. Files written under DIR2 (default Data/repdays_v66/staging/<TAG>),
with the layout of epm/input/data_blacksea:
  pHours_v66<TAG>.csv                      the day weights, t01 to t24
  supply/pVREProfile_v66<TAG>.csv          same zones, technologies, rows and hour labels as supply/pVREProfile_v66.csv
  supply/pAvailabilityCustom_v66<TAG>.csv  the availability file of the v6.6 columns with the onshore wind rows of
                                           Romania, Bulgaria and Hungary at 1 (their flat 0.685, 0.685, 0.733
                                           recalibrated the level of the old Ninja shape; the new profiles carry the
                                           observed level, so keeping them would correct it twice). Nothing else.

Profiles. Each zone and technology takes the hours of the set's days from the full-year series of series_v66.py
(OnshoreWind: wind_onshore, OffshoreWind: wind_offshore, PV: pv). Then, quarter by quarter, one factor so that the
weighted mean of the days equals the mean of the quarter over its full hours (hours capped at 1, the energy of the
capped hours given to the other hours of the quarter): the profiles keep the yearly level and the seasons of the
corrected series exactly, as the border prices do. A day of weight 1 stands for itself only (the extremes, peak and
surplus days imposed by the selection): it keeps its values and the factor applies to the other days of the quarter,
so the imposed extremes are not amplified (25 December 2026). GEC_AZ and GEC_GE copy AzerbaijanMain and Georgia, as
in v6.6.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EPM = HERE.parents[3]
BS = EPM.parent
DATA = EPM / "epm" / "input" / "data_blacksea"
SER = BS / "Data" / "repdays_v66" / "series"
STAGING = BS / "Data" / "repdays_v66" / "staging"
YEAR = 2023
IDX = pd.date_range("%d-01-01" % YEAR, periods=8760, freq="h", tz="UTC")
Q = ((IDX.month - 1) // 3 + 1).to_numpy()
HOURS = ["t%02d" % i for i in range(1, 25)]
QSTART = {1: "01-01", 2: "04-01", 3: "07-01", 4: "10-01"}
COPIES = {"GEC_AZ": "AzerbaijanMain", "GEC_GE": "Georgia"}
SOURCE = {"OnshoreWind": "wind_onshore", "OffshoreWind": "wind_offshore", "PV": "pv"}
RECALIBRATED_WIND = {"Romania": 0.6853, "Bulgaria": 0.6851, "Hungary": 0.7331}


def fail(msg):
    sys.exit("vre_for_days: " + msg)


def scale_capped_weighted(x, w, target, cap=1.0):
    """x scaled so that its w-weighted mean equals target, values capped at cap, energy kept."""
    y = x * (target / np.average(x, weights=w))
    for _ in range(100):
        over = y > cap
        if not over.any():
            break
        y[over] = cap
        free = ~over & (y > 0)
        missing = target * w.sum() - (y * w).sum()
        if missing <= 1e-12 or not free.any():
            break
        y[free] *= 1 + missing / (y[free] * w[free]).sum()
    if abs(np.average(y, weights=w) - target) > 1e-6:
        fail("capped scaling did not reach the quarterly mean")
    return y


def set_hours(folder):
    rd = pd.read_csv(folder / "repr_days.csv")
    ph = pd.read_csv(folder / "pHours.csv")
    rows = []
    for r in rd.itertuples(index=False):
        qi = int(r.season[1])
        start = pd.Timestamp("%d-%s" % (YEAR, QSTART[qi]), tz="UTC") + pd.Timedelta(days=int(r.day) - 1)
        j0 = int((start - IDX[0]) / pd.Timedelta(hours=1))
        w = float(ph[(ph["q"] == r.season) & (ph["d"] == r.daytype)][HOURS].iloc[0, 0])
        if abs(w - float(r.weight)) > 1e-9:
            fail("pHours and repr_days disagree on %s %s" % (r.season, r.daytype))
        rows.append((r.season, r.daytype, qi, j0, w, str(r.rule)))
    return rows, ph


def build(days_dir, tag, outdir, availability):
    days_dir, outdir = Path(days_dir), Path(outdir)
    rows, ph = set_hours(days_dir)
    series = {k: pd.read_parquet(SER / ("%s_%d.parquet" % (v, YEAR))) for k, v in SOURCE.items()}
    template = pd.read_csv(DATA / "supply" / "pVREProfile_v66.csv")
    log = {"tag": tag, "days": str(days_dir), "factors": {}}
    out_blocks = {}
    for (z, tech), g in template.groupby(["zone", "tech"], sort=False):
        src = COPIES.get(z, z)
        if src not in series[tech].columns:
            fail("no %s series for %s" % (tech, src))
        x = series[tech][src].to_numpy()
        block = {}
        for qi in (1, 2, 3, 4):
            sel = [r for r in rows if r[2] == qi]
            vals = np.concatenate([x[r[3]:r[3] + 24] for r in sel])
            w = np.repeat([r[4] for r in sel], 24)
            fixed = np.repeat([r[4] == 1.0 for r in sel], 24)  # days standing for themselves keep their values
            free = ~fixed
            target = x[Q == qi].mean()
            raw = np.average(vals[free], weights=w[free])
            target_free = (target * w.sum() - float((vals[fixed] * w[fixed]).sum())) / w[free].sum()
            y = vals.copy()
            if raw > 0:
                if target_free <= 0:
                    fail("%s %s Q%d: the days of weight 1 hold more than the energy of the quarter" % (z, tech, qi))
                y[free] = scale_capped_weighted(vals[free].copy(), w[free], target_free)
            if abs(np.average(y, weights=w) - target) > 1e-6:
                fail("%s %s Q%d: the quarterly mean is not kept" % (z, tech, qi))
            log["factors"]["%s|%s|Q%d" % (z, tech, qi)] = round(float(target_free / raw), 4) if raw > 0 else None
            for i, r in enumerate(sel):
                block[(r[0], r[1])] = y[24 * i:24 * (i + 1)]
        out_blocks[(z, tech)] = block
    prof = template.copy()
    vals = np.vstack([out_blocks[(r.zone, r.tech)][(r.season, r.daytype)] for r in template.itertuples(index=False)])
    prof[HOURS] = np.round(vals, 6)
    # checks: same keys, values in range, copies equal, yearly and quarterly means of the series kept
    if prof[HOURS].isna().any().any() or (prof[HOURS].to_numpy() < 0).any() or (prof[HOURS].to_numpy() > 1).any():
        fail("profile values outside 0 to 1")
    w_of = {(r[0], r[1]): r[4] for r in rows}
    worst = 0.0
    for (z, tech), g in prof.groupby(["zone", "tech"]):
        x = series[tech][COPIES.get(z, z)].to_numpy()
        w = np.array([w_of[(s, d)] for s, d in zip(g["season"], g["daytype"])])
        got = (g[HOURS].to_numpy().sum(axis=1) * w).sum() / (24 * w.sum())
        worst = max(worst, abs(got - x.mean()))
    if worst > 1e-5:
        fail("yearly mean of a profile off its series by %.2e" % worst)
    for hub, src in COPIES.items():
        for tech in SOURCE:
            a = prof[(prof.zone == hub) & (prof.tech == tech)][HOURS].to_numpy()
            b = prof[(prof.zone == src) & (prof.tech == tech)][HOURS].to_numpy()
            if a.size and not np.array_equal(a, b):
                fail("%s %s differs from %s" % (hub, tech, src))
    log["yearly_mean_worst_gap"] = worst
    fac = [v for v in log["factors"].values() if v is not None]
    log["factor_range"] = [min(fac), max(fac)]
    # availability companion
    av = pd.read_csv(availability)
    gen = pd.read_csv(DATA / "supply" / "pGenDataInput_v66.csv")
    qcols = ["Q1", "Q2", "Q3", "Q4"]
    changed = 0
    for z, v in RECALIBRATED_WIND.items():
        names = set(gen[(gen["z"] == z) & (gen["tech"] == "OnshoreWind")]["g"])
        m = av[av.columns[0]].isin(names)
        if not np.allclose(av.loc[m, qcols].to_numpy(), v):
            fail("%s onshore wind availability is not the flat %.4f everywhere" % (z, v))
        av.loc[m, qcols] = 1
        changed += int(m.sum())
    log["availability_rows_set_to_1"] = changed
    (outdir / "supply").mkdir(parents=True, exist_ok=True)
    prof.to_csv(outdir / "supply" / ("pVREProfile_v66%s.csv" % tag), index=False)
    av.to_csv(outdir / "supply" / ("pAvailabilityCustom_v66%s.csv" % tag), index=False)
    ph.to_csv(outdir / ("pHours_v66%s.csv" % tag), index=False)
    with open(outdir / ("vre_for_days_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    print("%s: profiles written, quarterly factors %.3f to %.3f, %d availability rows set to 1"
          % (tag, log["factor_range"][0], log["factor_range"][1], changed))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--availability", default=str(DATA / "supply" / "pAvailabilityCustom_v66.csv"))
    a = ap.parse_args()
    build(a.days, a.tag, a.outdir or STAGING / a.tag, a.availability)


if __name__ == "__main__":
    main()
