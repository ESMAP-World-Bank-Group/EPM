"""Check the EPM inputs in outputs/4_epm_inputs against the raw input files.

Reads the raw load and VRE files directly (not through step 1), so it checks the whole chain:
  - pHours: headers, weights per season (Q1 151, Q2 214), 365 in total
  - pDemandProfile: every value = raw load of that zone and hour / the zone's annual peak
  - pVREProfile: every value = raw VRE value of that zone, tech, month, day and hour
  - zone names as in data_MDV/zcmap.csv, one row per zone (x tech) per rep day

    C:\\GAMS\\52\\GMSPython\\python.exe test_mdv.py
"""
import sys

import numpy as np
import pandas as pd

import config as cfg

H = cfg.EPM_HOUR_LABELS
TOL = 0.5 * 10 ** -cfg.EPM_DECIMALS + 1e-9
failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)


def main():
    epm = cfg.DIR_EPM
    phours = pd.read_csv(epm / "pHours.csv")
    demand = pd.read_csv(epm / "load" / "pDemandProfile.csv", dtype={"z": str}, keep_default_na=False)
    vre = pd.read_csv(epm / "supply" / "pVREProfile.csv", dtype={"z": str}, keep_default_na=False)
    rep = pd.read_csv(cfg.DIR_REPDAYS / "repdays.csv")

    check(list(phours.columns) == ["q", "d"] + H, "pHours header")
    check(list(demand.columns) == ["z", "q", "d"] + H, "pDemandProfile header")
    check(list(vre.columns) == ["z", "tech", "q", "d"] + H, "pVREProfile header")
    check((phours[H].nunique(axis=1) == 1).all(), "pHours: weight differs between hours of a day")
    w = phours.groupby("q")["t01"].sum().to_dict()
    days = pd.date_range(f"{cfg.YEAR}-01-01", f"{cfg.YEAR}-12-31", freq="D")
    expected = pd.Series(days.month).map(cfg.SEASON_OF_MONTH).map(lambda s: f"Q{s}").value_counts().to_dict()
    check(w == expected, f"pHours weights per season {w}, expected {expected}")

    zcmap = sorted(set(pd.read_csv(cfg.EPM_ZCMAP, dtype=str, keep_default_na=False)["z"]))  # a zone may be listed once per country
    check(sorted(demand["z"].unique()) == sorted(zcmap), f"pDemandProfile zones {sorted(demand['z'].unique())}")
    check(sorted(vre["z"].unique()) == sorted(zcmap), f"pVREProfile zones {sorted(vre['z'].unique())}")
    check(len(demand) == len(zcmap) * len(phours), "pDemandProfile: rows != zones x rep days")
    check(len(vre) == len(zcmap) * len(cfg.EPM_TECHS) * len(phours), "pVREProfile: rows != zones x techs x rep days")

    # raw load, indexed by (day_of_year, hour 1..24)
    raw = pd.read_csv(cfg.LOAD_FILE).rename(columns=cfg.LOAD_COLUMN_ALIASES)
    raw = raw[pd.to_numeric(raw[cfg.LOAD_HOUR_COLUMN], errors="coerce").notna()]
    zone_of_epm = {v: k for k, v in cfg.EPM_ZONES.items()}
    col_of_zone = {v: k for k, v in cfg.LOAD_COLUMNS.items()}
    doy = {(r.q, r.d): int(r.day_of_year) for r in rep.itertuples()}
    for r in demand.itertuples(index=False):
        s = np.roll(pd.to_numeric(raw[col_of_zone[zone_of_epm[r.z]]]).to_numpy(), cfg.LOAD_HOUR1_STARTS_AT)
        d = doy[(r.q, r.d)]
        want = s[(d - 1) * 24: d * 24] / s.max()
        got = np.array(r[3:], dtype=float)
        check(np.abs(got - want).max() <= TOL, f"pDemandProfile {r.z!r} {r.q} {r.d}: differs from raw load")

    # raw VRE, indexed by month-day of the load calendar
    v = pd.read_csv(cfg.VRE_FILE)
    t = pd.to_datetime(v[cfg.VRE_TIME_COLUMN])
    v = v[~((t.dt.month == 2) & (t.dt.day == 29)).values].reset_index(drop=True)
    for r in vre.itertuples(index=False):
        d = doy[(r.q, r.d)]
        want = v[f"{zone_of_epm[r.z]}_{cfg.EPM_TECHS[r.tech]}"].to_numpy()[(d - 1) * 24: d * 24]
        got = np.array(r[4:], dtype=float)
        check(np.abs(got - want).max() <= TOL, f"pVREProfile {r.z!r} {r.tech} {r.q} {r.d}: differs from raw VRE")

    if failures:
        print(f"FAILED ({len(failures)}):")
        for f in failures[:30]:
            print("  ", f)
        sys.exit(1)
    print(f"OK: {len(phours)} rep days, weights {w}; {len(demand)} demand rows and {len(vre)} VRE rows "
          f"match the raw files to {cfg.EPM_DECIMALS} decimals")


if __name__ == "__main__":
    main()
