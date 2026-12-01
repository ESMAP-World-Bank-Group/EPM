"""Step 1: read the MDV load and VRE files, pick special days and write the Poncelet inputs.

Replaces the manual Excel work and FindDaysM.m of the Albania process:
  - 8760 hourly rows on the calendar of cfg.YEAR; VRE paired by month, day and hour
  - load per zone divided by its own annual peak; system load by the system peak
  - correlation series (x - mean_x) * (y - mean_y) over the full year
  - special days per season (cfg.SPECIAL_DAY_RULES)
  - one Poncelet input workbook per season. Unlike BiH, special days are removed and the
    remaining days renumbered 1..n (not blanked), so the GAMS model sees no empty days:
    GAMS treats empty days as zeros in the bin range and the duration-curve targets.
"""
import numpy as np
import pandas as pd
from openpyxl import Workbook

import config as cfg


def calendar():
    cal = pd.date_range(f"{cfg.YEAR}-01-01", periods=8760, freq="h")
    if cal[-1].year != cfg.YEAR:
        raise ValueError(f"YEAR {cfg.YEAR} is a leap year; use a 365-day year")
    ts = pd.DataFrame({
        "month": cal.month, "mday": cal.day, "hour": cal.hour + 1,
        "day_of_year": cal.dayofyear, "date": cal.date,
    })
    ts["season"] = ts["month"].map(cfg.SEASON_OF_MONTH)
    if ts["season"].isna().any():
        raise ValueError("SEASON_OF_MONTH does not cover all 12 months")
    days = ts.drop_duplicates("day_of_year")[["day_of_year", "season"]]
    days["sday"] = days.groupby("season").cumcount() + 1  # day number within the season
    return ts.merge(days[["day_of_year", "sday"]], on="day_of_year")


def read_load(ts, issues):
    raw = pd.read_csv(cfg.LOAD_FILE).rename(columns=cfg.LOAD_COLUMN_ALIASES)
    raw = raw[pd.to_numeric(raw[cfg.LOAD_HOUR_COLUMN], errors="coerce").notna()].reset_index(drop=True)
    if len(raw) != 8760 or not (raw[cfg.LOAD_HOUR_COLUMN].astype(int).values == np.arange(1, 8761)).all():
        raise ValueError(f"{cfg.LOAD_FILE.name}: expected Hour 1..8760 in row order")

    load = raw[list(cfg.LOAD_COLUMNS)].apply(pd.to_numeric, errors="coerce").rename(columns=cfg.LOAD_COLUMNS)
    if load.isna().any().any() or (load <= 0).any().any():
        raise ValueError("Load has missing, zero or negative values")
    total = pd.to_numeric(raw[cfg.LOAD_TOTAL_COLUMN], errors="coerce")
    gap = (load.sum(axis=1) - total).abs().max()
    if gap > 1e-3 * total.max():
        issues.append({"source": "load", "issue": "islands do not add up to the system total",
                       "found": f"max gap {gap:.1f} {cfg.LOAD_UNIT}", "used": "sum of the islands"})

    # Row k holds Hour k; shift so that row i is clock hour i of the year.
    load = load.apply(lambda s: np.roll(s.to_numpy(), cfg.LOAD_HOUR1_STARTS_AT))
    load["system"] = load.sum(axis=1)
    for zone, s in load.items():
        ts[f"Load_{zone}"] = (s / s.max()).to_numpy()
    summary = pd.DataFrame({"energy": load.sum(), "peak": load.max()})
    summary["load_factor"] = summary["energy"] / (8760 * summary["peak"])
    return summary


def read_vre(ts, issues):
    raw = pd.read_csv(cfg.VRE_FILE)
    t = pd.to_datetime(raw[cfg.VRE_TIME_COLUMN])
    leap = (t.dt.month == 2) & (t.dt.day == 29)
    if leap.any():
        issues.append({"source": "vre", "issue": "29 Feb in the weather year",
                       "found": f"{int(leap.sum())} hours", "used": "dropped"})
    raw, t = raw[~leap.values].reset_index(drop=True), t[~leap.values].reset_index(drop=True)
    if len(raw) != 8760:
        raise ValueError(f"{cfg.VRE_FILE.name}: {len(raw)} hours after dropping 29 Feb, expected 8760")
    same = ((t.dt.month.values == ts["month"].values) & (t.dt.day.values == ts["mday"].values)
            & (t.dt.hour.values + 1 == ts["hour"].values))
    if not same.all():
        raise ValueError(f"{cfg.VRE_FILE.name}: hours are not in calendar order")
    if t.dt.year.iloc[0] != cfg.YEAR:
        issues.append({"source": "vre", "issue": "weather year differs from the load year",
                       "found": f"VRE {t.dt.year.iloc[0]}, load {cfg.YEAR}",
                       "used": "paired by month, day and hour"})
    for z in cfg.VRE_ZONES:
        for tech in cfg.VRE_TECHS:
            ts[f"{z}_{tech}"] = raw[f"{z}_{tech}"].astype(float).to_numpy()


def profile_columns():
    loads = [f"Load_{z}" for z in list(cfg.LOAD_COLUMNS.values()) + ["system"]]
    return loads + [f"{z}_{t}" for z in cfg.VRE_ZONES for t in cfg.VRE_TECHS]


def build_timeseries():
    issues = []
    ts = calendar()
    load_summary = read_load(ts, issues)
    read_vre(ts, issues)
    for col in profile_columns():
        if ts[col].isna().any() or ts[col].min() < 0 or ts[col].max() > 1 + 1e-9:
            raise ValueError(f"{col}: missing values or outside [0, 1]")
    # Poncelet series and their correlation series
    for name, col in cfg.PONCELET_SERIES.items():
        ts[name] = ts[col]
    means = ts[list(cfg.PONCELET_SERIES)].mean()
    for corr, (x, y) in cfg.CORR_SERIES.items():
        ts[corr] = (ts[x] - means[x]) * (ts[y] - means[y])
    return ts, pd.DataFrame(issues, columns=["source", "issue", "found", "used"]), load_summary


def find_special_days(ts):
    """One day per rule and season; days hit by several rules are kept once."""
    rows = []
    for season, grp in ts.groupby("season"):
        for rule_name, series, rule, stat in cfg.SPECIAL_DAY_RULES:
            daily = grp.groupby("day_of_year")[series].agg(stat)
            day = int(daily.idxmax() if rule == "max" else daily.idxmin())
            override = cfg.SPECIAL_DAY_OVERRIDES.get((season, rule_name))
            pick = int(override or day)
            rows.append({"season": season, "day_of_year": pick, "rule": rule_name, "rule_day": day,
                         "override": override is not None, "daily_stat": daily[pick]})
    found = pd.DataFrame(rows)
    special = found.groupby(["season", "day_of_year"], as_index=False).agg(rules=("rule", "+".join))
    return found, special


def write_opt_input(ts, special, season, folder):
    """Poncelet workbook for one season (layout read by gdxxrw: SETS, Data rdim=3 cdim=2)."""
    series = list(cfg.PONCELET_SERIES) + list(cfg.CORR_SERIES)
    removed = set(special.loc[special["season"] == season, "day_of_year"])
    days = ts.loc[(ts["season"] == season) & ~ts["day_of_year"].isin(removed)]
    cand = days.drop_duplicates("day_of_year")[["day_of_year", "sday", "date"]].reset_index(drop=True)
    cand.insert(0, "cand", np.arange(1, len(cand) + 1))
    days = days.merge(cand[["cand", "day_of_year"]], on="day_of_year")

    wb = Workbook()
    sets = wb.active
    sets.title = "SETS"
    sets.append(["BINS", "Time Series", "NDAYS", "Days", "Seasons", "Zone"])
    columns = [[f"b{i}" for i in range(1, cfg.N_BINS + 1)], series, [cfg.N_REP_DAYS],
               cand["cand"].tolist(), [season], ["MDV"]]
    for col, values in enumerate(columns, start=1):
        for row, value in enumerate(values, start=2):
            sets.cell(row=row, column=col, value=value)
    data = wb.create_sheet("Data")
    data.append([None, None, None] + series)
    data.append(["Season", "Day", "Hour"] + ["MDV"] * len(series))
    for rec in days[["season", "cand", "hour"] + series].itertuples(index=False):
        data.append(list(rec))
    folder.mkdir(parents=True, exist_ok=True)
    wb.save(folder / f"OptInput_MDV_Q{season}.xlsx")
    cand.to_csv(folder / "candidates.csv", index=False)
    return len(cand)


def main():
    cfg.DIR_PREPARE.mkdir(parents=True, exist_ok=True)
    ts, issues, load_summary = build_timeseries()
    found, special = find_special_days(ts)

    ts.to_csv(cfg.DIR_PREPARE / "timeseries_clean.csv", index=False)
    issues.to_csv(cfg.DIR_PREPARE / "data_issues_log.csv", index=False)
    load_summary.to_csv(cfg.DIR_PREPARE / "load_summary.csv")
    found.to_csv(cfg.DIR_PREPARE / "special_days_by_rule.csv", index=False)
    special.to_csv(cfg.DIR_PREPARE / "special_days.csv", index=False)
    n = {f"Q{s}": write_opt_input(ts, special, s, cfg.DIR_PONCELET / f"Q{s}") for s in sorted(ts["season"].unique().tolist())}

    print(f"[step1] load {cfg.LOAD_FILE.name}, VRE weather year {cfg.WEATHER_YEAR}; "
          f"data issues logged: {len(issues)}")
    print(f"[step1] special days: {len(special)}; Poncelet candidate days per season: {n}")


if __name__ == "__main__":
    main()
