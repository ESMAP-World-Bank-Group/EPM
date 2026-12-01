"""Step 3: combine Poncelet days with special days and write the EPM inputs.

Replaces Report_excel_Optimization_t1.gms + RepDaysEPM.m of the Albania process:
  - Poncelet days/weights from each season's Results.gdx, special days added back with weight 1
  - checks: N Poncelet days per season, weights >= 1, season weights = days in the season,
    365 in total, EPM zone names as in data_MDV/zcmap.csv
  - EPM CSVs: pHours, load/pDemandProfile (5 zones), supply/pVREProfile (5 zones x 5 techs)
  - validation workbook: rep days, weights, energy (mean) error per season and year,
    duration-curve error, charts
"""
import gams.transfer as gt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.utils.dataframe import dataframe_to_rows

import config as cfg
from step1_prepare_input import profile_columns


def read_poncelet():
    rows = []
    for folder in sorted(p for p in cfg.DIR_PONCELET.glob("Q*") if p.is_dir()):
        gdx = gt.Container(str(folder / "Results.gdx"))
        u, w = gdx["u"].records, gdx["w"].records
        sel = u.loc[u["level"] > 0.5, ["s", "d"]].merge(w[["s", "d", "level"]], on=["s", "d"], how="left")
        cand = pd.read_csv(folder / "candidates.csv")
        sel = sel.assign(season=sel["s"].astype(int), cand=sel["d"].astype(int),
                         weight=sel["level"].fillna(0).round().astype(int))
        rows.append(sel.merge(cand[["cand", "day_of_year"]], on="cand", how="left"))
    sel = pd.concat(rows, ignore_index=True)
    sel["type"], sel["rules"] = "poncelet", ""
    return sel[["season", "day_of_year", "cand", "weight", "type", "rules"]]


def combine_and_check(ts, poncelet, special):
    errors = []
    days = ts.drop_duplicates("day_of_year")[["day_of_year", "season", "sday", "date"]]
    days_in_season = days.groupby("season").size()
    special_set = set(zip(special["season"], special["day_of_year"]))

    for season, grp in poncelet.groupby("season"):
        if len(grp) != cfg.N_REP_DAYS:
            errors.append(f"Q{season}: {len(grp)} Poncelet days selected, expected {cfg.N_REP_DAYS}")
        for r in grp.itertuples():
            if pd.isna(r.day_of_year):
                errors.append(f"Q{season}: Poncelet picked candidate {r.cand}, which does not exist")
            elif (season, r.day_of_year) in special_set:
                errors.append(f"Q{season}: Poncelet picked special day {r.day_of_year}")
            if r.weight < 1:
                errors.append(f"Q{season}: Poncelet day {r.day_of_year} has weight {r.weight}")

    sp = special.assign(weight=1, type="special")[["season", "day_of_year", "weight", "type", "rules"]]
    rep = pd.concat([sp, poncelet.drop(columns="cand")], ignore_index=True)
    rep["day_of_year"] = rep["day_of_year"].astype("Int64")
    rep = rep.merge(days.drop(columns="season"), on="day_of_year", how="left")
    rep = rep.sort_values(["season", "sday"]).reset_index(drop=True)
    rep["q"] = "Q" + rep["season"].astype(str)
    rep["d"] = "d" + (rep.groupby("season").cumcount() + 1).astype(str)

    check = rep.groupby("season").agg(n_days=("day_of_year", "size"), weight_sum=("weight", "sum")).reset_index()
    check["days_in_season"] = check["season"].map(days_in_season)
    check["ok"] = check["weight_sum"] == check["days_in_season"]
    for r in check.itertuples():
        if not r.ok:
            errors.append(f"Q{r.season}: weights sum to {r.weight_sum}, season has {r.days_in_season} days")
    if rep["weight"].sum() != 365:
        errors.append(f"weights sum to {rep['weight'].sum()} for the year, expected 365")

    zcmap = pd.read_csv(cfg.EPM_ZCMAP, dtype=str, keep_default_na=False)
    missing = sorted(set(cfg.EPM_ZONES.values()) - set(zcmap["z"]))
    if missing:
        errors.append(f"EPM zone names not in {cfg.EPM_ZCMAP.name}: {missing}")

    cols = ["q", "d", "season", "sday", "date", "day_of_year", "type", "rules", "weight"]
    return rep[cols], check, errors


def repday_hourly(ts, rep, series):
    """Wide table (q, d, t01..t24) of one series on the representative days."""
    hourly = rep[["q", "d", "day_of_year"]].merge(ts[["day_of_year", "hour", series]], on="day_of_year")
    wide = hourly.pivot_table(index=["q", "d"], columns="hour", values=series, sort=False)
    wide.columns = cfg.EPM_HOUR_LABELS
    return wide.reset_index().round(cfg.EPM_DECIMALS)


def write_epm_inputs(ts, rep):
    (cfg.DIR_EPM / "load").mkdir(parents=True, exist_ok=True)
    (cfg.DIR_EPM / "supply").mkdir(parents=True, exist_ok=True)

    phours = rep[["q", "d"]].copy()
    for h in cfg.EPM_HOUR_LABELS:
        phours[h] = rep["weight"].values
    phours.to_csv(cfg.DIR_EPM / "pHours.csv", index=False)

    demand = []
    for zone, epm_zone in cfg.EPM_ZONES.items():
        prof = repday_hourly(ts, rep, f"Load_{zone}")  # already divided by the zone's annual peak
        prof.insert(0, "z", epm_zone)
        demand.append(prof)
    pd.concat(demand, ignore_index=True).to_csv(cfg.DIR_EPM / "load" / "pDemandProfile.csv", index=False)

    vre = []
    for zone, epm_zone in cfg.EPM_ZONES.items():
        for epm_tech, tech in cfg.EPM_TECHS.items():
            prof = repday_hourly(ts, rep, f"{zone}_{tech}")
            prof.insert(0, "tech", epm_tech)
            prof.insert(0, "z", epm_zone)
            vre.append(prof)
    pd.concat(vre, ignore_index=True).to_csv(cfg.DIR_EPM / "supply" / "pVREProfile.csv", index=False)


def validation_tables(ts, rep):
    """Weighted rep-day series vs the full year: mean (energy) per season and year, duration curves."""
    rep_hours = ts.merge(rep[["day_of_year", "weight"]], on="day_of_year")
    w = rep_hours["weight"].to_numpy()
    energy, seasonal, curves = [], [], {"rank": np.arange(1, 8761)}
    for s in profile_columns():
        orig, repd = ts[s].to_numpy(), np.repeat(rep_hours[s].to_numpy(), w)
        mean_rep = np.average(rep_hours[s], weights=w)
        dc_o, dc_r = np.sort(orig)[::-1], np.sort(repd)[::-1]
        energy.append({
            "series": s, "mean_original": orig.mean(), "mean_repdays": mean_rep,
            "energy_error_pct": 100 * (mean_rep / orig.mean() - 1),
            "max_original": orig.max(), "max_repdays": repd.max(),
            "min_original": orig.min(), "min_repdays": repd.min(),
            "dc_nrmse_pct": 100 * np.sqrt(np.mean((dc_o - dc_r) ** 2)) / (orig.max() - orig.min()),
        })
        for season in sorted(ts["season"].unique()):
            o = ts.loc[ts["season"] == season, s].mean()
            m = rep_hours["season"] == season
            r = np.average(rep_hours.loc[m, s], weights=w[m.to_numpy()])
            seasonal.append({"series": s, "q": f"Q{season}", "mean_original": o, "mean_repdays": r,
                             "energy_error_pct": 100 * (r / o - 1)})
        if s in cfg.CHART_SERIES:
            curves[f"{s}_original"], curves[f"{s}_repdays"] = dc_o, dc_r
    return pd.DataFrame(energy), pd.DataFrame(seasonal), pd.DataFrame(curves)


def write_sheet(wb, title, df):
    ws = wb.create_sheet(title)
    for row in dataframe_to_rows(df, index=False, header=True):
        ws.append(row)
    return ws


def write_validation(rep, check, energy, seasonal, curves, errors, path):
    wb = Workbook()
    wb.remove(wb.active)
    write_sheet(wb, "RepDays", rep.assign(date=rep["date"].astype(str)))
    write_sheet(wb, "WeightCheck", check)
    write_sheet(wb, "EnergyCheck", energy.round(4))
    write_sheet(wb, "EnergyBySeason", seasonal.round(4))
    write_sheet(wb, "Errors", pd.DataFrame({"error": errors or ["none"]}))
    ws = write_sheet(wb, "DurationCurves", curves.round(4))
    for i, s in enumerate(c for c in cfg.CHART_SERIES if f"{c}_original" in curves):
        chart = LineChart()
        chart.title = f"{s} duration curve: full year vs representative days"
        chart.y_axis.title, chart.x_axis.title = "per unit", "hours (sorted)"
        chart.height, chart.width = 8, 16
        col = 2 + 2 * i
        chart.add_data(Reference(ws, min_col=col, max_col=col + 1, min_row=1, max_row=8761), titles_from_data=True)
        for series in chart.series:
            series.smooth = False
            series.graphicalProperties.line.width = 15000
        ws.add_chart(chart, f"L{2 + 17 * i}")
    wb.save(path)


def main():
    cfg.DIR_REPDAYS.mkdir(parents=True, exist_ok=True)
    ts = pd.read_csv(cfg.DIR_PREPARE / "timeseries_clean.csv")
    special = pd.read_csv(cfg.DIR_PREPARE / "special_days.csv")

    rep, check, errors = combine_and_check(ts, read_poncelet(), special)
    energy, seasonal, curves = validation_tables(ts, rep)

    rep.to_csv(cfg.DIR_REPDAYS / "repdays.csv", index=False)
    energy.to_csv(cfg.DIR_REPDAYS / "energy_check.csv", index=False)
    seasonal.to_csv(cfg.DIR_REPDAYS / "energy_check_by_season.csv", index=False)
    validation = cfg.DIR_REPDAYS / "Validation_MDV.xlsx"
    write_validation(rep, check, energy, seasonal, curves, errors, validation)

    if errors:
        print("[step3] CHECKS FAILED - EPM inputs not written:")
        for e in errors:
            print("   ", e)
        raise SystemExit(1)

    write_epm_inputs(ts, rep)
    print(f"[step3] {len(rep)} representative days, weights {check.set_index('season')['weight_sum'].to_dict()}, "
          f"total {rep['weight'].sum()}")
    print(energy[["series", "energy_error_pct", "dc_nrmse_pct"]].round(2).to_string(index=False))
    print(f"[step3] wrote {validation} and EPM inputs in {cfg.DIR_EPM}")


if __name__ == "__main__":
    main()
