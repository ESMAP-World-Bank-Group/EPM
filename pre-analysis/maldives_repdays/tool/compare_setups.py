"""Run several day setups and compare their errors.

Each setup is a full run (steps 1-3) in outputs_setups/<name>/; the main outputs/ folder is
not touched. Summary: outputs_setups/setup_comparison.csv.

    C:\\GAMS\\52\\GMSPython\\python.exe compare_setups.py            # all setups (~70 min)
    C:\\GAMS\\52\\GMSPython\\python.exe compare_setups.py A_5days    # one or more by name

The first comparison (10 Nov 2026) used a wall-clock limit (5 and 20 min); results in the worklog.
"""
import sys

import pandas as pd

import config as cfg
import step1_prepare_input
import step2_run_poncelet
import step3_build_epm_inputs

RULES = {
    "max_Load": ("max_Load", "Load", "max", "max"),
    "min_Wind": ("min_Wind", "Wind", "min", "mean"),
    "min_PV": ("min_PV", "PV", "min", "mean"),
}
BASE = {"Load": "Load_system", "PV": "Male_PV", "Wind": "Male_OnshoreWind"}

# name -> special-day rules, Poncelet days per season, CPLEX deterministic limit (ticks,
# ~430 per second on this PC), series added to BASE in the MILP
SETUPS = {
    "A_5days": dict(rules=["max_Load", "min_Wind"], n=3, ticks=130_000, extra={}),
    "B_6days": dict(rules=["max_Load", "min_Wind", "min_PV"], n=3, ticks=130_000, extra={}),
    "C_5days_trackPV": dict(rules=["max_Load", "min_Wind"], n=3, ticks=130_000, extra={"PVtrack": "Male_PV2AX"}),
    "C_5days_trackPV_20min": dict(rules=["max_Load", "min_Wind"], n=3, ticks=500_000, extra={"PVtrack": "Male_PV2AX"}),
}


def summarise(name, s):
    e = pd.read_csv(cfg.DIR_REPDAYS / "energy_check.csv").set_index("series")
    es = pd.read_csv(cfg.DIR_REPDAYS / "energy_check_by_season.csv")
    rep = pd.read_csv(cfg.DIR_REPDAYS / "repdays.csv")
    solve = pd.read_csv(cfg.DIR_PONCELET / "solve_summary.csv").set_index("season")
    row = {"setup": name, "special_days": "+".join(s["rules"]), "poncelet_days": s["n"],
           "extra_series": ",".join(s["extra"].values()) or "-", "ticks": s["ticks"],
           "days": len(rep), "dates": " ".join(rep["date"])}
    for q in solve.index:
        row[f"{q}_objective"] = solve.at[q, "objective"]
        row[f"{q}_gap_pct"] = 100 * solve.at[q, "rel_gap"]
    groups = {"load_system": e.index == "Load_system",
              "load_zones": e.index.str.startswith("Load_") & (e.index != "Load_system")}
    for tech in cfg.VRE_TECHS:
        groups[tech] = e.index.str.endswith(f"_{tech}")
    for g, m in groups.items():
        sel = e.index[m]
        row[f"{g}_energy_err_pct_max"] = e.loc[sel, "energy_error_pct"].abs().max()
        row[f"{g}_season_err_pct_max"] = es.loc[es["series"].isin(sel), "energy_error_pct"].abs().max()
        row[f"{g}_dc_nrmse_pct_max"] = e.loc[sel, "dc_nrmse_pct"].max()
    return row


def main(names):
    root = cfg.ROOT / "outputs_setups"
    rows = []
    for name in names:
        s = SETUPS[name]
        cfg.SPECIAL_DAY_RULES = [RULES[r] for r in s["rules"]]
        cfg.N_REP_DAYS = s["n"]
        cfg.MIP_DET_TIME_LIMIT_TICKS = s["ticks"]
        cfg.PONCELET_SERIES = {**BASE, **s["extra"]}
        cfg.set_output(root / name)
        print(f"=== {name}: {s}", flush=True)
        step1_prepare_input.main()
        step2_run_poncelet.main()
        try:
            step3_build_epm_inputs.main()
        except SystemExit:
            print(f"    {name}: checks failed, see {cfg.DIR_REPDAYS / 'Validation_MDV.xlsx'}")
            continue
        rows.append(summarise(name, s))
        pd.DataFrame(rows).to_csv(root / "setup_comparison.csv", index=False)
    out = pd.DataFrame(rows)
    print(out.round(2).T.to_string(header=False))


if __name__ == "__main__":
    main(sys.argv[1:] or list(SETUPS))
