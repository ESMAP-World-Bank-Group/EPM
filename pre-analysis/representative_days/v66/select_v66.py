"""Representative days of v6.6 (step 3a): the usual pipeline (Poncelet), one central set and two alternative sets.

    python select_v66.py [--sets 3]

Central set d0: the usual pipeline of pre-analysis/representative_days with the parameters of the deployed run (four
calendar quarters; per quarter three special days from the clustering of the daily sums, KMeans with 8 clusters and
probability threshold 0.1, then 4 days and their integer weights from the Poncelet MILP of gams/OptimizationModelZone.gms
on 10 bins; 45 series kept by the hierarchical feature selection among the series and their pairwise products). Only the
inputs change: the series of series_v66.py (wind, solar) and of demand_for_days.py (demand), 16 zones (Hungary added,
a modelled zone since v6). The GAMS model is run unchanged, from a copy of the gams folder, so nothing in the
repository is written.

Alternative sets d1 and d2: the same Poncelet problem, same coefficients (L and A read from the Results.gdx of the d0
run), with one more rule: the representative days of the earlier sets cannot be chosen. They stay in the quarter's
duration curves that the days must reproduce, so the weights still sum to the quarter. The special days are the same in
the three sets (the clustering is deterministic): the extremes are imposed, the sampling of the ordinary days varies.
This problem is solved in Python (scipy milp, HiGHS) to add that rule without touching the GAMS model; the same Python
problem without the rule must find the GAMS optimum of d0 (equivalence check, printed and saved).

Files: Data/repdays_v66/sets/<set>/repr_days.csv and pHours.csv (t01 to t24), Data/repdays_v66/sets/selection_log.json;
working files in Data/repdays_v66/sets/work.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve()
REP = HERE.parents[1]
EPM = HERE.parents[3]
BS = EPM.parent
SER = BS / "Data" / "repdays_v66" / "series"
SETS = BS / "Data" / "repdays_v66" / "sets"
WORK = SETS / "work"


def set_root(root):
    """Write the sets under another folder (dry runs)."""
    global SETS, WORK
    SETS = Path(root)
    WORK = SETS / "work"
YEAR = 2023
IDX = pd.date_range("%d-01-01" % YEAR, periods=8760, freq="h", tz="UTC")
HOURS = ["t%02d" % i for i in range(1, 25)]
SEASONS_MAP = {1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4, 12: 4}
TR = ["Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"]
ZONES = TR + ["Romania", "Bulgaria", "Hungary", "Georgia", "Armenia", "AzerbaijanMain", "Nakhchivan"]
PARAMS = dict(n_representative_days=4, n_clusters=8, special_day_threshold=0.1, n_bins=10, feature_selection_count=45)
TIME_LIMIT, GAP = 1200, 1e-4  # HiGHS, per season

sys.path.insert(0, str(REP))
import representativedays_pipeline as rp  # noqa: E402


def fail(msg):
    sys.exit("select_v66: " + msg)


def write_inputs(load_path):
    """Series to the pipeline input format (zone, month, day, hour, value), one file per family."""
    inp = WORK / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    fam = {"Load": pd.read_parquet(load_path), "PV": pd.read_parquet(SER / "pv_2023.parquet"),
           "Wind": pd.read_parquet(SER / "wind_onshore_2023.parquet")}
    paths = {}
    for f, df in fam.items():
        df.index = pd.DatetimeIndex(df.index).tz_convert("UTC") if pd.DatetimeIndex(df.index).tz else pd.DatetimeIndex(df.index).tz_localize("UTC")
        if not df.index.equals(IDX):
            fail("%s series: index is not the 8,760 UTC hours of %d" % (f, YEAR))
        missing = [z for z in ZONES if z not in df.columns]
        if missing:
            fail("%s series: zones missing %s" % (f, missing))
        long = df[ZONES].stack().rename("value").reset_index()
        long.columns = ["time", "zone", "value"]
        long["month"], long["day"], long["hour"] = long["time"].dt.month, long["time"].dt.day, long["time"].dt.hour
        long = long.sort_values(["zone", "month", "day", "hour"])[["zone", "month", "day", "hour", "value"]]
        p = inp / ("%s_%d.csv" % (f, YEAR))
        long.to_csv(p, index=False)
        paths[f] = str(p)
    return paths


def gams_folder():
    """Copy of the pipeline's gams folder (model unchanged) so that the run writes nothing in the repository."""
    run = WORK / "gams_run"
    if run.exists():
        shutil.rmtree(run)
    shutil.copytree(REP / "gams", run / "gams", ignore=shutil.ignore_patterns("*.lst", "*.gdx", "225*"))
    return run


def pipeline_d0(paths):
    out = WORK / "d0"
    out.mkdir(parents=True, exist_ok=True)
    run = gams_folder()
    cwd = os.getcwd()
    os.chdir(run)
    try:
        seasonal = {}
        for tech, p in paths.items():
            sp, _ = rp.prepare_input_timeseries(input_path=p, seasons_map=SEASONS_MAP, output_dir=out, zones_to_exclude=[],
                                                value_column="value", year_label=YEAR, verbose=False)
            seasonal[tech] = str(sp)
        df_energy = rp.prepare_energy_profiles(seasonal).dropna(axis=1, how="all")
        df_cluster, closest, _ = rp.cluster_data_new(df_energy, n_clusters=PARAMS["n_clusters"])
        special, pool = rp.get_special_days_clustering(closest, df_cluster, threshold=PARAMS["special_day_threshold"])
        _, data_file = rp.format_optim_repr_days(pool, str(out), data_dir=str(out))
        _, _, sel_file = rp.select_representative_series_hierarchical(data_file, n=PARAMS["feature_selection_count"],
                                                                      method="ward", metric="euclidean", scale=True)
        rp.launch_optim_repr_days(sel_file, folder_process_data=str(out), nbr_days=PARAMS["n_representative_days"],
                                  main_file=str(run / "gams" / "OptimizationModelZone.gms"), nbr_bins=PARAMS["n_bins"])
        if not (out / "Results.gdx").exists():
            fail("the GAMS run wrote no Results.gdx (see %s)" % (out / "OptimizationModelZone.lst"))
        repr_d0 = rp.parse_repr_days(str(out), special)
    finally:
        os.chdir(cwd)
    df_energy.to_csv(out / "df_energy.csv", index=False)
    special_json(special, out / "special_days.json")
    return repr_d0, special, pool, out


def special_json(special, path):
    rows = [{"season": int(r["days"][0]), "day": int(r["days"][1]), "weight": float(r["weight"]), "rule": r["rule"]}
            for _, r in special.iterrows()]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


def special_from_json(path):
    rows = json.load(open(path, encoding="utf-8"))
    return pd.DataFrame([{"days": (r["season"], r["day"]), "weight": r["weight"], "rule": r["rule"]} for r in rows])


def gdx_coefficients(folder):
    """L(c,b,s), A(c,b,s,d) and the GAMS solution w, u from Results.gdx."""
    import gams.transfer as gt
    c = gt.Container(str(folder / "Results.gdx"))
    rec = lambda n: c[n].records.copy()  # noqa: E731
    L = rec("L")
    A = rec("A")
    w = rec("w")
    return L, A, w


def season_arrays(L, A, s, days):
    """Coefficients of season s on the pool days: (L vector, A matrix bins x days), from the GAMS records."""
    Ls = L[L["s"] == s].set_index(["c", "b"])["value"]
    keys = list(Ls.index)
    kpos = {key: j for j, key in enumerate(keys)}
    pos = {d: i for i, d in enumerate(days)}
    Am = np.zeros((len(keys), len(days)))
    for r in A[A["s"] == s].itertuples(index=False):
        j, i = kpos.get((r.c, r.b)), pos.get(r.d)
        if j is not None and i is not None:
            Am[j, i] = r.value
    return Ls.to_numpy(), Am


def solve_arrays(job):
    """Poncelet MILP of OptimizationModelZone.gms (same variables and constraints), some days excluded.

    job = (season, days, L vector, A matrix, days in the season, days to choose, excluded days, time limit, gap)
    """
    s, days, Lv, Am, ds, n_days, excluded, time_limit, gap = job
    k, n = Am.shape
    nv = 2 * n + 2 * k  # u (n), w (n), e1 (k), e2 (k)
    cost = np.concatenate([np.zeros(2 * n), np.ones(2 * k)])
    M1 = np.zeros((k, nv))
    M1[:, n:2 * n] = Am / ds
    M1[:, 2 * n:2 * n + k] = np.eye(k)
    M1[:, 2 * n + k:] = -np.eye(k)
    M2 = np.zeros((1, nv)); M2[0, :n] = 1
    M3 = np.zeros((n, nv)); M3[:, n:2 * n] = np.eye(n); M3[:, :n] = -ds * np.eye(n)
    M4 = np.zeros((1, nv)); M4[0, n:2 * n] = 1
    A_ = np.vstack([M1, M2, M3, M4])
    lo = np.concatenate([Lv, [n_days], np.full(n, -np.inf), [ds]])
    hi = np.concatenate([Lv, [n_days], np.zeros(n), [ds]])
    ub = np.concatenate([np.ones(n), np.full(n, ds), np.full(2 * k, np.inf)])
    pos = {d: i for i, d in enumerate(days)}
    for d in excluded:
        if d in pos:
            ub[pos[d]] = 0
            ub[n + pos[d]] = 0
    integrality = np.concatenate([np.ones(2 * n), np.zeros(2 * k)])
    res = milp(cost, constraints=LinearConstraint(A_, lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(nv), ub), options={"time_limit": time_limit, "mip_rel_gap": gap, "disp": False})
    if res.x is None:
        return s, None, None, str(res.message), None
    w = np.round(res.x[n:2 * n]).astype(int)
    chosen = {days[i]: int(w[i]) for i in range(n) if w[i] > 0}
    return s, chosen, float(res.fun), str(res.message), getattr(res, "mip_gap", None)


def solve_all(jobs):
    """Seasons in parallel (one process each)."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        return {r[0]: r[1:] for r in ex.map(solve_arrays, jobs)}


def to_set(special, chosen_by_season, name):
    """repr_days.csv and pHours.csv of one set, in the layout of the pipeline."""
    rows = []
    for _, r in special.iterrows():
        rows.append({"season": int(r["days"][0]), "day": int(r["days"][1]), "weight": float(r["weight"]), "rule": r["rule"]})
    for s, chosen in chosen_by_season.items():
        for d, w in sorted(chosen.items()):
            rows.append({"season": int(s), "day": int(d), "weight": float(w), "rule": "representative"})
    df = pd.DataFrame(rows).sort_values(["season"], kind="stable")
    df["daytype"] = ["d%d" % (i + 1) for i in df.groupby("season").cumcount()]
    df["season"] = ["Q%d" % s for s in df["season"]]
    df = df[["season", "day", "weight", "rule", "daytype"]]
    tot = df.groupby("season")["weight"].sum().to_dict()
    expect = {"Q1": 90.0, "Q2": 91.0, "Q3": 92.0, "Q4": 92.0}
    if tot != expect:
        fail("set %s: weights by quarter %s, expected %s" % (name, tot, expect))
    folder = SETS / name
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / "repr_days.csv", index=False)
    ph = pd.DataFrame({"q": df["season"], "d": df["daytype"]})
    for h in HOURS:
        ph[h] = df["weight"].to_numpy()
    ph.to_csv(folder / "pHours.csv", index=False)
    return df


def dates(df):
    start = {"Q1": "01-01", "Q2": "04-01", "Q3": "07-01", "Q4": "10-01"}
    return [str((pd.Timestamp("%d-%s" % (YEAR, start[q])) + pd.Timedelta(days=int(d) - 1)).date())
            for q, d in zip(df["season"], df["day"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=str(SER / "load_2023_zones.parquet"))
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--reuse-d0", action="store_true", help="reuse the GAMS run of d0 already in the work folder")
    ap.add_argument("--root", default=None, help="write under this folder instead of Data/repdays_v66/sets (dry runs)")
    args = ap.parse_args()
    if args.root:
        set_root(args.root)
    WORK.mkdir(parents=True, exist_ok=True)
    if args.reuse_d0 and (WORK / "d0" / "Results.gdx").exists() and (WORK / "d0" / "special_days.json").exists():
        out = WORK / "d0"
        special = special_from_json(out / "special_days.json")
        paths = {"reused": str(out)}
        print("reusing the GAMS run of", out)
    else:
        paths = write_inputs(args.load)
        repr_d0, special, pool, out = pipeline_d0(paths)
    L, A, wg = gdx_coefficients(out)
    log = {"params": PARAMS, "inputs": paths, "sets": {}}
    # pool days by season (the days in the optimisation data file)
    data = pd.read_csv(out / "data_formatted_optim_selection.csv", index_col=[0, 1, 2])
    pool_days = {str(s): sorted({str(d) for d in data.loc[s].index.get_level_values(0)}) for s in data.index.levels[0]}
    wg = wg[wg["level"] > 1e-6]
    gams_choice = {s: {d: int(round(v)) for d, v in zip(g["d"], g["level"])} for s, g in wg.groupby("s")}
    for s, ch in gams_choice.items():
        if not set(ch) <= set(pool_days[str(s)]):
            fail("GAMS chose a day outside the pool in season %s: %s" % (s, ch))
    ds = {s: sum(ch.values()) for s, ch in gams_choice.items()}
    arrays = {s: season_arrays(L, A, s, pool_days[str(s)]) for s in sorted(gams_choice)}

    def objective(s, ch):
        Lv, Am = arrays[s]
        days = pool_days[str(s)]
        wv = np.array([ch.get(d, 0) for d in days], dtype=float)
        return float(np.abs(Lv - Am @ wv / ds[s]).sum())

    # equivalence check: the Python problem without exclusion must find the GAMS optimum (relative tolerance 1e-3,
    # GAMS stops at the default relative gap 1e-4, HiGHS at TIME_LIMIT)
    jobs = [(s, pool_days[str(s)], arrays[s][0], arrays[s][1], ds[s], PARAMS["n_representative_days"], (), TIME_LIMIT, GAP)
            for s in sorted(gams_choice)]
    res = solve_all(jobs)
    eq = {}
    for s in sorted(gams_choice):
        ch, obj, msg, gap = res[s]
        og = objective(s, gams_choice[s])
        eq[s] = {"gams_objective": round(og, 6), "python_objective": None if obj is None else round(obj, 6),
                 "python_status": msg, "python_gap": gap, "gams_days": gams_choice[s], "python_days": ch}
        if obj is not None and obj < og * (1 - 1e-3):
            fail("season %s: Python finds %.4f below the GAMS optimum %.4f: the problems differ" % (s, obj, og))
    log["equivalence"] = eq
    sets = {"d0": gams_choice}
    excluded = {s: set(ch) for s, ch in gams_choice.items()}
    for k in range(1, args.sets):
        jobs = [(s, pool_days[str(s)], arrays[s][0], arrays[s][1], ds[s], PARAMS["n_representative_days"],
                 tuple(sorted(excluded[s])), TIME_LIMIT, GAP) for s in sorted(gams_choice)]
        res = solve_all(jobs)
        choice = {}
        for s in sorted(gams_choice):
            ch, obj, msg, gap = res[s]
            if ch is None:
                fail("set d%d season %s: no solution (%s)" % (k, s, msg))
            choice[s] = ch
            log.setdefault("solver", {})["d%d_Q%s" % (k, s)] = {"status": msg, "gap": gap}
        for s, ch in choice.items():
            excluded[s] |= set(ch)
        sets["d%d" % k] = choice
    objs = {}
    for name, choice in sets.items():
        df = to_set(special, {int(s): {int(d): w for d, w in ch.items()} for s, ch in choice.items()}, name)
        o = {"Q%s" % s: round(objective(s, ch), 4) for s, ch in choice.items()}
        objs[name] = o
        log["sets"][name] = {"objective_by_quarter": o, "days": df.assign(date=dates(df)).to_dict(orient="records")}
    with open(SETS / "selection_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, default=str)
    print("equivalence GAMS / Python by quarter:", {s: (v["gams_objective"], v["python_objective"], v["python_status"][:30]) for s, v in eq.items()})
    print("objective by set and quarter:", objs)
    print("written to", SETS)


if __name__ == "__main__":
    main()
