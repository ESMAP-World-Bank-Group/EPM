"""Representative days of v6.6 (step 3a), variant "p": the same Poncelet model, aimed at the series the corridors depend on.

    python select_v66p.py [--sets 3]

Why a variant. On the corrected series, the usual pipeline (select_v66.py, set d0) reproduces the duration curve of
each series better than the current days, but it loses the hourly correlations between countries and the surplus
hours (lowest residual demand), because its MILP sees 45 columns picked by clustering among 1,176 (the 48 series and
their pairwise products) and its special days target deficits only (lowest solar, lowest wind, highest demand).

What stays the same: the Poncelet MILP of gams/OptimizationModelZone.gms, run unchanged by GAMS and CPLEX through the
pipeline's own launcher (launch_optim_repr_days, parse of Results.gdx), four calendar quarters, seven days per quarter,
integer weights summing to the days of the quarter; the alternative sets d1p and d2p solved as in select_v66.py (same
coefficients, earlier representative days excluded, HiGHS).

What changes, in the inputs of that model only:
  series   26, built from the corrected series at the 2036 fleet and demand of the v6.6 Base (Int_Base_v66 of
           output_view/v66r_20261225, the freeze candidate b714c5fd; same 2036 wind and solar capacity as the test lot):
             residual demand (demand minus wind and solar) of Türkiye, of Romania with Bulgaria and Hungary, and of the
             Caucasus; demand of the same three regions;
             wind of western Türkiye, eastern Türkiye, Romania, Bulgaria, Hungary and the Caucasus; solar of Türkiye,
             Romania, Bulgaria, Hungary and the Caucasus (capacity factors weighted by the 2036 fleet);
             TYNDP 2026 NT+ prices of Greece, Serbia, Slovakia, Ukraine in 2040 and of Greece and Serbia in 2035, read as
             the border price files read them;
             four correlation series in the pipeline's form (product of the deviations from the yearly mean): residual
             Türkiye x residual Romania with Bulgaria and Hungary, residual Türkiye x residual Caucasus, residual Caucasus
             x residual Romania with Bulgaria and Hungary, Serbian price 2040 x residual Romania with Bulgaria and Hungary.
           Each series is put on [0.01, 1.01] (min to max of the year) so that the empty cells the model reads as zero
           fall below every bin and the bins span the real range.
  bins     20 instead of 10.
  extremes per quarter, the day of the highest and the day of the lowest hourly residual demand of the whole modelled
           region, each with weight 1 (a day standing for itself), out of the optimisation; the MILP chooses 5 days
           for the other days of the quarter.

Two families (25 December 2026, on the corrected series with the Romanian load gross of rooftop solar):
  p   (--family p) the extremes above only, five optimised days per quarter: sets p0, p1, p2.
  c   (--family c) the same, plus days imposed with weight 1 so that (1) the day of the largest annual surplus (lowest
      residual demand) of each region is in the set, and (2) every country reaches at least PEAK_SHARE of its 2023
      peak demand on the days (the smallest set of days that covers every country, ties broken by the highest
      lowest share). The model reserve is sized on the highest demand of the days times the forecast peak
      (generate_demand.gms and base.gms), so a set that misses a country's peak lowers its reserve. Seven days per
      quarter in all: the MILP chooses 7 less the imposed days. Sets c0, c1, c2.

Files: Data/repdays_v66/sets/<p0..p2 | c0..c2>/repr_days.csv and pHours.csv, sets/selection_log_<family>.json; work
files in Data/repdays_v66/sets/work_<family>.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import select_v66 as sv  # noqa: E402
import validate_v66 as vv  # noqa: E402

rp = sv.rp
SETS = sv.SETS
WORK = SETS / "work_p"
DAYS_PER_QUARTER, N_BINS = 7, 20
PEAK_SHARE = 0.98  # family c: every country reaches this share of its 2023 peak demand on the days
COUNTRIES = {"Türkiye": list(vv.TR), "Romania": ["Romania"], "Bulgaria": ["Bulgaria"], "Hungary": ["Hungary"],
             "Georgia": ["Georgia"], "Armenia": ["Armenia"], "Azerbaijan": ["AzerbaijanMain", "Nakhchivan"]}
SHORT = {"Türkiye": "TR", "RO+BG+HU": "EU3", "Caucasus": "CAU"}
RESLIM, OPTCR = 1200, 1e-3  # GAMS command line options, per quarter
WEST_TR = ["Trakia", "NorthWest", "WestAna", "WestMed"]
EAST_TR = ["CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"]


def fail(msg):
    sys.exit("select_v66p: " + msg)


def target_series(load_path):
    S = vv.load_series(load_path)
    R, info = vv.residual_series(S)
    P = vv.price_series()
    pm = pd.read_csv(vv.BASE_RUN / "pPlantMerged.csv").drop_duplicates()
    cap = pm[(pm["attribute"] == "CapacityPlant") & (pm["y"] == 2036)].groupby(["z", "tech"])["value"].sum()
    fc = pd.read_csv(vv.DATA / "load" / "pDemandForecast_v63_trzonal.csv")
    energy = fc[fc["type"] == "Energy"].set_index("z")["2036"].astype(float)

    def weighted(fam, zones, tech):
        w = np.array([cap.get((z, tech), 0.0) for z in zones])
        if w.sum() <= 0:
            w = np.ones(len(zones))
        return sum(S["%s_%s" % (fam, z)].to_numpy() * wi for z, wi in zip(zones, w)) / w.sum()

    def demand(zones):
        return sum(energy.get(z, 0.0) * S["Load_%s" % z].to_numpy() / S["Load_%s" % z].sum() for z in zones)

    T = {}
    short = {"Türkiye": "TR", "RO+BG+HU": "EU3", "Caucasus": "CAU"}  # ASCII labels for GAMS
    for reg, zones in vv.REGIONS.items():
        T["Residual_%s" % short[reg]] = R[reg].to_numpy()
        T["Demand_%s" % short[reg]] = demand(zones)
    T["Wind_TR_west"] = weighted("Wind", WEST_TR, "OnshoreWind")
    T["Wind_TR_east"] = weighted("Wind", EAST_TR, "OnshoreWind")
    for z in vv.EU3:
        T["Wind_%s" % z] = S["Wind_%s" % z].to_numpy()
        T["PV_%s" % z] = S["PV_%s" % z].to_numpy()
    T["Wind_Caucasus"] = weighted("Wind", vv.CAU, "OnshoreWind")
    T["PV_TR"] = weighted("PV", vv.TR, "PV")
    T["PV_Caucasus"] = weighted("PV", vv.CAU, "PV")
    for c in ["Greece_2040", "Serbia_2040", "Slovakia_2040", "Ukraine_2040", "Greece_2035", "Serbia_2035"]:
        T["Price_%s" % c] = P[c].to_numpy()

    def prod(a, b):
        return (a - a.mean()) * (b - b.mean())

    r = {k: R[k].to_numpy() for k in R.columns}
    T["Corr_ResTR_ResEU3"] = prod(r["Türkiye"], r["RO+BG+HU"])
    T["Corr_ResTR_ResCAU"] = prod(r["Türkiye"], r["Caucasus"])
    T["Corr_ResCAU_ResEU3"] = prod(r["Caucasus"], r["RO+BG+HU"])
    T["Corr_PriceRS40_ResEU3"] = prod(P["Serbia_2040"].to_numpy(), r["RO+BG+HU"])
    T = pd.DataFrame(T, index=vv.IDX)
    total_res = R.sum(axis=1).to_numpy()
    return T, total_res, info, R, S, energy


def day_of(j):
    """(quarter, day within the quarter, 1-based) of hour j of the year."""
    qi = int(vv.Q[j])
    first = int(np.flatnonzero(vv.Q == qi)[0])
    return qi, (j - first) // 24 + 1


def imposed_days(forced, R, S, energy):
    """Family c: the days added to the quarterly extremes (see the module docstring). Returns {quarter: [(day, rule)]}
    and a log."""
    from itertools import combinations
    taken = {(qi, d) for qi, ds in forced.items() for d in ds}
    add, log = {qi: [] for qi in (1, 2, 3, 4)}, {"region_surplus": {}, "peak": {}}
    for reg in R.columns:  # (1) largest annual surplus of each region
        j = int(np.argmin(R[reg].to_numpy()))
        qi, d = day_of(j)
        log["region_surplus"][reg] = {"hour_utc": str(vv.IDX[j]), "MW": round(float(R[reg].iloc[j])),
                                      "already_in": (qi, d) in taken}
        if (qi, d) not in taken:
            add[qi].append((d, "surplus_%s" % SHORT[reg]))
            taken.add((qi, d))
    # (2) peak cover: daily highest demand of each country as a share of its 2023 maximum
    keys = [day_of(j) for j in range(0, 8760, 24)]
    share = {}
    for cn, zs in COUNTRIES.items():
        x = sum(energy.get(z, 0.0) * S["Load_%s" % z].to_numpy() / S["Load_%s" % z].sum() for z in zs)
        daily = x.reshape(-1, 24).max(axis=1)
        share[cn] = dict(zip(keys, daily / daily.max()))
    covered = {cn for cn in COUNTRIES if max(share[cn][k] for k in taken) >= PEAK_SHARE}
    missing = [cn for cn in COUNTRIES if cn not in covered]
    best = ()
    if missing:
        cands = [k for k in keys if k not in taken and any(share[cn][k] >= PEAK_SHARE for cn in missing)]
        for n in range(1, 5):
            covers = [c for c in combinations(cands, n) if all(max(share[cn][k] for k in c) >= PEAK_SHARE for cn in missing)]
            if covers:
                best = max(covers, key=lambda c: (min(max(share[cn][k] for k in c) for cn in missing),
                                                  sum(max(share[cn][k] for k in c) for cn in missing)))
                break
        else:
            fail("no set of up to four days brings every country to %.0f %% of its peak" % (100 * PEAK_SHARE))
    for k in best:
        who = [cn for cn in missing if share[cn][k] >= PEAK_SHARE]
        add[k[0]].append((k[1], "peak_" + "_".join(who)))
        taken.add(k)
    log["peak"] = {"covered_by_extremes": sorted(covered), "added": [str(k) for k in best],
                   "share_reached": {cn: round(max(share[cn][k] for k in taken), 4) for cn in COUNTRIES}}
    return add, log


def extremes(total_res):
    """{quarter: [day of the highest hourly residual demand, day of the lowest]} (day within the quarter, 1-based)."""
    out = {}
    q = vv.Q
    for qi in (1, 2, 3, 4):
        idx = np.where(q == qi)[0]
        j_hi = idx[np.argmax(total_res[idx])]
        j_lo = idx[np.argmin(total_res[idx])]
        d_hi, d_lo = (j_hi - idx[0]) // 24 + 1, (j_lo - idx[0]) // 24 + 1
        if d_hi == d_lo:
            fail("Q%d: the highest and lowest residual demand fall on the same day" % qi)
        out[qi] = [int(d_hi), int(d_lo)]
    return out


def data_file(T, forced, path):
    """Optimisation input in the layout of data_formatted_optim_selection.csv: season, day, hour, one column per series."""
    X = (T - T.min()) / (T.max() - T.min()) + 0.01
    q = vv.Q
    rows = []
    for qi in (1, 2, 3, 4):
        idx = np.where(q == qi)[0]
        day = (np.arange(len(idx)) // 24) + 1
        hour = np.arange(len(idx)) % 24
        df = X.iloc[idx].copy()
        df.insert(0, "hour", hour)
        df.insert(0, "day", day)
        df.insert(0, "season", qi)
        rows.append(df[~df["day"].isin(forced[qi])])
    D = pd.concat(rows).set_index(["season", "day", "hour"])
    D.index.names = [""] * 3
    D.to_csv(path)
    return D


def main():
    global WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=str(sv.SER / "load_2023_zones.parquet"))
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--family", choices=("p", "c"), default="p",
                    help="p: quarterly extremes only; c: also each region's largest surplus and the country peak cover")
    ap.add_argument("--dry", action="store_true", help="print the imposed days and stop before the solves")
    ap.add_argument("--continue-sets", action="store_true",
                    help="keep the sets already written (set 1, 2, ... of the family) and solve only the next ones up "
                         "to --sets, all their days excluded; used when the border price method refuses a set")
    ap.add_argument("--reuse-gams", action="store_true",
                    help="reuse the GAMS run of set 0 in the work folder when its four quarters hold a Results.gdx "
                         "and their data files equal the data of this run")
    args = ap.parse_args()
    fam = args.family
    WORK = SETS / ("work_" + fam)
    WORK.mkdir(parents=True, exist_ok=True)
    T, total_res, info, R, S, energy = target_series(args.load)
    forced = extremes(total_res)
    rules = {qi: [(dh, "max_residual"), (dl, "min_residual")] for qi, (dh, dl) in forced.items()}
    imposed_log = None
    if fam == "c":
        add, imposed_log = imposed_days(forced, R, S, energy)
        for qi, extra in add.items():
            rules[qi] += extra
    forced_days = {qi: [d for d, _ in r] for qi, r in rules.items()}
    n_opt = {qi: DAYS_PER_QUARTER - len(d) for qi, d in forced_days.items()}
    if min(n_opt.values()) < 3:
        fail("fewer than three optimised days in a quarter: %s" % n_opt)
    print("family %s, imposed days (day within the quarter, rule): %s" % (fam, rules))
    print("optimised days per quarter: %s" % n_opt)
    if imposed_log:
        print("imposed: %s" % json.dumps(imposed_log, ensure_ascii=False, default=str))
    if args.dry:
        return
    out = WORK / (fam + "0")
    out.mkdir(parents=True, exist_ok=True)
    data = data_file(T, forced_days, out / "data_optim_p.csv")
    sv.WORK = WORK
    run = sv.gams_folder()
    settings = run / "gams" / ("bins_settings_%d.csv" % N_BINS)
    pd.DataFrame({"BINS": ["b%d" % i for i in range(1, N_BINS + 1)]}).to_csv(settings, index=False)
    # one GAMS job per quarter, in parallel: the model loops over the quarters present in its data file, so a data
    # file holding one quarter solves that quarter only. Options on the command line only (time and gap limits).
    import subprocess
    procs = {}
    reuse = False
    if args.reuse_gams:
        import io
        reuse = all((out / ("Q%d" % qi) / "Results.gdx").exists() and (out / ("Q%d" % qi) / "data_optim_p.csv").exists()
                    and open(out / ("Q%d" % qi) / "data_optim_p.csv", newline="").read().replace("\r\n", "\n")
                    == data.loc[[qi]].to_csv().replace("\r\n", "\n")
                    for qi in (1, 2, 3, 4))
        print("GAMS run of %s0: %s" % (fam, "reused (same data, Results.gdx in the four quarters)" if reuse
                                        else "not reusable, solved again"))
    for qi in (1, 2, 3, 4):
        if reuse:
            break
        fq = out / ("Q%d" % qi)
        fq.mkdir(parents=True, exist_ok=True)
        data.loc[[qi]].to_csv(fq / "data_optim_p.csv")
        cmd = 'gams "%s" --data "%s" --settings "%s" --N %d reslim=%d optcr=%g' % (
            run / "gams" / "OptimizationModelZone.gms", fq / "data_optim_p.csv", settings, n_opt[qi], RESLIM, OPTCR)
        procs[qi] = subprocess.Popen(cmd, cwd=str(fq), shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for qi, pr in procs.items():
        pr.wait()
        if not (out / ("Q%d" % qi) / "Results.gdx").exists():
            fail("quarter %d: the GAMS run wrote no Results.gdx" % qi)
    parts = [sv.gdx_coefficients(out / ("Q%d" % qi)) for qi in (1, 2, 3, 4)]
    L = pd.concat([x[0] for x in parts], ignore_index=True)
    A = pd.concat([x[1] for x in parts], ignore_index=True)
    wg = pd.concat([x[2] for x in parts], ignore_index=True)
    for c in ("s", "d", "c", "b"):
        for df in (L, A, wg):
            if c in df.columns:
                df[c] = df[c].astype(str)
    wg = wg[wg["level"] > 1e-6]
    gams_choice = {s: {d: int(round(v)) for d, v in zip(g["d"], g["level"])} for s, g in wg.groupby("s", observed=True)}
    pool_days = {str(s): sorted({str(d) for d in data.loc[s].index.get_level_values(0)}) for s in data.index.levels[0]}
    qdays = {1: 90, 2: 91, 3: 92, 4: 92}
    for s, ch in gams_choice.items():
        if not set(ch) <= set(pool_days[str(s)]):
            fail("GAMS chose a day outside the pool in season %s: %s" % (s, ch))
        if len(ch) != n_opt[int(s)] or sum(ch.values()) != qdays[int(s)] - len(forced_days[int(s)]):
            fail("season %s: GAMS chose %d days weighing %d, expected %d days weighing %d"
                 % (s, len(ch), sum(ch.values()), n_opt[int(s)], qdays[int(s)] - len(forced_days[int(s)])))
    ds = {s: sum(ch.values()) for s, ch in gams_choice.items()}
    arrays = {s: sv.season_arrays(L, A, s, pool_days[str(s)]) for s in sorted(gams_choice)}

    def objective(s, ch):
        Lv, Am = arrays[s]
        wv = np.array([ch.get(d, 0) for d in pool_days[str(s)]], dtype=float)
        return float(np.abs(Lv - Am @ wv / ds[s]).sum())

    special = pd.DataFrame([{"days": (qi, d), "weight": 1.0, "rule": rule} for qi, r in rules.items() for d, rule in r])
    log = {"family": fam, "series": list(T.columns), "imposed": {str(k): v for k, v in rules.items()},
           "imposed_detail": imposed_log, "n_opt": n_opt, "n_bins": N_BINS, "fleet_2036": info,
           "gams_objective": {s: round(objective(s, ch), 6) for s, ch in gams_choice.items()}, "sets": {}}
    sets = {fam + "0": gams_choice}
    excluded = {s: set(ch) for s, ch in gams_choice.items()}
    start, kept = 1, [fam + "0"]
    if args.continue_sets:
        while (SETS / ("%s%d" % (fam, start)) / "repr_days.csv").exists():
            name = "%s%d" % (fam, start)
            rd = pd.read_csv(SETS / name / "repr_days.csv")
            rep = rd[rd["rule"] == "representative"]
            ch = {s: {str(int(d)): int(w) for d, w in zip(rep.loc[rep["season"] == "Q%s" % s, "day"],
                                                         rep.loc[rep["season"] == "Q%s" % s, "weight"])}
                  for s in sorted(gams_choice)}
            sets[name] = ch
            kept.append(name)
            for s2, c2 in ch.items():
                excluded[s2] |= set(c2)
            start += 1
        print("kept sets %s; solving %s" % (kept, ["%s%d" % (fam, j) for j in range(start, args.sets)]))
    for k in range(start, args.sets):
        jobs = [(s, pool_days[str(s)], arrays[s][0], arrays[s][1], ds[s], n_opt[int(s)], tuple(sorted(excluded[s])),
                 sv.TIME_LIMIT, sv.GAP) for s in sorted(gams_choice)]
        res = sv.solve_all(jobs)
        choice = {}
        for s in sorted(gams_choice):
            ch, obj, msg, gap = res[s]
            if ch is None:
                fail("set %s%d season %s: no solution (%s)" % (fam, k, s, msg))
            choice[s] = ch
            log.setdefault("solver", {})["%s%d_Q%s" % (fam, k, s)] = {"status": msg, "gap": gap}
        for s, ch in choice.items():
            excluded[s] |= set(ch)
        sets["%s%d" % (fam, k)] = choice
    for name, choice in sets.items():
        if args.continue_sets and name in kept:  # sets already written stay as they are
            log["sets"][name] = {"objective_by_quarter": {"Q%s" % s: round(objective(s, ch), 4) for s, ch in choice.items()},
                                 "kept": True}
            continue
        df = sv.to_set(special, {int(s): {int(d): w for d, w in ch.items()} for s, ch in choice.items()}, name)
        log["sets"][name] = {"objective_by_quarter": {"Q%s" % s: round(objective(s, ch), 4) for s, ch in choice.items()},
                             "days": df.assign(date=sv.dates(df)).to_dict(orient="records")}
    logname = "selection_log_%s%s.json" % (fam, "_more" if args.continue_sets else "")
    with open(SETS / logname, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, default=str)
    print("objective by set:", {k: v["objective_by_quarter"] for k, v in log["sets"].items()})


if __name__ == "__main__":
    main()
