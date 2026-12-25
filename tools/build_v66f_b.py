"""v6.6 final configuration (c0 days, every line over 35 years), part b of the sensitivities (MB, 25 December 2026),
run after the night lot (scenarios_v66f.csv) from scenarios_v66f_b.csv. Each column is a v6.6 final column of
scenarios_v66f.csv with the rows of its sensitivity changed; the row pEvolutionAvailability is added (empty, so the
default of config.csv, except in DryYear).

Dobrogea32 and Dobrogea47 (Base, BSSC, GECO): Romania in two zones, the rules of tools/build_v64_dobrogea.py (its
functions are used as they are) applied to the files the v6.6 final columns read: the five Cernavoda rows, the 21
named wind farms of section S6 and the two offshore candidates move to Dobrogea; 12 % of the Romanian energy and
peak in Dobrogea; the Romanian rows of the zone keyed tables (c0 demand and VRE profiles, generator, availability and
capex trajectory defaults) copied for Dobrogea; the BSSC and GEC cables land in Dobrogea, one exit link of 3,200 or
4,700 MW, the leg of the GEC to Hungary leaves from Dobrogea; loss rows moved with the cables, exit loss 2 %. A file
that the rule rebuilds byte for byte under an existing name is reused (the v6.4 two zone files, the c0 two zone demand
profile of the rep day work).

EUREPlan (the nine v6.5 cases): the plan rule of v6.2 computed again on the v6.6 fleet (see below). GeorgiaPolicy
(the nine v6.5 cases): the cells of the v6.5 file carried onto v6.6. DryYear (Base, BSSC): the 2025 hydrology in
2036. TRCarbon (Base, Onland2R): a Turkish carbon market on the EU path from 2035. EU26LEV, EU26HEV, EU24NT, EU24DE,
EU24GA, WorldGasHigh, WorldGasLow (their v6.5 cases): border prices on the c0 days from session A, fuel rows on the
gross basis of v6.6. AllPlans (Base, BSSC, GECO, Onland2R): every country at the pace of its plan, as raised ceilings.
TEIAS and TEIAS15 (Base, Onland2R): the national plan of Türkiye for 2040 as an imposed path (its figures are read
from teias/tuep2040_targets.csv in the data folder and every file of the case is written in teias/), with the
borders of the case (TEIAS) or with the interconnection of the plan (TEIAS15).

Writes into the staging folder by default; --install writes into epm/input/data_blacksea (new files only).

    python tools/build_v66f_b.py [--stage <dir>] [--install]
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v64_dobrogea as DB  # noqa: E402
import build_v66f_main as M  # noqa: E402

DATA = M.DATA
STAGE = M.STAGE
OUT = "scenarios_v66f_b.csv"
DOBRO_CASES = ("Base", "BSSC", "GECO")


def stop(msg):
    sys.exit("build_v66f_b: %s; nothing written" % msg)


def scen(name):
    return pd_read(name)


def pd_read(name):
    import pandas as pd
    return pd.read_csv(DATA / name, index_col=0, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def same_as(existing, data):
    """The existing file name when it holds these bytes, else None."""
    p = DATA / existing
    return existing if p.exists() and p.read_bytes() == data else None


def dobrogea(cols66):
    """Files and columns of the Dobrogea sensitivities on the v6.6 final columns."""
    files, out, log = {}, {}, []
    base = cols66["Int_Base_v66f"]
    for case in DOBRO_CASES:
        c = cols66["Int_%s_v66f" % case]
        for k in ("pGenDataInput", "pDemandForecast", "pDemandProfile", "pVREProfile", "pGenDataInputDefault",
                  "pAvailabilityDefault", "pCapexTrajectoriesDefault"):
            if c[k] != base[k]:
                stop("Int_%s_v66f reads %s for %s, the Base %s" % (case, c[k], k, base[k]))
    swap = {}

    def put(src_key, data, new_name, reuse_name=None):
        name = (reuse_name and same_as(reuse_name, data)) or new_name
        if name == new_name:
            if (DATA / new_name).exists() and (DATA / new_name).read_bytes() != data:
                stop("%s exists with another content" % new_name)
            files[new_name] = data
        swap[src_key] = name
        log.append("%s -> %s%s" % (src_key, name, " (reused)" if name != new_name else ""))

    # zone map (Base and GECO families)
    for zc in sorted({cols66["Int_%s_v66f" % c]["zcmap"] for c in DOBRO_CASES}):
        put(zc, DB.zcmap(zc), zc.replace(".csv", "_2z_v66.csv"), zc.replace(".csv", "_2z.csv"))
    # fleet, demand
    gen = base["pGenDataInput"]
    put(gen, DB.fleet(gen), gen.replace(".csv", "_2z.csv"))
    dem = base["pDemandForecast"]
    put(dem, DB.demand(dem), dem.replace(".csv", "_2z_v66.csv"), dem.replace(".csv", "_2z.csv"))
    # zone keyed tables: the Romanian rows copied for Dobrogea
    for k in ("pDemandProfile", "pVREProfile", "pGenDataInputDefault", "pAvailabilityDefault",
              "pCapexTrajectoriesDefault"):
        rel = base[k]
        _, _, _, _, parts, _ = DB.table(rel)
        n = sum(1 for p in parts if p[0] == DB.HOST)
        if not n:
            stop("%s: no Romanian row" % rel)
        DB.COPIED[rel] = n
        reuse = {"load/pDemandProfile_v65_amhourly_c0.csv": "load/pDemandProfile_v65_amhourly_2z_c0.csv"}.get(rel)
        put(rel, DB.copied(rel), rel.replace(".csv", "_2z.csv"), reuse)
    # networks: transfer limits per case and exit, losses per case
    DB.BASE_LIMIT = base["pTransferLimit"]
    leg = DB.leg_base()
    nets = {}
    for case in DOBRO_CASES:
        c = cols66["Int_%s_v66f" % case]
        tl, lo = c["pTransferLimit"], c["pLossFactorInternal"]
        for sens, mw in DB.EXITS.items():
            data, landed = DB.network(tl, 3, "%.1f" % mw, leg if case == "GECO" else None)
            name = "trade/pTransferLimit_robg_%s_2z%s_hvdc_v66.csv" % (case.lower(), sens[-2:])
            if (DATA / name).exists() and (DATA / name).read_bytes() != data:
                stop("%s exists with another content" % name)
            files[name] = data
            nets[(case, sens, "pTransferLimit")] = name
            log.append("%s %s: cables landed in Dobrogea %s" % (case, sens, landed))
        data, lost = DB.network(lo, 2, DB.EXIT_LOSS, {} if case == "GECO" else None)
        old = {"trade/pLossFactorInternal_robg_hvdc_v6.csv": "trade/pLossFactorInternal_robg_hvdc_v64_2z.csv",
               "trade/pLossFactorInternal_robg_bssc_hvdc_v6.csv": "trade/pLossFactorInternal_robg_bssc_hvdc_v64_2z.csv",
               "trade/pLossFactorInternal_robg_geco_hvdc_v6.csv":
                   "trade/pLossFactorInternal_robg_geco_hvdc_v64_2z.csv"}.get(lo)
        name = (old and same_as(old, data)) or lo.replace(".csv", "_2z_v66.csv")
        if name not in (old,):
            files[name] = data
        nets[(case, None, "pLossFactorInternal")] = name
    for case in DOBRO_CASES:
        for sens in DB.EXITS:
            col = cols66["Int_%s_v66f" % case].copy()
            for k in ("zcmap", "pGenDataInput", "pDemandForecast", "pDemandProfile", "pVREProfile",
                      "pGenDataInputDefault", "pAvailabilityDefault", "pCapexTrajectoriesDefault"):
                col[k] = swap[col[k]]
            col["pTransferLimit"] = nets[(case, sens, "pTransferLimit")]
            col["pLossFactorInternal"] = nets[(case, None, "pLossFactorInternal")]
            out["Int_%s_%s_v66f" % (case, sens)] = col
    for line in log:
        print("  " + line)
    return out, files


# ------------------------------------------------------------------------------------------------------- EUREPlan
# The rule of pre-analysis/pipelines/build_sens_v6.py (eu_plan) applied to the v6.6 fleet: v6.6 commits more solar
# and wind in Romania, Bulgaria and Hungary than v6.5, so the v6.5 plan rows cannot be carried as they are (they would
# count the new committed units twice). Per zone and technology, in each model year after the first: step = plan of
# the year less the fleet in service (status 1 or 2, start year up to the year) less, for onshore wind, what the
# candidates reach at their yearly limit, less the steps to date; a step of 1 MW or more is a committed copy of the
# generic candidate (status 2, start year, capacity of the step) and the candidate loses the same potential. A step
# takes the candidate's c0 availability row when the candidate has one. Checked: on the v6.2 fleet the rule gives
# back the v6.2 EUREPlan file row for row (v6.3 to v6.5 carried those rows without computing them again).
EU_PLAN = {
    ("Romania", "PV"): ("fleet", "Generic Solar Fixed", {2030: 8.2, 2035: 14.8, 2040: 21.4}),
    ("Romania", "OnshoreWind"): ("reach", "Generic Onshore WindHigh2_2027", {2030: 7.3, 2035: 9.1, 2040: 12.8}),
    ("Bulgaria", "PV"): ("fleet", "Generic_Solar_Bulgaria", {2030: 7.0, 2035: 10.1, 2040: 12.6}),
    ("Bulgaria", "OnshoreWind"): ("reach", "Generic_Wind_Bulgaria", {2030: 2.4, 2035: 4.4, 2040: 5.9}),
    ("Hungary", "PV"): ("fleet", "Generic_Solar_Hungary", {2030: 12.0}),
}
EU_PLAN_UNBUILT = ("Blackstone 2",)
GRID = (2025, 2030, 2032, 2036, 2040)


def between(anchors, year):
    ks = sorted(anchors)
    if year <= ks[0]:
        return anchors[ks[0]]
    if year >= ks[-1]:
        return anchors[ks[-1]]
    a = max(k for k in ks if k <= year)
    b = min(k for k in ks if k > year)
    return anchors[a] + (anchors[b] - anchors[a]) * (year - a) / (b - a)


def dec1(v):
    s = "%.1f" % v
    return s[:-2] if s.endswith(".0") else s


def eu_plan_rule(gen):
    """Edits {(g, 'Capacity'): text}, step rows (lists, after their candidate's position kept as the order of
    EU_PLAN) and one line per zone, technology and year, on the fleet file gen."""
    head, rows, _, _ = M.table(gen)
    k = {c: i for i, c in enumerate(head)}
    weight = {y: y - GRID[i - 1] for i, y in enumerate(GRID) if i}
    names = {r[0] for r in rows}
    edits, added, lines = {}, [], []
    for (zone, kind), (rule, donor, anchors) in EU_PLAN.items():
        mine = [r for r in rows if r[k["z"]] == zone and r[k["tech"]] == kind]
        if sum(1 for r in mine if r[0] == donor and r[k["Status"]] == "3") != 1:
            stop("%s: %s is not one %s candidate of %s" % (gen, donor, kind, zone))
        fixed = [r for r in mine if r[k["Status"]] in ("1", "2")]
        if any(r[k["RetrYr"]] not in ("",) and int(float(r[k["RetrYr"]])) <= GRID[-1] for r in fixed):
            stop("%s: a %s unit of %s retires by %d" % (gen, kind, zone, GRID[-1]))
        cands = [r for r in mine if r[k["Status"]] == "3" and r[0] not in EU_PLAN_UNBUILT] if rule == "reach" else []
        if any(r[k["StYr"]] == "" or r[k["BuildLimitperYear"]] == "" for r in cands):
            stop("%s: a %s candidate of %s has no start year or no yearly limit" % (gen, kind, zone))
        done, steps = 0.0, []
        for y in GRID[1:]:
            fleet = sum(float(r[k["Capacity"]]) for r in fixed if r[k["StYr"]] == "" or int(float(r[k["StYr"]])) <= y)
            reach = sum(min(float(r[k["Capacity"]]), float(r[k["BuildLimitperYear"]]) *
                            sum(weight[t] for t in GRID[1:] if int(float(r[k["StYr"]])) <= t <= y)) for r in cands)
            plan = 1000.0 * between(anchors, y)
            step = round(plan - fleet - reach - done, 1)
            if step < 1.0:
                step = 0.0
            else:
                name = "%s_%s_Plan_%d" % (zone, kind, y)
                if name in names:
                    stop("%s: %s is already a unit" % (gen, name))
                steps.append((name, y, step))
                done += step
            lines.append((zone, kind, y, rule, plan, fleet, reach, step, done))
        if steps:
            d = next(r for r in mine if r[0] == donor)
            left = float(d[k["Capacity"]]) - sum(s[2] for s in steps)
            if left <= 0:
                stop("%s: the plan steps take the whole potential of %s" % (gen, donor))
            edits[(donor, "Capacity")] = dec1(left)
            for name, y, mw in steps:
                s = list(d)
                s[0], s[k["Status"]], s[k["StYr"]], s[k["Capacity"]] = name, "2", str(y), dec1(mw)
                added.append(s)
    return edits, added, lines


EU_PLAN_REF = ("supply/pGenDataInput_v62_s5.csv", "supply/pGenDataInput_v62_s5_eureplan.csv")


def eu_plan_check():
    """The rule on the v6.2 fleet gives back the v6.2 EUREPlan file, the one the rule wrote (v6.3 carried its rows
    onto the v6.3 fleet without computing them again): same rows, same cells (numbers compared)."""
    edits, added, _ = eu_plan_rule(EU_PLAN_REF[0])
    h, r5, _, _ = M.table(EU_PLAN_REF[0])
    _, rs, _, _ = M.table(EU_PLAN_REF[1])
    k = {c: i for i, c in enumerate(h)}
    got = {r[0]: list(r) for r in r5}
    for (g, c), v in edits.items():
        got[g][k[c]] = v
    for r in added:
        got[r[0]] = r
    want = {r[0]: r for r in rs}
    if set(got) != set(want):
        stop("EUREPlan rule on v6.2: rows differ %s" % sorted(set(got) ^ set(want)))
    for g, r in want.items():
        for i, c in enumerate(h):
            a, b = got[g][i], r[i]
            if a != b and M.num(a) != M.num(b):
                stop("EUREPlan rule on v6.2: %s %s %s against %s" % (g, c, a, b))
    print("  EUREPlan rule on the v6.2 fleet gives back %s (%d plan rows)" % (EU_PLAN_REF[1], len(added)))


def eu_re_plan(cols66, v5):
    eu_plan_check()
    edits, added, lines = eu_plan_rule(M.GEN66)
    base = cols66["Int_Base_v66f"]
    ha, ra, eola, boma = M.table(base["pAvailability"])
    av = {r[0]: r for r in ra}
    h6, _, _, _ = M.table(M.GEN66)
    k = {c: i for i, c in enumerate(h6)}
    extra = []
    for r in added:
        donor = EU_PLAN[(r[k["z"]], r[k["tech"]])][1]
        if donor in av:
            extra.append([r[0]] + av[donor][1:])
    gen_name = "supply/pGenDataInput_v66_eureplan.csv"
    files = {gen_name: M.gen_variant(edits, add=added)}
    av_name = base["pAvailability"]
    if extra:
        av_name = base["pAvailability"].replace(".csv", "_eureplan.csv")
        files[av_name] = M.write_table(ha, ra + extra, eola, boma)
    cases = [c.split("_")[1] for c in v5.columns if c.startswith("Int_") and c.endswith("_EUREPlan_v65_5y")]
    out = {}
    for case in cases:
        col = cols66["Int_%s_v66f" % case].copy()
        if col["pGenDataInput"] != M.GEN66 or col["pAvailability"] != base["pAvailability"]:
            stop("Int_%s_v66f reads %s and %s" % (case, col["pGenDataInput"], col["pAvailability"]))
        col["pGenDataInput"], col["pAvailability"] = gen_name, av_name
        out["Int_%s_EUREPlan_v66f" % case] = col
    print("  EUREPlan on v6.6: %d plan rows, %d availability rows, %d cases" % (len(added), len(extra), len(cases)))
    for z, kind, y, rule, plan, fleet, reach, step, done in lines:
        print("    %-8s %-11s %d plan %6.0f fleet %6.0f reach %6.0f step %6.0f" % (z, kind, y, plan, fleet, reach, step))
    for (g, c), v in edits.items():
        print("    %s %s -> %s" % (g, c, v))
    return out, files


# -------------------------------------------------------------------------------------------------- GeorgiaPolicy
# The cells the v6.5 GeorgiaPolicy fleet file changes against the v6.5 fleet file, set on the v6.6 file (absolute
# values of the Georgian policy), and the rows it adds. An added row takes its technical and cost fields from the
# v6.6 generic candidate of its zone and technology (its sibling) and its plan fields (name, zone, technology, fuel,
# status, start and retirement years, capacity, build limit) from the v6.5 row; it takes the sibling's c0
# availability row when the sibling has one. A generator in service in v6.6 (status 1) is left as v6.6 has it.
# Availability rows of v6.5 for generators that already have a v6.6 c0 row are not carried (the v6.6 hydro rule
# stands).
PLAN_FIELDS = ("g", "z", "tech", "f", "Status", "StYr", "RetrYr", "Capacity", "BuildLimitperYear")
SIBLING = {("Georgia", "OnshoreWind"): "Georgia_Wind_Cand", ("Georgia", "PV"): "Georgia_PV_Cand"}
PLAN_SENS = {"GeorgiaPolicy": ("supply/pGenDataInput_v63_s5_gepolicy.csv", "supply/pAvailabilityCustom_v6_gepolicy.csv")}


def plan_sens(sens, cols66, v5, rows):
    gen_src, av_src = PLAN_SENS[sens]
    h5, r5, _, _ = M.table(M.GEN65)
    hs, rs, _, _ = M.table(gen_src)
    h6, r6, eol, bom = M.table(M.GEN66)
    if not h5 == hs == h6:
        stop("fleet headers differ for %s" % sens)
    k = {c: i for i, c in enumerate(h6)}
    b5, s6 = {r[0]: r for r in r5}, {r[0]: r for r in r6}
    edits, added, log = {}, [], []
    for r in rs:
        g = r[0]
        if g not in b5:
            sib = SIBLING.get((r[k["z"]], r[k["tech"]]))
            if sib is None or sib not in s6:
                stop("%s adds %s: no v6.6 sibling for %s %s" % (sens, g, r[k["z"]], r[k["tech"]]))
            new = list(s6[sib])
            for f in PLAN_FIELDS:
                new[k[f]] = r[k[f]]
            added.append(new)
            log.append("added %s (fields of %s)" % (g, sib))
            continue
        diffs = [(c, r[i], b5[g][i]) for i, c in enumerate(h5[1:], 1) if M.num(r[i]) != M.num(b5[g][i])
                 or (M.num(r[i]) is None and r[i] != b5[g][i])]
        if not diffs:
            continue
        if g not in s6:
            stop("%s changes %s, not in v6.6" % (sens, g))
        if s6[g][k["Status"]] == "1":
            log.append("%s in service in v6.6: left as is (sensitivity: %s)" % (g, ", ".join("%s=%s" % (c, a) for c, a, _ in diffs)))
            continue
        for c, a, b in diffs:
            c6 = s6[g][k[c]]
            if M.num(c6) != M.num(b) and c != "StYr":
                stop("%s: %s %s changed by v6.6 (%s to %s) and by the sensitivity (%s)" % (sens, g, c, b, c6, a))
            if M.num(c6) != M.num(b):
                log.append("%s StYr %s (v6.6 %s, v6.5 %s)" % (g, a, c6, b))
            edits[(g, c)] = a
    gen_name = "supply/pGenDataInput_v66_%s.csv" % sens.lower()
    gen_bytes = M.gen_variant(edits, add=added)
    # availability: c0 file plus the sibling rows of the added generators that have one
    base = cols66["Int_Base_v66f"]
    ha, ra, eola, boma = M.table(base["pAvailability"])
    av = {r[0]: r for r in ra}
    _, r_av5, _, _ = M.table("supply/pAvailabilityCustom_v6.csv")
    _, r_avs, _, _ = M.table(av_src)
    a5 = {r[0]: r for r in r_av5}
    extra = []
    for r in r_avs:
        if r[0] in a5 and [M.num(x) for x in r[1:]] == [M.num(x) for x in a5[r[0]][1:]]:
            continue
        if r[0] in av and r[0] not in [x[0] for x in added]:
            log.append("availability of %s kept from v6.6 c0 (%s), not the v6.5 row (%s)"
                       % (r[0], "/".join(av[r[0]][1:]), "/".join(r[1:])))
    for new in added:
        sib = SIBLING[(new[k["z"]], new[k["tech"]])]
        if sib in av:
            extra.append([new[0]] + av[sib][1:])
            log.append("availability of %s = %s on c0 (%s)" % (new[0], sib, "/".join(av[sib][1:])))
    files = {gen_name: gen_bytes}
    av_name = base["pAvailability"]
    if extra:
        av_name = base["pAvailability"].replace(".csv", "_%s.csv" % sens.lower())
        files[av_name] = M.write_table(ha, ra + extra, eola, boma)
    cases = [c.split("_")[1] for c in v5.columns if c.startswith("Int_") and c.endswith("_%s_v65_5y" % sens)]
    out = {}
    for case in cases:
        col = cols66["Int_%s_v66f" % case].copy()
        if col["pGenDataInput"] != M.GEN66 or col["pAvailability"] != base["pAvailability"]:
            stop("Int_%s_v66f reads %s and %s" % (case, col["pGenDataInput"], col["pAvailability"]))
        col["pGenDataInput"], col["pAvailability"] = gen_name, av_name
        out["Int_%s_%s_v66f" % (case, sens)] = col
    print("  %s: %d cells, %d added rows, %d cases" % (sens, len(edits), len(added), len(cases)))
    for line in log:
        print("    " + line)
    return out, files


# ------------------------------------------------------------------------------------------------------- dry year
DRY = Path(r"C:\Users\wb590892\Documents\EPM_Models\blacksea_2026\Data\regional_hydro\proposed_dry_year_factors_2025.csv")
DRY_YEAR, MODEL_YEARS = "2036", ("2025", "2030", "2032", "2036", "2040")


def dry_year(cols66):
    """pEvolutionAvailability with the 2025 hydrology in 2036: availability x (1 + factor), factors of Data/regional_hydro
    (2025 against the 2018 to 2025 mean) by Turkish zone and type, by country and type for Romania, Bulgaria and
    Hungary, by country for Georgia, Armenia and Azerbaijan; 0 in the other model years."""
    fac = {}
    with open(DRY, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            techs = ("ROR", "ReservoirHydro") if r["tech"] == "ROR and ReservoirHydro" else (r["tech"],)
            for t in techs:
                fac[(r["country"], r["zone"] if r["country"] == "Turkiye" else "*", t)] = float(r["factor_2025"])
    _, zr, _, _ = M.table("zcmap_robg_v6.csv")
    zc = {r[0]: r[1] for r in zr}
    h6, r6, _, _ = M.table(M.GEN66)
    k = {c: i for i, c in enumerate(h6)}
    rows, missing, count = [], [], {}
    for r in r6:
        t = r[k["tech"]]
        if t not in ("ROR", "ReservoirHydro"):
            continue
        c = zc.get(r[k["z"]])
        f = fac.get((c, r[k["z"]], t)) if c == "Turkiye" else fac.get((c, "*", t))
        if f is None:
            missing.append((r[0], r[k["z"]], t))
            continue
        rows.append([r[0]] + [("%.3f" % f if y == DRY_YEAR else "0") for y in MODEL_YEARS])
        count[c] = count.get(c, 0) + 1
    if missing:
        stop("hydro generators without a dry year factor: %s" % missing)
    name = "supply/pEvolutionAvailability_v66_dryyear.csv"
    data = M.write_table(["g"] + list(MODEL_YEARS), rows, "\n", False)
    out = {}
    for case in ("Base", "BSSC"):
        col = cols66["Int_%s_v66f" % case].copy()
        col["pEvolutionAvailability"] = name
        out["Int_%s_DryYear_v66f" % case] = col
    print("  DryYear: %d hydro generators in %s" % (len(rows), ", ".join("%s %d" % kv for kv in sorted(count.items()))))
    return out, {name: data}


# --------------------------------------------------------------------------------------------- Turkish carbon market
CO2_TRACE = Path(r"C:\Users\wb590892\Documents\EPM_Models\blacksea_2026\EPM\pre-analysis\output_prices\robg_v6"
                 r"\edit2_gas_co2_paths.csv")
TR_CO2_FUELS = ("Gas", "ImportedCoal", "DomesticCoal", "HFO")


def tr_carbon(cols66):
    """Turkish carbon market on the path aligned with the EU (table of 24 December): no cost in the pilot (to 2027),
    a straight line from 0 in 2027 to the EU price of 2035, then the EU price (the TYNDP 2026 CO2 path of the v6
    fuel rows). Carbon cost added to the Turkish fuel prices: price x carbon content of supply/pFuelCarbonContent_v66.csv
    (gas, coal, HFO), and geothermal as a fuel cost of price x 0.2 t a MWh (heat rate 1)."""
    with open(CO2_TRACE, encoding="utf-8-sig") as fh:
        eu = {int(r["year"]): float(r["co2_usd_t_v6"]) for r in csv.DictReader(fh)}
    _, cr, _, _ = M.table("supply/pFuelCarbonContent_v66.csv")
    content = {r[0]: float(r[1]) for r in cr}
    head, rows, eol, bom = M.table(M.FUEL66)
    yrs = [h for h in head[2:]]
    missing = [y for y in yrs if int(y) not in eu]
    if missing:
        stop("no EU CO2 price for %s" % missing)

    def tr(y):
        y = int(y)
        return 0.0 if y <= 2027 else (eu[2035] * (y - 2027) / 8.0 if y < 2035 else eu[y])

    n = 0
    for r in rows:
        if r[0] == "Turkiye" and r[1] in TR_CO2_FUELS:
            for i, y in enumerate(yrs, 2):
                if tr(y):
                    r[i] = fmt4(float(r[i]) + tr(y) * content[r[1]])
            n += 1
    if n != len(TR_CO2_FUELS) or any(r[0] == "Turkiye" and r[1] == "Geothermal" for r in rows):
        stop("Turkish fuel rows: %d of %d found, or a geothermal row already there" % (n, len(TR_CO2_FUELS)))
    rows.append(["Turkiye", "Geothermal"] + [fmt4(tr(y) * content["Geothermal"]) for y in yrs])
    name = "supply/pFuelPrice_robg_trcarbon_v66.csv"
    data = M.write_table(head, rows, eol, bom)
    out = {}
    for case in ("Base", "Onland2R"):
        col = cols66["Int_%s_v66f" % case].copy()
        if col["pFuelPrice"] != M.FUEL66:
            stop("Int_%s_v66f reads %s" % (case, col["pFuelPrice"]))
        col["pFuelPrice"] = name
        out["Int_%s_TRCarbon_v66f" % case] = col
    print("  TRCarbon: CO2 in Türkiye 2030 %.1f, 2032 %.1f, 2035 %.1f, 2036 %.1f, 2040 %.1f $/t"
          % (tr(2030), tr(2032), tr(2035), tr(2036), tr(2040)))
    return out, {name: data}


# ------------------------------------------------------------------------------------------------------- AllPlans
# Every country at the pace of its plan, as raised ceilings (MB, 24 December: the model still chooses), on Base, BSSC,
# GECO and Onland2R. Türkiye: the cells of the TRPlanPace file (5.7, 2.8 and 0.4 GW a year, zone shares kept).
# Elsewhere, per country and technology, the plan path (linear between its years, from the fleet of 2025 to its first
# year, held after its last year) against what the model can reach in each model year: the fleet in service (status
# 1 or 2) plus every candidate at its yearly limit times the years of the model year, capped at its potential
# (Blackstone 2 left out as in EUREPlan; the GEC hub zones are not counted). A shortfall in a model year becomes one
# candidate row, a copy of the generic candidate with the shortfall as potential and the shortfall over the years of
# that model year as yearly limit, buildable from the year after the previous model year; the generic candidate loses
# the same potential (held once), and the row takes its c0 availability row when it has one.
# Plans, from the research notes of sessions A and B (Data/regional_solar, deck_generators/9c712bd7/wind_topo/limits):
#   Romania and Bulgaria onshore wind, Hungary solar: the plans of EUREPlan (energy and climate plans; Hungary 12 GW
#   of solar in 2030, held after); Hungary onshore wind: 1 GW in 2030 (energy and climate plan 2024), held after.
#   Georgia: ten year plan of 9 March 2026, 1,700 MW of solar and 1,300 MW of wind by 2031, held after.
#   Armenia: Strategic Program to 2040, solar 1,000 MW in 2030 and 1,500 MW in 2040, wind 500 MW in 2040.
#   Left at the central: Romanian and Bulgarian solar (the fleet is above the plan, MB), Romanian offshore wind (the
#   3 GW of the offshore strategy for 2035 does not fit the plan path of EUREPlan), Azerbaijan (no target by
#   technology; 30 % of capacity from renewables by 2030, which the committed projects reach).
ALL_PLANS = {
    ("Romania", "OnshoreWind"): ("Generic Onshore WindHigh2_2027", {2030: 7.3, 2035: 9.1, 2040: 12.8}),
    ("Bulgaria", "OnshoreWind"): ("Generic_Wind_Bulgaria", {2030: 2.4, 2035: 4.4, 2040: 5.9}),
    ("Hungary", "PV"): ("Generic_Solar_Hungary", {2030: 12.0}),
    ("Hungary", "OnshoreWind"): ("Generic_Wind_Hungary", {2030: 1.0}),
    ("Georgia", "PV"): ("Georgia_PV_Cand", {2031: 1.7}),
    ("Georgia", "OnshoreWind"): ("Georgia_Wind_Cand", {2031: 1.3}),
    ("Armenia", "PV"): ("Armenia_PV_Cand", {2030: 1.0, 2040: 1.5}),
    ("Armenia", "OnshoreWind"): ("Armenia_Wind_Cand", {2040: 0.5}),
}
ALL_PLANS_CASES = ("Base", "BSSC", "GECO", "Onland2R")
ALL_PLANS_MIN_MW = 10.0                             # no plan row below this size (rounding of the plan paths)


def plan_reach(rows, k, zones, kind, y, skip=()):
    """Fleet in service and reach of the candidates (MW) in model year y."""
    weight = {t: t - GRID[i - 1] for i, t in enumerate(GRID) if i}
    mine = [r for r in rows if r[k["z"]] in zones and r[k["tech"]] == kind]
    fleet = sum(float(r[k["Capacity"]]) for r in mine if r[k["Status"]] in ("1", "2")
                and (r[k["StYr"]] == "" or int(float(r[k["StYr"]])) <= y)
                and (r[k["RetrYr"]] == "" or int(float(r[k["RetrYr"]])) > y))
    reach = sum(min(float(r[k["Capacity"]]), float(r[k["BuildLimitperYear"]] or 0) *
                    sum(weight[t] for t in GRID[1:] if int(float(r[k["StYr"]] or GRID[1])) <= t <= y))
                for r in mine if r[k["Status"]] == "3" and r[0] not in skip)
    return fleet, reach


def all_plans(cols66):
    h6, r6, _, _ = M.table(M.GEN66)
    k = {c: i for i, c in enumerate(h6)}
    _, zr, _, _ = M.table("zcmap_robg_v6.csv")
    zones_of = {}
    for z, c in zr:
        zones_of.setdefault(c, set()).add(z)
    weight = {t: t - GRID[i - 1] for i, t in enumerate(GRID) if i}
    # Türkiye: the TRPlanPace cells
    _, rp, _, _ = M.table("supply/pGenDataInput_v66_trplanpace.csv")
    by6 = {r[0]: r for r in r6}
    edits = {}
    for r in rp:
        for i, c in enumerate(h6):
            if r[i] != by6[r[0]][i]:
                if c != "BuildLimitperYear":
                    stop("TRPlanPace changes %s %s, not a yearly limit" % (r[0], c))
                edits[(r[0], c)] = r[i]
    names, added, lines = {r[0] for r in r6}, [], []
    for (country, kind), (donor, anchors) in ALL_PLANS.items():
        zones = zones_of[country]
        d = by6.get(donor)
        if d is None or d[k["Status"]] != "3" or d[k["z"]] not in zones or d[k["tech"]] != kind:
            stop("AllPlans: %s is not a %s candidate of %s" % (donor, kind, country))
        f25, _ = plan_reach(r6, k, zones, kind, 2025)
        pts = dict(anchors)
        if min(pts) > 2025:
            pts[2025] = f25 / 1000.0
        done, left = 0.0, float(d[k["Capacity"]])
        for i, y in enumerate(GRID[1:], 1):
            fleet, reach = plan_reach(r6, k, zones, kind, y, EU_PLAN_UNBUILT)
            plan = 1000.0 * between(pts, y)
            short = round(plan - fleet - reach - done, 1)
            lines.append((country, kind, y, plan, fleet, reach, max(short, 0.0)))
            if short < ALL_PLANS_MIN_MW:
                continue
            name = "%s_AllPlans_%d" % (donor, y)
            if name in names:
                stop("AllPlans: %s is already a unit" % name)
            s = list(d)
            s[0], s[k["Status"]] = name, "3"
            s[k["StYr"]] = str(max(GRID[i - 1] + 1, min(int(float(d[k["StYr"]])), y)))
            s[k["Capacity"]], s[k["BuildLimitperYear"]] = dec1(short), dec1(short / weight[y])
            added.append(s)
            done += short
            left -= short
        if done:
            if left <= 0:
                stop("AllPlans: the plan rows take the whole potential of %s" % donor)
            edits[(donor, "Capacity")] = dec1(left)
    # check: with the new rows, the model reaches every plan in every model year
    new_rows = [list(r) for r in r6]
    byn = {r[0]: r for r in new_rows}
    for (g, c), v in edits.items():
        byn[g][k[c]] = v
    new_rows += [list(r) for r in added]
    for (country, kind), (donor, anchors) in ALL_PLANS.items():
        zones = zones_of[country]
        f25, _ = plan_reach(r6, k, zones, kind, 2025)
        pts = dict(anchors)
        if min(pts) > 2025:
            pts[2025] = f25 / 1000.0
        for y in GRID[1:]:
            fleet, reach = plan_reach(new_rows, k, zones, kind, y, EU_PLAN_UNBUILT)
            if fleet + reach + ALL_PLANS_MIN_MW < 1000.0 * between(pts, y):
                stop("AllPlans: %s %s %d still short of the plan" % (country, kind, y))
    base = cols66["Int_Base_v66f"]
    ha, ra, eola, boma = M.table(base["pAvailability"])
    av = {r[0]: r for r in ra}
    extra = [[r[0]] + av[r[0].rsplit("_AllPlans_", 1)[0]][1:] for r in added if r[0].rsplit("_AllPlans_", 1)[0] in av]
    gen_name = "supply/pGenDataInput_v66_allplans.csv"
    files = {gen_name: M.gen_variant(edits, add=added)}
    av_name = base["pAvailability"]
    if extra:
        av_name = base["pAvailability"].replace(".csv", "_allplans.csv")
        files[av_name] = M.write_table(ha, ra + extra, eola, boma)
    out = {}
    for case in ALL_PLANS_CASES:
        col = cols66["Int_%s_v66f" % case].copy()
        if col["pGenDataInput"] != M.GEN66 or col["pAvailability"] != base["pAvailability"]:
            stop("Int_%s_v66f reads %s and %s" % (case, col["pGenDataInput"], col["pAvailability"]))
        col["pGenDataInput"], col["pAvailability"] = gen_name, av_name
        out["Int_%s_AllPlans_v66f" % case] = col
    print("  AllPlans: %d Turkish limits, %d plan rows, %d availability rows" % (
        sum(1 for (g, c) in edits if c == "BuildLimitperYear"), len(added), len(extra)))
    for country, kind, y, plan, fleet, reach, short in lines:
        print("    %-8s %-11s %d plan %6.0f fleet %6.0f reach %6.0f short %6.0f" % (country, kind, y, plan, fleet,
                                                                                    reach, short))
    for r in added:
        print("    added %s StYr %s Capacity %s limit %s" % (r[0], r[k["StYr"]], r[k["Capacity"]],
                                                           r[k["BuildLimitperYear"]]))
    return out, files


# -------------------------------------------------------------------------------------------------- TEİAŞ plan
# The national plan of Türkiye for 2040 as an imposed path (MB, 24 and 26 December 2026), on Base and Onland2R, in two
# variants: TEIAS (production, storage and demand of the plan, the borders of the case) and TEIAS15 (the same plus the
# interconnection of the plan). The plan figures are read from teias/tuep2040_targets.csv; every file of the case is
# written in teias/ (kept apart, like cesi/).
#   Solar, onshore and offshore wind: linear path from the fleet of 2025 to the plan in 2040 (offshore from 2030, the
#   first year of the offshore candidates); in each model year the gap between the path and the fleet in service
#   becomes committed rows (status 2, start year = the model year), copies of the zone candidates, split by zone as
#   the yearly limits of the candidates (the zone split of slide 602) and capped by the potential left in each zone
#   (water filling); the candidates keep the rest of their potential.
#   Batteries: the energy of the plan at 4 hours, the duration the model itself gives every Turkish battery in the
#   v6.6 Base run; linear path from 2025; committed rows copied from the zone battery candidates, split by zone as the
#   solar rows of the same model year (batteries paired with solar).
#   Pumped storage: the four candidates committed at their dates (Gökçekaya 2032, three generic sites 2035) and the
#   rest of the plan in 2040, split equally over the three generic sites.
#   Demand: the TRDemandHigh file (the plan's 2040 electricity demand).
#   Availability (c0) and capex trajectory rows of the candidates are copied for every new row.
#   TEIAS15: the import and export capacity of the Turkish borders open in the model (Greece, Bulgaria, Georgia,
#   Nakhchivan; Iran, Iraq and Syria stay closed as everywhere in Int) reaches the plan in 2040 on a straight line from
#   2025; the increase over the case is split by the 2040 peak of each neighbour (model demand file; Greece, an
#   external zone, from TYNDP 2026), and within a neighbour by the current capacity of its links.
TEIAS_CASES = ("Base", "Onland2R")
TEIAS_TARGETS = "teias/tuep2040_targets.csv"
TEIAS_BATTERY_HOURS = 4.0
TEIAS_GREECE_PEAK_2040 = 10893.0      # MW, TYNDP 2026 demand, ELECTRICITY_MARKET 2040, GR00, peak over climate years
TEIAS_NEIGHBOURS = ("Greece", "Bulgaria", "Georgia", "Nakhchivan")


def water_fill(total, weights, room):
    """total split by weights, no zone above its room, the excess shared by the others; returns {zone: MW}."""
    alloc = {z: 0.0 for z in weights}
    active = {z for z in weights if weights[z] > 0 and room[z] > 1e-9}
    left = total
    while left > 1e-6 and active:
        wsum = sum(weights[z] for z in active)
        give = {z: left * weights[z] / wsum for z in active}
        full = {z for z in active if give[z] >= room[z] - alloc[z] - 1e-9}
        if not full:
            for z in active:
                alloc[z] += give[z]
            left = 0.0
        else:
            for z in full:
                left -= room[z] - alloc[z]
                alloc[z] = room[z]
            active -= full
    if left > 1.0:
        stop("TEIAS: the potential left in the zones does not hold %.0f MW" % left)
    return alloc


def teias(cols66):
    # the plan file stays in the staging folder until it is installed with the case (it is then in the data folder)
    src = DATA / TEIAS_TARGETS if (DATA / TEIAS_TARGETS).exists() else STAGE / "data_blacksea" / TEIAS_TARGETS
    targets_bytes = src.read_bytes()
    tgt = {r["item"]: float(r["value"]) for r in csv.DictReader(io.StringIO(targets_bytes.decode("utf-8-sig")))}
    base = cols66["Int_Base_v66f"]
    for case in TEIAS_CASES:
        c = cols66["Int_%s_v66f" % case]
        for k_ in ("pGenDataInput", "pStorageDataInput", "pAvailability", "pCapexTrajectories", "pDemandForecast"):
            if c[k_] != base[k_]:
                stop("Int_%s_v66f reads %s for %s" % (case, c[k_], k_))
    h6, r6, _, _ = M.table(base["pGenDataInput"])
    k = {c: i for i, c in enumerate(h6)}
    hs, rs, eols, boms = M.table(base["pStorageDataInput"])
    ks = {c: i for i, c in enumerate(hs)}
    ha, ra, eola, boma = M.table(base["pAvailability"])
    hc, rc, eolc, bomc = M.table(base["pCapexTrajectories"])
    av, cx = {r[0]: r for r in ra}, {r[0]: r for r in rc}
    edits, added, srows, extra_a, extra_c, log = {}, [], [list(r) for r in rs], [], [], []

    def copy_rows(new, donor):
        if donor in av:
            extra_a.append([new] + av[donor][1:])
        if donor in cx:
            extra_c.append([new] + cx[donor][1:])

    def fleet(kind, y):
        return sum(float(r[k["Capacity"]]) for r in r6 if r[k["z"]] in M.TRZ and r[k["tech"]] == kind
                   and r[k["Status"]] in ("1", "2") and (r[k["StYr"]] == "" or int(float(r[k["StYr"]])) <= y)
                   and (r[k["RetrYr"]] == "" or int(float(r[k["RetrYr"]])) > y))
    # solar and wind
    solar_steps = {}
    for kind, key, start in (("PV", "solar_2040", 2025), ("OnshoreWind", "onshore_wind_2040", 2025),
                             ("OffshoreWind", "offshore_wind_2040", 2030)):
        cands = {r[k["z"]]: r for r in r6 if r[k["z"]] in M.TRZ and r[k["tech"]] == kind and r[k["Status"]] == "3"}
        if len({r[k["z"]] for r in r6 if r[k["z"]] in M.TRZ and r[k["tech"]] == kind and r[k["Status"]] == "3"}) \
                != sum(1 for r in r6 if r[k["z"]] in M.TRZ and r[k["tech"]] == kind and r[k["Status"]] == "3"):
            stop("TEIAS: more than one %s candidate in a Turkish zone" % kind)
        weights = {z: float(r[k["BuildLimitperYear"]]) for z, r in cands.items()}
        room = {z: float(r[k["Capacity"]]) for z, r in cands.items()}
        f0 = fleet(kind, 2025) if start == 2025 else 0.0
        done = 0.0
        for y in GRID[1:]:
            path = tgt[key] if y >= 2040 else (f0 + (tgt[key] - f0) * max(0, y - start) / (2040 - start))
            step = path - fleet(kind, y) - done
            if step < 1.0:
                log.append("%s %d: path %.0f, fleet %.0f, no step" % (kind, y, path, fleet(kind, y)))
                continue
            alloc = water_fill(step, weights, room)
            for z, mw in alloc.items():
                if mw < 0.05:
                    continue
                d = cands[z]
                s = list(d)
                s[0] = "%s_TEIAS_%d" % (d[0], y)
                s[k["Status"]], s[k["StYr"]], s[k["Capacity"]] = "2", str(y), dec1(mw)
                added.append(s)
                copy_rows(s[0], d[0])
                room[z] -= mw
                if kind == "PV":
                    solar_steps.setdefault(y, {})[z] = mw
            done += step
            log.append("%s %d: path %.0f, fleet %.0f, step %.0f (%s)" % (kind, y, path, fleet(kind, y), step, ", ".join(
                "%s %.0f" % (z, alloc[z]) for z in sorted(alloc) if alloc[z] >= 0.05)))
        for z, r in cands.items():
            used = float(r[k["Capacity"]]) - room[z]
            if used > 0.05:
                edits[(r[0], "Capacity")] = dec1(room[z])
    # batteries
    bess = {r[ks["z"]]: r for r in srows if r[ks["z"]] in M.TRZ and r[ks["f"]] == "Battery" and r[ks["Status"]] == "3"}
    if any(r[ks["z"]] in M.TRZ and r[ks["f"]] == "Battery" and r[ks["Status"]] in ("1", "2") for r in srows):
        stop("TEIAS: a Turkish battery is already in service; the path would have to start from it")
    mw_2040, done, used = tgt["battery_2040"] / TEIAS_BATTERY_HOURS, 0.0, {}
    for y in GRID[1:]:
        step = mw_2040 * (y - 2025) / 15.0 - done
        sol = solar_steps.get(y)
        if not sol:
            stop("TEIAS: no solar row in %d to pair the batteries with" % y)
        tot = sum(sol.values())
        for z, mw_s in sol.items():
            mw = step * mw_s / tot
            d = bess[z]
            s = list(d)
            s[0] = "%s_TEIAS_%d" % (d[0], y)
            s[ks["Status"]], s[ks["StYr"]] = "2", str(y)
            s[ks["Capacity"]], s[ks["CapacityMWh"]] = dec1(mw), dec1(mw * TEIAS_BATTERY_HOURS)
            srows.append(s)
            copy_rows(s[0], d[0])
            used[z] = used.get(z, 0.0) + mw
        done += step
        log.append("Battery %d: step %.0f MW, %.0f MWh" % (y, step, step * TEIAS_BATTERY_HOURS))
    for r in srows:
        if r[0] in {d[0] for d in bess.values()} and r[ks["z"]] in used:
            u = used[r[ks["z"]]]
            r[ks["Capacity"]] = dec1(float(r[ks["Capacity"]]) - u)
            r[ks["CapacityMWh"]] = dec1(float(r[ks["CapacityMWh"]]) - u * TEIAS_BATTERY_HOURS)
    # pumped storage
    psh = [r for r in srows if r[ks["z"]] in M.TRZ and r[ks["f"]] == "Water" and r[ks["Status"]] == "3"]
    generic = [r for r in psh if r[0].startswith("PHP_Generic_")]
    rest = tgt["pumped_storage_2040"] - sum(float(r[ks["Capacity"]]) for r in psh)
    if rest < 0 or len(generic) != 3:
        stop("TEIAS: pumped storage candidates do not fit the plan (%d generic sites, rest %.0f MW)" % (len(generic),
                                                                                                        rest))
    for r in psh:
        r[ks["Status"]] = "2"
    parts = [round(rest / 3.0, 1)] * 2
    parts.append(round(rest - sum(parts), 1))
    for d, mw in zip(generic, parts):
        s = list(d)
        hours = float(d[ks["CapacityMWh"]]) / float(d[ks["Capacity"]])
        s[0] = "%s_TEIAS_2040" % d[0]
        s[ks["Status"]], s[ks["StYr"]] = "2", "2040"
        s[ks["Capacity"]], s[ks["CapacityMWh"]] = dec1(mw), dec1(mw * hours)
        srows.append(s)
        copy_rows(s[0], d[0])
    log.append("Pumped storage: %s committed at their dates, %.1f MW more in 2040 at the three generic sites" % (
        ", ".join("%s %s (%s)" % (r[0], r[ks["Capacity"]], r[ks["StYr"]]) for r in psh), rest))
    # checks on the 2040 fleet
    gen_rows = [list(r) for r in r6]
    byg = {r[0]: r for r in gen_rows}
    for (g, c), v in edits.items():
        byg[g][k[c]] = v
    gen_rows += added
    for kind, key in (("PV", "solar_2040"), ("OnshoreWind", "onshore_wind_2040"), ("OffshoreWind",
                                                                                   "offshore_wind_2040")):
        f40 = sum(float(r[k["Capacity"]]) for r in gen_rows if r[k["z"]] in M.TRZ and r[k["tech"]] == kind
                  and r[k["Status"]] in ("1", "2") and (r[k["StYr"]] == "" or int(float(r[k["StYr"]])) <= 2040))
        if abs(f40 - tgt[key]) > 5.0:
            stop("TEIAS: %s fleet in 2040 %.0f against %.0f" % (kind, f40, tgt[key]))
        if any(float(r[k["Capacity"]]) < -0.05 for r in gen_rows):
            stop("TEIAS: negative potential")
    bmw = sum(float(r[ks["Capacity"]]) for r in srows if r[ks["z"]] in M.TRZ and r[ks["f"]] == "Battery"
              and r[ks["Status"]] == "2")
    bmwh = sum(float(r[ks["CapacityMWh"]]) for r in srows if r[ks["z"]] in M.TRZ and r[ks["f"]] == "Battery"
               and r[ks["Status"]] == "2")
    pmw = sum(float(r[ks["Capacity"]]) for r in srows if r[ks["z"]] in M.TRZ and r[ks["f"]] == "Water"
              and r[ks["Status"]] == "2")
    if abs(bmwh - tgt["battery_2040"]) > 5.0 or abs(pmw - tgt["pumped_storage_2040"]) > 1.0:
        stop("TEIAS: batteries %.0f MWh, pumped storage %.0f MW" % (bmwh, pmw))
    log.append("2040: batteries %.0f MW and %.0f MWh, pumped storage %.0f MW" % (bmw, bmwh, pmw))
    files = {TEIAS_TARGETS: targets_bytes,
             "teias/pGenDataInput_v66_teias.csv": M.gen_variant(edits, add=added),
             "teias/pStorageDataInput_v66_teias.csv": M.write_table(hs, srows, eols, boms),
             "teias/pAvailabilityCustom_v66_c0_teias.csv": M.write_table(ha, ra + extra_a, eola, boma),
             "teias/pCapexTrajectoriesCustom_v66_teias.csv": M.write_table(hc, rc + extra_c, eolc, bomc)}
    names = {r[0] for r in r6} | {r[0] for r in rs}
    new = [r[0] for r in added] + [r[0] for r in srows if r[0] not in {x[0] for x in rs}]
    if len(new) != len(set(new)) or set(new) & names:
        stop("TEIAS: a new row name is not unique")
    if len(extra_a) != len(new) or len(extra_c) != len(new):
        stop("TEIAS: %d new rows, %d availability rows, %d capex rows" % (len(new), len(extra_a), len(extra_c)))
    # borders of TEIAS15
    hd, dr, _, _ = M.table(base["pDemandForecast"])
    peak = {r[0]: float(r[hd.index("2040")]) for r in dr if r[1] == "Peak" and r[0] in TEIAS_NEIGHBOURS}
    peak["Greece"] = TEIAS_GREECE_PEAK_2040
    share = {n: peak[n] / sum(peak.values()) for n in TEIAS_NEIGHBOURS}
    out = {}
    for case in TEIAS_CASES:
        col = cols66["Int_%s_v66f" % case].copy()
        col["pGenDataInput"] = "teias/pGenDataInput_v66_teias.csv"
        col["pStorageDataInput"] = "teias/pStorageDataInput_v66_teias.csv"
        col["pAvailability"] = "teias/pAvailabilityCustom_v66_c0_teias.csv"
        col["pCapexTrajectories"] = "teias/pCapexTrajectoriesCustom_v66_teias.csv"
        col["pDemandForecast"] = "load/pDemandForecast_v66_trdemandhigh.csv"
        out["Int_%s_TEIAS_v66f" % case] = col.copy()
        ht, rt, eolt, bomt = M.table(col["pTransferLimit"])
        he, re_, eole, bome = M.table(col["pExtTransferLimit"])
        yrs_t = [h for h in ht if h.isdigit()]
        yrs_e = [h for h in he if h.isdigit()]
        if yrs_t != yrs_e:
            stop("TEIAS15: year columns differ between %s and %s" % (col["pTransferLimit"], col["pExtTransferLimit"]))
        # links: (table, row index, neighbour, direction)
        links = []
        for i, r in enumerate(rt):
            a, b = r[0], r[1]
            if (a in M.TRZ) == (b in M.TRZ):
                continue
            nb = a if b in M.TRZ else b
            if nb in TEIAS_NEIGHBOURS:
                links.append(("t", i, nb, "import" if b in M.TRZ else "export", r[2]))
        for i, r in enumerate(re_):
            if r[0] in M.TRZ and r[1] in TEIAS_NEIGHBOURS:
                links.append(("e", i, r[1], r[3].lower(), r[2]))
        quarters = sorted({l[4] for l in links})
        tab = {"t": (ht, rt), "e": (he, re_)}

        def cap(l, y):
            h_, rows_ = tab[l[0]]
            return float(rows_[l[1]][h_.index(y)] or 0)
        for q in quarters:
            for dirn, key in (("import", "interconnection_import_2040"), ("export", "interconnection_export_2040")):
                mine = [l for l in links if l[4] == q and l[3] == dirn]
                inc = tgt[key] - sum(cap(l, "2040") for l in mine)
                if inc < 0:
                    stop("TEIAS15: %s %s %s already above the plan" % (case, q, dirn))
                for nb in TEIAS_NEIGHBOURS:
                    nl = [l for l in mine if l[2] == nb]
                    if not nl:
                        stop("TEIAS15: %s has no %s link to %s in %s" % (case, dirn, nb, q))
                    tot = sum(cap(l, "2040") for l in nl)
                    for l in nl:
                        part = inc * share[nb] * ((cap(l, "2040") / tot) if tot > 0 else 1.0 / len(nl))
                        h_, rows_ = tab[l[0]]
                        for y in yrs_t:
                            frac = min(1.0, max(0.0, (int(y) - 2025) / 15.0))
                            if frac > 0:
                                rows_[l[1]][h_.index(y)] = "%.1f" % (cap(l, y) + part * frac)
                tot40 = sum(cap(l, "2040") for l in mine)
                if abs(tot40 - tgt[key]) > 1.0:
                    stop("TEIAS15: %s %s %s total %.1f in 2040" % (case, q, dirn, tot40))
        tl = "teias/pTransferLimit_robg_%s_teias15_hvdc_v66.csv" % case.lower()
        el = "teias/pExtTransferLimit_robg_%s_teias15_v66.csv" % case.lower()
        files[tl] = M.write_table(ht, rt, eolt, bomt)
        files[el] = M.write_table(he, re_, eole, bome)
        col["pTransferLimit"], col["pExtTransferLimit"] = tl, el
        out["Int_%s_TEIAS15_v66f" % case] = col
        q1 = [l for l in links if l[4] == quarters[0]]
        log.append("TEIAS15 %s, %s 2040 import / export MW: %s" % (case, quarters[0], ", ".join(
            "%s %.0f / %.0f" % (nb, sum(cap(l, "2040") for l in q1 if l[2] == nb and l[3] == "import"),
                                sum(cap(l, "2040") for l in q1 if l[2] == nb and l[3] == "export"))
            for nb in TEIAS_NEIGHBOURS)))
    print("  TEIAS: %d solar and wind rows, %d storage rows added" % (len(added), len(new) - len(added)))
    for line in log:
        print("    " + line)
    return out, files


def fmt4(v):
    """A price at four decimals in the style of the v6.6 fuel file (no trailing zero)."""
    v = round(float(v), 4)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return ("%.4f" % v).rstrip("0").rstrip(".")


# ------------------------------------------------------------------------------------- EU and world gas prices
# The seven price sensitivities of v6.5 on their v6.5 cases. Border prices: the c0 variants written by session A,
# trade/pTradePrice[Export]_robg_<code>_v66_c0.csv, byte copies of the c0 variants of the rep day lot (checked here).
# Fuel (EU24NT, EU24DE and EU24GA read the TYNDP 2024 NT file, WorldGasHigh and WorldGasLow their own; EU26LEV and
# EU26HEV change no fuel): the v6.6 file plus the change the v6.5 sensitivity file makes to the v6.5 file, with the
# CO2 part on the gross carbon content of v6.6 as tools/v66/b2_costs.py did for the central:
#   new = v6.6 + (sensitivity - v6.5) - dCO2 x (net factor - gross factor)
# on the Romanian, Bulgarian and Hungarian rows that carry CO2. dCO2 (USD/t, by year) comes from the Romanian gas and
# gas CCS rows of the sensitivity (gas pays the CO2 of its content, gas CCS of a tenth of it); it is checked on the
# coal and diesel rows, whose commodity the sensitivities do not move. WorldGas moves the gas commodity only (dCO2
# below 0.01 USD/t, set to 0). The 2024 and 2025 cells of the sensitivities are those of the central, so the 2025 gas
# price of v6.6 (11.42) stands.
PRICE_SENS = {"EU26LEV": ("eu26lev", "t26lev_v63", None), "EU26HEV": ("eu26hev", "t26hev_v63", None),
              "EU24NT": ("eu24nt", "t24nt_v62", "t24nt"), "EU24DE": ("eu24de", "t24de_v63", "t24nt"),
              "EU24GA": ("eu24ga", "t24ga_v63", "t24nt"),
              "WorldGasHigh": ("worldgashigh", "worldgashigh_v6", "worldgashigh"),
              "WorldGasLow": ("worldgaslow", "worldgaslow_v6", "worldgaslow")}
PRICE_C0 = ("trade/pTradePrice_robg_v6_c0.csv", "trade/pTradePriceExport_robg_v6_c0.csv")
NET_CARBON = M.ROOT / "epm" / "resources" / "pFuelCarbonContent.csv"
FUEL_LINES = "supply/pFuelPrice_robg_v6_lines.csv"
EU3 = ("Romania", "Bulgaria", "Hungary")


def carbon_factors():
    """Net (shared resource file) and gross (v6.6 file) factors, t CO2 per MMBtu; gas CCS pays a tenth of gas."""
    with open(NET_CARBON, encoding="utf-8-sig") as fh:
        net = {r[0]: float(r[1]) for r in list(csv.reader(fh))[1:] if r}
    _, gr, _, _ = M.table("supply/pFuelCarbonContent_v66.csv")
    gross = {r[0]: float(r[1]) for r in gr}
    for f in (net, gross):
        f["GasCCS"] = 0.1 * f["Gas"]
    return net, gross


def fuel_v66(tag):
    """v6.6 version of a v6.5 price sensitivity fuel file; returns bytes and a log."""
    src = "supply/pFuelPrice_robg_%s_v62.csv" % tag
    h5, r5, _, _ = M.table(M.FUEL65)
    hs, rs, _, _ = M.table(src)
    h6, r6, eol, bom = M.table(M.FUEL66)
    if not h5 == hs == h6:
        stop("fuel headers differ for %s" % src)
    yrs = h6[2:]
    c5 = {tuple(r[:2]): [float(v) for v in r[2:]] for r in r5}
    cs = {tuple(r[:2]): [float(v) for v in r[2:]] for r in rs}
    if set(c5) != set(cs) or set(c5) != {tuple(r[:2]) for r in r6}:
        stop("fuel rows differ between %s, %s and %s" % (M.FUEL65, src, M.FUEL66))
    net, gross = carbon_factors()
    d = {k: [a - b for a, b in zip(cs[k], c5[k])] for k in cs}
    dc = [(g - c) / (net["Gas"] - net["GasCCS"]) for g, c in zip(d[("Romania", "Gas")], d[("Romania", "GasCCS")])]
    if max(abs(x) for x in dc) < 0.01:
        dc = [0.0] * len(yrs)
    worst = 0.0
    for (c, f), dd in d.items():
        if c in EU3 and f not in ("Gas", "GasCCS") and net.get(f, 0) > 0:
            gap = max(abs(a - x * net[f]) for a, x in zip(dd, dc))
            worst = max(worst, gap)
            if gap > 0.0006:
                stop("%s: %s %s moves by more than its CO2 part (gap %.4f)" % (src, c, f, gap))
            if any(abs(x) > 0.01 for x in dc) and not any(dd):
                stop("%s: %s %s carries CO2 but does not move with the CO2 price" % (src, c, f))
    rows, n = [], 0
    for r in r6:
        k = tuple(r[:2])
        if not any(d[k]):
            rows.append(r)
            continue
        fo = net.get(k[1], 0.0) if k[0] in EU3 else 0.0
        fn = gross.get(k[1], 0.0) if k[0] in EU3 else 0.0
        new = list(r[:2])
        for i, y in enumerate(yrs):
            v = float(r[i + 2]) + d[k][i] - dc[i] * (fo - fn)
            new.append(r[i + 2] if not d[k][i] and not dc[i] * (fo - fn) else fmt4(v))
        rows.append(new)
        n += 1
    # independent check on the Romanian gas row from 2026: commodity line of v6 plus the commodity change, plus the
    # CO2 price of the sensitivity times the gross factor
    with open(M.ROOT / "pre-analysis" / "output_prices" / "robg_v6" / "edit2_gas_co2_paths.csv",
              encoding="utf-8-sig") as fh:
        co2 = {}
        for r in csv.DictReader(fh):
            co2[int(r["year"])] = float(r["co2_usd_t_v6"])
    hl, rl, _, _ = M.table(FUEL_LINES)
    k = {c: i for i, c in enumerate(hl)}
    comm = next(r for r in rl if r[k["country"]] == "Romania" and r[k["fuel"]] == "Gas" and r[k["line"]] == "commodity")
    ro = next(r for r in rows if tuple(r[:2]) == ("Romania", "Gas"))
    gap = 0.0
    for i, y in enumerate(yrs):
        if int(y) < 2026:
            continue
        dcomm = d[("Romania", "Gas")][i] - dc[i] * net["Gas"]
        want = float(comm[k[y]]) + dcomm + (co2[int(y)] + dc[i]) * gross["Gas"]
        gap = max(gap, abs(float(ro[i + 2]) - want))
    if gap > 0.0006:
        stop("%s: Romanian gas from 2026 is not commodity plus CO2 on the gross basis (gap %.5f)" % (src, gap))
    log = ("%s: %d rows moved; CO2 change 2030 %.1f, 2040 %.1f USD/t; coal and diesel rows follow the CO2 change "
           "within %.4f; Romanian gas = commodity + CO2 x gross factor within %.5f"
           % (src, n, dc[yrs.index("2030")], dc[yrs.index("2040")], worst, gap))
    return M.write_table(h6, rows, eol, bom), log


def price_sens(cols66, v5):
    out, files, log = {}, {}, []
    fuels = {}
    for sens, (code, old, tag) in PRICE_SENS.items():
        names = []
        for central, kind in zip(PRICE_C0, ("pTradePrice", "pTradePriceExport")):
            new = "trade/%s_robg_%s_v66_c0.csv" % (kind, code)
            ref = "trade/%s_robg_%s_c0.csv" % (kind, old)
            if not (DATA / new).exists() or (DATA / new).read_bytes() != (DATA / ref).read_bytes():
                stop("%s missing or not a copy of %s" % (new, ref))
            hc, rc, _, _ = M.table(central)
            hn, rn, _, _ = M.table(new)
            if hc != hn or [r[:4] for r in rc] != [r[:4] for r in rn]:
                stop("%s: keys differ from %s" % (new, central))
            names.append(new)
        if tag and tag not in fuels:
            fuels[tag], line = fuel_v66(tag)
            log.append(line)
        cases = [c.split("_")[1] for c in v5.columns if c.startswith("Int_") and c.endswith("_%s_v65_5y" % sens)]
        for case in cases:
            col = cols66["Int_%s_v66f" % case].copy()
            if (col["pTradePrice"], col["pTradePriceExport"]) != PRICE_C0 or col["pFuelPrice"] != M.FUEL66:
                stop("Int_%s_v66f reads %s, %s, %s" % (case, col["pTradePrice"], col["pTradePriceExport"],
                                                       col["pFuelPrice"]))
            col["pTradePrice"], col["pTradePriceExport"] = names
            if tag:
                col["pFuelPrice"] = "supply/pFuelPrice_robg_%s_v66.csv" % tag
            out["Int_%s_%s_v66f" % (case, sens)] = col
        log.append("%s: %d cases (%s)" % (sens, len(cases), ", ".join(cases)))
    for tag, data in fuels.items():
        files["supply/pFuelPrice_robg_%s_v66.csv" % tag] = data
    for line in log:
        print("  " + line)
    return out, files


def build():
    f = pd_read("scenarios_v66f.csv")
    rows = list(f.index) + ["pEvolutionAvailability"]
    assert "pEvolutionAvailability" not in f.index
    f = f.reindex(rows, fill_value="")
    cols66 = {c: f[c] for c in f.columns}
    v5 = pd_read("scenarios_v65.csv")
    out, files = {}, {}
    o, fl = dobrogea(cols66)
    out.update(o)
    files.update(fl)
    for fn in (lambda: eu_re_plan(cols66, v5), lambda: plan_sens("GeorgiaPolicy", cols66, v5, rows),
               lambda: dry_year(cols66), lambda: tr_carbon(cols66), lambda: price_sens(cols66, v5),
               lambda: all_plans(cols66), lambda: teias(cols66)):
        o, fl = fn()
        for name in fl:
            if name in files:
                stop("file %s written twice" % name)
        out.update(o)
        files.update(fl)
    import pandas as pd
    sc = pd.DataFrame(out, index=rows)
    sc.index.name = f.index.name
    files[OUT] = sc.to_csv(lineterminator="\n").encode("utf-8")
    missing = sorted({v for c in sc.columns for v in sc[c] if v.endswith(".csv") and not (DATA / v).exists()
                      and v not in files})
    if missing:
        stop("files named but missing: %s" % missing)
    return files, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=str(STAGE))
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    files, sc = build()
    root = DATA if a.install else Path(a.stage) / "data_blacksea"
    for name, data in files.items():
        p = DATA / name
        if p.exists() and p.read_bytes() != data and name != OUT:
            stop("%s exists in the data folder with another content" % name)
    for name, data in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.read_bytes() == data:
            print("same content, left as is: %s" % p)
            continue
        p.write_bytes(data)
        print("wrote %s (%d bytes)" % (p, len(data)))
    print("%s: %d columns (%s)" % (OUT, len(sc.columns), "installed" if a.install else "staged"))


if __name__ == "__main__":
    main()
