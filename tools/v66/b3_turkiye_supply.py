"""Bridge step 3: Turkish supply and reserve rules of the rerun table (Türkiye section), and the share of the
interconnections in the planning reserve (Common section).

Tables changed: the generator and storage twins (two-year files), the custom availability, the custom capex
trajectories, the fuel prices and pSettings. One new file: a copy of the storage defaults that carries the two
storage columns the storage table does not have (StorageDuration 8 for Turkish pumped storage, FixedOMMWh for
the energy part of the Turkish battery fixed O&M), passed to the columns as pStorageDataInputDefault.

Every value written here is explicit: an empty cell would take the default of its zone and technology
(biomass heat rate 12.5, coal must-run 0.25), so a zero is written as "0".
"""
import json
from functools import lru_cache

import pandas as pd

from v66.api import BLACKSEA, DATA, fmt, num, read_table

STEP = 3
R_STO = "Storage and planning reserve (lines 3 and 11)"
R_NUC = "Nuclear (lines 24 and 25a)"
R_STC = "Storage costs (lines 20 and 26a)"
R_GCO = "Geothermal CO2 (line 27)"
R_BIO = "Biomass (lines 28 and 28b)"
R_COP = "Imported coal price (line 22)"
R_FLT = "2025 fleet (line 2)"
R_CLN = "Clean-up (line 26c)"
R_GAS = "Gas availability (line 29)"
R_GEO = "Geothermal availability (line 43)"
R_SPN = "Spinning reserve shares"
R_COA = "Coal availability by plant (line 42)"
R_INT = "Interconnections in the planning reserve"
ROWS = [R_STO, R_NUC, R_STC, R_GCO, R_BIO, R_COP, R_FLT, R_CLN, R_GAS, R_GEO, R_SPN, R_COA, R_INT]

TR = ("Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna")
Q = ("Q1", "Q2", "Q3", "Q4")
GEN_SRC = "supply/pGenDataInput_v63_2y.csv"
STO_SRC = "supply/pStorageDataInput_v6_2y.csv"
AV_SRC = "supply/pAvailabilityCustom_v6.csv"
STO_DEF_SRC = "supply/pStorageDataInputDefault.csv"
STO_DEF_OUT = "supply/pStorageDataInputDefault_v66.csv"
GAS_FILE = "Data/Turkey/epias_gas/proposed_inputs/diff_vs_pAvailabilityCustom_v6_V1.csv"
COAL_FILE = "Data/Turkey/epias_plants/proposed_inputs/coal_availability_proposed.csv"
GEO_FILE = "Data/Turkey/epias_plants/proposed_inputs/geothermal_availability_proposed.csv"
GEO_CF_FILE = "Data/Turkey/epias_plants/analysis_out/geothermal_quarter_cf_teias_capacity.csv"
TUREB_FILE = "deck_generators/8611614f/wind_dig/tureb_operational_jul2026.json"
WIND_OBS_FILE = "deck_generators/8611614f/wind_dig/wind_obs.json"

# settings of the storage row (Cameroon method) and of the interconnection row
SETTINGS = {"sStorageCreditHours": "4", "sStorageCapacityCredit": "0.75", "fRORCreditMeanOutput": "1",
            "fCountIntercoForReserves": "1", "sIntercoReserveShare": "0.5", "sExtIntercoReserveShare": "0.5"}
# nuclear
AKKUYU_STYR = {"AKKUYU_1": 2028, "AKKUYU_2": 2030, "AKKUYU_3": 2030, "AKKUYU_4": 2030}
NUC_CAPEX = 5.2
NUC_ROWS = ["AKKUYU_%d" % i for i in range(1, 5)] + ["SINOP_%d" % i for i in range(1, 5)] + \
           ["TRAKYA_%d" % i for i in range(1, 5)]
# batteries: 150 $/kW + 97 $/kWh in 2025, fixed O&M 4 % of capex, life 15 years, round trip 85 %
BAT_CAPEX_MW = 0.15          # M$/MW
BAT_CAPEX_MWH = 97.0         # $/kWh (the model multiplies CapexMWh by 1e3 per MWh)
BAT_FOM_MW = 0.04 * 150e3    # $/MW-yr
BAT_FOM_MWH = 0.04 * 97e3    # $/MWh-yr, in FixedOMMWh
BAT_LIFE, BAT_EFF, BAT_HOURS_CAP = 15, 0.85, 8
BAT_PATH = {2025: 1.0, 2030: 0.875, 2035: 0.76, 2040: 0.69, 2050: 0.55}
PHS_CAPEX, PHS_EFF, PHS_LIFE, PHS_HOURS = 2.125, 0.8, 50, 8
# fuels, biomass, geothermal
COAL_PRICE = 3.9             # $/MMBtu, 93 $/t at 6,000 kcal/kg
GEO_AV = (0.738, 0.656, 0.600, 0.729)
GEO_ROWS = ("WestAna_Agg_Geo", "WestMed_Agg_Geo")
# spinning reserve
RES_HYDRO, RES_OCGT = 0.45, 0.2
# coal
AFSIN = {"A": (["AFSIN_ELBISTAN_A%d" % i for i in range(1, 5)], 1355.0, 580.0, (0.371, 0.418, 0.432, 0.435)),
         "B": (["EUAS_AFSIN_ELBISTAN_B%d" % i for i in range(1, 5)], 1440.0, 1000.0, (0.261, 0.268, 0.347, 0.279))}
MUSTRUN = {"TUNCBILEK_A": 0.2, "TUNCBILEK_B1": 0.2, "TUNCBILEK_B2": 0.2, "CUMRA_TERMIK_KONYA": 0.0}
# 2025 fleet, Ministry of Energy, end of December 2025
FLEET_2025 = {"PV": 25109.0, "OnshoreWind": 14774.0}


def is_tr(z):
    return z in TR


def cap_of(x):
    v = num(x)
    return 0.0 if v is None else v


# Sources, read once and the same for every case

@lru_cache(maxsize=None)
def src_gen():
    return read_table(DATA / GEN_SRC)


@lru_cache(maxsize=None)
def src_sto():
    return read_table(DATA / STO_SRC)


@lru_cache(maxsize=None)
def gas_proposal():
    df = read_table(BLACKSEA / GAS_FILE)
    keep = {r["g"]: tuple(num(r["V1_Q%d" % i]) for i in range(1, 5)) for _, r in df.iterrows()
            if r["group"] != "no gas output"}
    idle = tuple(r["g"] for _, r in df.iterrows() if r["group"] == "no gas output")
    idle_mw = sum(num(r["cap_MW"]) for _, r in df.iterrows() if r["group"] == "no gas output")
    return keep, idle, idle_mw


@lru_cache(maxsize=None)
def coal_proposal():
    """Quarterly ceilings by row: observed 2018 to 2025 factors, Afşin A and B on their derated capacity."""
    df = read_table(BLACKSEA / COAL_FILE)
    out, raw = {}, {}
    for _, r in df.iterrows():
        raw[r["gen"]] = tuple(num(r["new_Q%d" % i]) for i in range(1, 5))
        out[r["gen"]] = raw[r["gen"]]
    for rows, old, new, _spec in AFSIN.values():
        for g in rows:
            out[g] = tuple(round(v * old / new, 3) for v in raw[g])
    return out, raw


@lru_cache(maxsize=None)
def removed_sets():
    """Names that leave every table: Turkish generator rows without a capacity (clean-up), the idle gas rows,
    and the Turkish battery rows of fixed duration (replaced by one row per zone)."""
    gen = src_gen()
    empty = tuple(r["g"] for _, r in gen.iterrows() if is_tr(r["z"]) and cap_of(r["Capacity"]) == 0)
    sto = src_sto()
    bess = tuple(r["g"] for _, r in sto.iterrows() if is_tr(r["z"]) and r["tech"] == "Storage" and r["f"] == "Battery")
    return empty, gas_proposal()[1], bess


def all_removed():
    e, g, b = removed_sets()
    return set(e) | set(g) | set(b)


@lru_cache(maxsize=None)
def phs_rows():
    return tuple(r["g"] for _, r in src_sto().iterrows()
                 if is_tr(r["z"]) and r["tech"] == "Storage" and r["f"] == "Water")


@lru_cache(maxsize=None)
def battery_plan():
    """One battery row per zone: name, template row of the old fixed durations, build limit = sum of the zone's
    duration variants (the zone limit had been divided between them)."""
    plan = {}
    for _, r in src_sto().iterrows():
        if is_tr(r["z"]) and r["tech"] == "Storage" and r["f"] == "Battery":
            p = plan.setdefault(r["z"], {"name": "%s_BESS_Cand" % r["z"], "olds": [], "limit": 0.0})
            p["olds"].append(r["g"])
            p["limit"] += cap_of(r["BuildLimitperYear"])
    return {z: plan[z] for z in TR if z in plan}


@lru_cache(maxsize=None)
def biomass_national():
    """Capacity-weighted quarterly availability of the existing Turkish biomass rows outside EastAna."""
    gen, av = src_gen(), read_table(DATA / AV_SRC)
    avm = {r[av.columns[0]]: [num(r[q]) for q in Q] for _, r in av.iterrows()}
    s, c = [0.0] * 4, 0.0
    for _, r in gen.iterrows():
        if is_tr(r["z"]) and r["f"] == "Biomass" and r["Status"] == "1" and r["z"] != "EastAna":
            cap = cap_of(r["Capacity"])
            c += cap
            for i in range(4):
                s[i] += cap * avm[r["g"]][i]
    return tuple(round(x / c, 3) for x in s)


def tr_key(s):
    s = s.strip().replace("İ", "i").replace("I", "ı").lower()
    for a, b in zip("ıişğüöç", "iisguoc"):
        s = s.replace(a, b)
    return s.replace(" ", "")


@lru_cache(maxsize=None)
def fleet_2025():
    """Rows added to reach the Ministry fleet of end 2025, MW by zone and technology.

    Solar: the gap split pro rata to the zone's solar in service at the end of 2024 (Status 1 rows).
    Wind: TÜREB plants commissioned in 2025 (multi-phase rows split evenly between their years, multi-province
    rows evenly between provinces), placed in zones with the province map of the wind level work, scaled to the
    implied 2025 additions (gap plus the model's committed 2025 rows), net of the committed 2025 rows of each
    zone (no negative value) and rescaled to the gap."""
    gen = src_gen()
    end24 = {t: {z: 0.0 for z in TR} for t in FLEET_2025}
    com25 = {t: {z: 0.0 for z in TR} for t in FLEET_2025}
    for _, r in gen.iterrows():
        if not is_tr(r["z"]) or r["tech"] not in FLEET_2025:
            continue
        if r["Status"] == "1":
            end24[r["tech"]][r["z"]] += cap_of(r["Capacity"])
        elif r["Status"] == "2" and num(r["StYr"]) is not None and num(r["StYr"]) <= 2025:
            com25[r["tech"]][r["z"]] += cap_of(r["Capacity"])
    gap = {t: FLEET_2025[t] - sum(end24[t].values()) - sum(com25[t].values()) for t in FLEET_2025}
    share = {}
    share["PV"] = {z: end24["PV"][z] for z in TR}
    tureb = json.load(open(BLACKSEA / TUREB_FILE, encoding="utf-8"))
    prov = {k: v["zone"] for k, v in json.load(open(BLACKSEA / WIND_OBS_FILE, encoding="utf-8"))["provinces"].items()}
    alias = {"AFYON": "Afyonkarahisar", "ÇORLU": "Tekirdağ"}
    add = {z: 0.0 for z in TR}
    unmatched = []
    for r in tureb:
        ys = r["years"]
        if not ys or 2025 not in ys:
            continue
        w = ys.count(2025) / len(ys)
        names = [alias.get(n, n) for n in r["province"].replace(" ", "").split("/") if n]
        for n in names:
            if tr_key(n) in prov:
                add[prov[tr_key(n)]] += w * r["mwm"] / len(names)
            else:
                unmatched.append(r["province"])
    if unmatched:
        raise ValueError("TÜREB provinces without a zone: %s" % sorted(set(unmatched)))
    k = (gap["OnshoreWind"] + sum(com25["OnshoreWind"].values())) / sum(add.values())
    share["OnshoreWind"] = {z: max(0.0, add[z] * k - com25["OnshoreWind"][z]) for z in TR}
    out = {}
    for t in FLEET_2025:
        tot = sum(share[t].values())
        mw = {z: round(gap[t] * share[t][z] / tot, 3) for z in TR if share[t][z] > 0}
        big = max(mw, key=mw.get)
        mw[big] = round(mw[big] + round(gap[t], 3) - sum(mw.values()), 3)
        out[t] = mw
    info = {"gap": gap, "end24": {t: sum(v.values()) for t, v in end24.items()},
            "com25": {t: sum(v.values()) for t, v in com25.items()}, "tureb_2025_mwm": sum(add.values()),
            "scale": k}
    return out, info


FLEET_NAME = {"PV": "%s_PV_Fleet2025", "OnshoreWind": "%s_Onshore_Fleet2025"}
FLEET_TEMPLATE = {"PV": "%s_Agg_DistPV", "OnshoreWind": "%s_Agg_Onshore"}


def fleet_rows():
    """(new name, template name, zone, technology, MW) of the 2025 fleet rows."""
    mw, _ = fleet_2025()
    return [(FLEET_NAME[t] % z, FLEET_TEMPLATE[t] % z, z, t, v) for t in FLEET_2025 for z, v in mw[t].items()]


def path_value(year):
    ys = sorted(BAT_PATH)
    if year <= ys[0]:
        return BAT_PATH[ys[0]]
    if year >= ys[-1]:
        return BAT_PATH[ys[-1]]
    for a, b in zip(ys, ys[1:]):
        if a <= year <= b:
            return BAT_PATH[a] + (BAT_PATH[b] - BAT_PATH[a]) * (year - a) / (b - a)


def append_rows(df, rows):
    if not rows:
        return df
    return pd.concat([df, pd.DataFrame(rows, columns=df.columns)], ignore_index=True)


def set_cell(df, i, col, value):
    """Write a value; a cell already holding the same number keeps its text (an empty cell is never the same)."""
    new = value if isinstance(value, str) else fmt(value)
    old = df.at[i, col]
    if num(old) is not None and num(new) is not None and abs(num(old) - num(new)) < 1e-12:
        return
    df.at[i, col] = new


# Transforms

def transform(param, rel, df, ctx):
    if param == "pGenDataInput":
        return tf_gen(df, rel, ctx)
    if param == "pStorageDataInput":
        return tf_storage(df, rel, ctx)
    if param == "pAvailability":
        return tf_availability(df, rel, ctx)
    if param == "pCapexTrajectories":
        return tf_trajectories(df, rel, ctx)
    if param == "pFuelPrice":
        return tf_fuel(df, rel, ctx)
    if param in ("pVREgenProfile", "pEvolutionAvailability"):
        gone = all_removed()
        keep = ~df[df.columns[0]].isin(gone)
        if keep.all():
            return None
        ctx.note(R_CLN, param, rel, "%d rows of removed generators dropped" % (~keep).sum())
        return df[keep].reset_index(drop=True)
    return None


def tf_gen(df, rel, ctx):
    if rel != GEN_SRC:
        raise ValueError("b3 expects the generator twin %s, got %s" % (GEN_SRC, rel))
    df = df.copy()
    empty, idle, _ = removed_sets()
    caps = dict(zip(df["g"], df["Capacity"]))
    still = [g for g in empty if g in caps and cap_of(caps[g]) != 0]
    if still:
        raise ValueError("rows listed as empty now carry a capacity: %s" % still[:5])
    n0 = len(df)
    n_empty = df["g"].isin(empty).sum()
    n_idle = df["g"].isin(idle).sum()
    df = df[~df["g"].isin(set(empty) | set(idle))].reset_index(drop=True)
    ctx.note(R_CLN, "pGenDataInput", rel, "%d Turkish rows without a capacity removed (%d committed solar and wind "
             "rows, %d hydro rows: %s); %d rows before, %d after this and the gas removal"
             % (n_empty, sum(1 for g in empty if not g.startswith(("ROR_", "Hydro_"))),
                sum(1 for g in empty if g.startswith(("ROR_", "Hydro_"))),
                ", ".join(g for g in empty if g.startswith(("ROR_", "Hydro_"))), n0, len(df)))
    ctx.note(R_GAS, "pGenDataInput", rel, "%d gas rows without gas output since 2018 removed from the fleet rather "
             "than set to 0 (%s; %s MW; EPİAŞ by plant 2018 to 2025, file %s)"
             % (n_idle, ", ".join(idle), fmt(round(gas_proposal()[2], 1)), GAS_FILE))
    ix = {g: i for i, g in enumerate(df["g"])}
    # nuclear
    for g, y in AKKUYU_STYR.items():
        set_cell(df, ix[g], "StYr", y)
    for g in NUC_ROWS:
        set_cell(df, ix[g], "Capex", NUC_CAPEX)
    ctx.note(R_NUC, "pGenDataInput", rel, "AKKUYU_1 StYr 2028, AKKUYU_2 to 4 StYr 2030 (AKKUYU_4 from 2032; Akkuyu "
             "schedule two years after the official target; with fCommitNextModelYear = 1 the 5-year grid builds "
             "all four in 2030)")
    ctx.note(R_NUC, "pGenDataInput", rel, "Capex 5.2 M$/MW (5,200 $/kW) on AKKUYU_1 to 4, SINOP_1 to 4, TRAKYA_1 "
             "to 4 (from 4.56, 3.96, 3.96; Akkuyu 24 to 25 bn$ for 4.8 GW, Rosatom 2025; Barakah 5,300 to "
             "5,700 $/kW); SMR rows unchanged at 8")
    tr = df["z"].isin(TR)
    geo = df.index[tr & (df["f"] == "Geothermal")]
    for i in geo:
        set_cell(df, i, "HeatRate", 1)
    ctx.note(R_GCO, "pGenDataInput", rel, "HeatRate 1 on the %d Turkish geothermal rows (%s), so that emissions = "
             "output x 1 x the geothermal carbon content 0.2 tCO2/MWh of the carbon file (block b2); fuel price "
             "stays 0; Akın et al., Stanford Geothermal Workshop 2020" % (len(geo), ", ".join(df.loc[geo, "g"])))
    bio = df.index[tr & (df["f"] == "Biomass") & df["Status"].isin(["1", "2"])]
    for i in bio:
        set_cell(df, i, "HeatRate", "0")
    ctx.note(R_BIO, "pGenDataInput", rel, "HeatRate written as an explicit 0 (from 13.5; an empty cell would take "
             "the default 12.5) on the %d existing and committed Turkish biomass rows, so they run without fuel "
             "cost; candidates keep 13.5 at 5 $/MMBtu; EPİAŞ output by plant 2018 to 2025 (fleet about 48 %% "
             "on 2.2 GW), Data/Turkey/epias_plants/analysis_out (biomass_kind.csv, biomass_zone_cf.csv)" % len(bio))
    hyd = df.index[tr & (df["tech"] == "ReservoirHydro")]
    ocgt = df.index[tr & (df["tech"] == "OCGT")]
    for i in hyd:
        set_cell(df, i, "ResLimShare", RES_HYDRO)
    for i in ocgt:
        set_cell(df, i, "ResLimShare", RES_OCGT)
    ctx.note(R_SPN, "pGenDataInput", rel, "ResLimShare 0.45 on the %d Turkish reservoir hydro rows and 0.2 on the "
             "%d Turkish OCGT rows (from 0.10; the values of the six other countries); other Turkish technologies "
             "unchanged" % (len(hyd), len(ocgt)))
    for key, (rows, old, new, _spec) in AFSIN.items():
        f = new / old
        for g in rows:
            i = ix[g]
            c0 = cap_of(df.at[i, "Capacity"])
            set_cell(df, i, "Capacity", round(c0 * f, 6))
            if cap_of(df.at[i, "BuildLimitperYear"]) == c0:
                set_cell(df, i, "BuildLimitperYear", round(c0 * f, 6))
        ctx.note(R_COA, "pGenDataInput", rel, "Afşin-Elbistan %s derated from %s to %s MW (each row x %.4f, "
                 "Capacity and BuildLimitperYear): highest hourly output since 2023, EPİAŞ by plant, "
                 "Data/Turkey/epias_plants/agg" % (key, fmt(old), fmt(new), f))
    for g, v in MUSTRUN.items():
        set_cell(df, ix[g], "MinGenShareAllHours", fmt(v))
    ctx.note(R_COA, "pGenDataInput", rel, "MinGenShareAllHours written explicitly: TUNCBILEK_A, TUNCBILEK_B1, "
             "TUNCBILEK_B2 at 0.2 (lowest ceiling 0.226) and CUMRA_TERMIK_KONYA at 0 (Q4 ceiling 0.002; an "
             "empty cell would take the default 0.25 of pGenDataInputDefault); other coal rows keep the default 0.25")
    # 2025 fleet: one row per zone and technology, copy of the zone's existing aggregate
    new = []
    for name, tmpl, z, t, mw in fleet_rows():
        if name in ix:
            raise ValueError("%s already in the generator table" % name)
        row = df.loc[ix[tmpl]].copy()
        row["g"], row["Status"], row["StYr"] = name, "1", "2025"
        row["Capacity"], row["BuildLimitperYear"] = fmt(mw), fmt(mw)
        new.append(row.tolist())
    df = append_rows(df, new)
    mw, info = fleet_2025()
    ctx.note(R_FLT, "pGenDataInput", rel, "2025 fleet: %s solar MW in %d rows (%s) and %s onshore wind MW in %d rows "
             "(%s), Status 1, StYr 2025, copies of the zone's existing aggregate (DistPV for solar); Ministry of "
             "Energy end 2025: solar 25,109 MW, wind 14,774 MW, model before: %s and %s MW"
             % (fmt(round(sum(mw["PV"].values()), 3)), len(mw["PV"]),
                ", ".join("%s %s" % (z, fmt(round(v, 1))) for z, v in mw["PV"].items()),
                fmt(round(sum(mw["OnshoreWind"].values()), 3)), len(mw["OnshoreWind"]),
                ", ".join("%s %s" % (z, fmt(round(v, 1))) for z, v in mw["OnshoreWind"].items()),
                fmt(round(info["end24"]["PV"] + info["com25"]["PV"], 1)),
                fmt(round(info["end24"]["OnshoreWind"] + info["com25"]["OnshoreWind"], 1))))
    ctx.note(R_FLT, "pGenDataInput", rel, "split by zone: solar pro rata to the zone's solar at the end of 2024; "
             "wind from the TÜREB plants commissioned in 2025 (%s, %s MWm in 2025, provinces to zones with %s), "
             "scaled by %.4f to the implied 2025 additions, net of the committed 2025 rows of each zone, no negative "
             "value (WestMed 0: its committed 2025 rows exceed TÜREB), rescaled to the gap"
             % (TUREB_FILE, fmt(round(info["tureb_2025_mwm"], 1)), WIND_OBS_FILE, info["scale"]))
    return df


def tf_storage(df, rel, ctx):
    if rel != STO_SRC:
        raise ValueError("b3 expects the storage twin %s, got %s" % (STO_SRC, rel))
    df = df.copy()
    plan = battery_plan()
    olds = [g for p in plan.values() for g in p["olds"]]
    pos = [i for i, g in enumerate(df["g"]) if g in set(olds)]
    if len(pos) != len(olds):
        raise ValueError("Turkish battery rows missing from the storage table")
    new = []
    for z, p in plan.items():
        tmpl = df.loc[df["g"] == ([g for g in p["olds"] if g.endswith("-4h")] or p["olds"])[0]].iloc[0].copy()
        limit = sum(cap_of(df.loc[df["g"] == g, "BuildLimitperYear"].iloc[0]) for g in p["olds"])
        cap = cap_of(tmpl["Capacity"])
        vals = {"g": p["name"], "Status": "3", "Life": fmt(BAT_LIFE), "BuildLimitperYear": fmt(round(limit, 6)),
                "CapacityMWh": fmt(cap * BAT_HOURS_CAP), "Efficiency": fmt(BAT_EFF), "Capex": fmt(BAT_CAPEX_MW),
                "FOMperMW": fmt(BAT_FOM_MW), "VOM": "0", "CapexMWh": fmt(BAT_CAPEX_MWH)}
        for c, v in vals.items():
            tmpl[c] = v
        # StorageDuration and FixedOMMWh are absent from the v6.5 table; block b2 adds FixedOMMWh for the batteries
        # outside Turkiye and checks that no other row fills it, so both stay empty here and the Turkish values
        # come from the storage defaults of this block (FixedOMMWh 3,880 for batteries, StorageDuration 8 for
        # pumped storage)
        for c in ("StorageDuration", "FixedOMMWh"):
            if c in tmpl.index:
                tmpl[c] = ""
        new.append(tmpl.tolist())
    head = df.iloc[:min(pos)]
    tail = df.iloc[min(pos):]
    tail = tail[~tail["g"].isin(olds)]
    df = pd.concat([head, pd.DataFrame(new, columns=df.columns), tail], ignore_index=True)
    ctx.note(R_STO, "pStorageDataInput", rel, "the %d Turkish battery rows of fixed duration (1, 2, 4, 6 and 8 h; "
             "Trakia without 1 h) replaced by one row of free duration per zone (%s): StorageDuration empty, "
             "CapacityMWh = Capacity x 8 h = %s MWh as a cap (base.gms caps the energy at CapacityMWh and keeps it "
             "at least equal to the power), BuildLimitperYear = sum of the zone's duration variants (%s MW a year)"
             % (len(olds), ", ".join(p["name"] for p in plan.values()), fmt(cap * BAT_HOURS_CAP),
                ", ".join("%s %s" % (z, fmt(p["limit"])) for z, p in plan.items())))
    ctx.note(R_STC, "pStorageDataInput", rel, "Turkish batteries: Capex 0.15 M$/MW and CapexMWh 97 $/kWh (150 $/kW + "
             "97 $/kWh in 2025, so 4 h = 538 $/kW = 135 $/kWh; Ember December 2025, 125 $/kWh all-in for 4 h, plus "
             "about 10 $/kWh of Turkish duties; split from NREL 2025), FOMperMW 6,000 $/MW-yr (4 %% of 150 $/kW) "
             "plus FixedOMMWh 3,880 $/MWh-yr (4 %% of 97 $/kWh, in %s), Life 15, Efficiency 0.85 (NREL 2025); VOM "
             "written as 0" % STO_DEF_OUT)
    ctx.note(R_CLN, "pStorageDataInput", rel, "battery variable O&M written as 0 on the Turkish battery rows (the "
             "value the defaults gave; NREL counts wear in the fixed O&M)")
    phs = [i for i, g in enumerate(df["g"]) if g in phs_rows()]
    for i in phs:
        set_cell(df, i, "Capex", PHS_CAPEX)
        set_cell(df, i, "Efficiency", PHS_EFF)
        set_cell(df, i, "Life", PHS_LIFE)
        set_cell(df, i, "CapacityMWh", cap_of(df.at[i, "Capacity"]) * PHS_HOURS)
        if "StorageDuration" in df.columns and df.at[i, "StorageDuration"] != "":
            set_cell(df, i, "StorageDuration", PHS_HOURS)
    ctx.note(R_STO, "pStorageDataInput", rel, "Turkish pumped storage (%s) at 8 h: CapacityMWh = 8 x Capacity, "
             "duration fixed by StorageDuration 8 in %s; Capex 2.125 M$/MW for 8 h kept, Efficiency 0.8, Life 50"
             % (", ".join(phs_rows()), STO_DEF_OUT))
    return df


def tf_availability(df, rel, ctx):
    df = df.copy()
    gcol = df.columns[0]
    gone = all_removed()
    # copies for the new rows, taken before the removal
    plan = battery_plan()
    bat_tmpl = {}
    for z, p in plan.items():
        hit = df[df[gcol].isin(p["olds"])]
        if not hit.empty:
            bat_tmpl[p["name"]] = hit.iloc[0].copy()
    n_gone = df[gcol].isin(gone).sum()
    df = df[~df[gcol].isin(gone)].reset_index(drop=True)
    ix = {g: i for i, g in enumerate(df[gcol])}
    ctx.note(R_CLN, "pAvailability", rel, "%d rows of removed generators dropped (Turkish rows without a capacity, "
             "the six idle gas rows, the Turkish battery rows of fixed duration)" % n_gone)
    keep, idle, _ = gas_proposal()
    n = 0
    for g, v in keep.items():
        for q, x in zip(Q, v):
            set_cell(df, ix[g], q, x)
        n += 1
    better = sorted(g for g, v in keep.items() if any(abs(a - b) > 1e-9 for a, b in zip(v, (0.85, 0.8, 0.85, 0.85))))
    ctx.note(R_GAS, "pAvailability", rel, "%d Turkish gas rows (CCGT and OCGT, existing, committed, candidates) at "
             "0.85 / 0.80 / 0.85 / 0.85 (from 0.70 / 0.60 / 0.70 / 0.70), %d rows at their best observed quarter "
             "where higher (%s); file %s, column V1" % (n, len(better), ", ".join(better), GAS_FILE))
    for g in GEO_ROWS:
        for q, x in zip(Q, GEO_AV):
            set_cell(df, ix[g], q, x)
    ctx.note(R_GEO, "pAvailability", rel, "WestAna_Agg_Geo and WestMed_Agg_Geo at 0.738 / 0.656 / 0.600 / 0.729 "
             "(from 0.81 / 0.75 / 0.65 / 0.75 and 0.76 / 0.70 / 0.60 / 0.70): national observed quarterly capacity "
             "factor 2023 to 2025, EPİAŞ output by plant over TEİAŞ capacity (%s), in place of the 2018 to 2025 "
             "values of %s; must-run 0.55 stays below every quarter" % (GEO_CF_FILE, GEO_FILE))
    nat = biomass_national()
    east = [g for g in df[gcol] if g.startswith("EastAna_Agg_Biomass")]
    for g in east:
        for q, x in zip(Q, nat):
            set_cell(df, ix[g], q, x)
    ctx.note(R_BIO, "pAvailability", rel, "EastAna biomass rows (%s) aligned on the national value %s (capacity "
             "weighted availability of the existing Turkish biomass rows of the eight other zones; from about 0.199)"
             % (", ".join(east), " / ".join(fmt(x) for x in nat)))
    coal, _raw = coal_proposal()
    for g, v in coal.items():
        for q, x in zip(Q, v):
            set_cell(df, ix[g], q, x)
    ctx.note(R_COA, "pAvailability", rel, "%d Turkish coal rows at their observed quarterly capacity factor, mean "
             "2018 to 2025 (EPİAŞ by plant; 13 rows at the type mean), file %s; Afşin A at %s and Afşin B at %s on "
             "the derated capacity; candidates CENAL_3 and AFSIN_ELBISTAN_CD unchanged"
             % (len(coal), COAL_FILE, " / ".join(fmt(x) for x in coal[AFSIN["A"][0][0]]),
                " / ".join(fmt(x) for x in coal[AFSIN["B"][0][0]])))
    new = []
    for name, row in bat_tmpl.items():
        row = row.copy()
        row[gcol] = name
        new.append(row.tolist())
    tmpl_rows = {}
    for name, tmpl, z, t, mw in fleet_rows():
        if tmpl in ix:
            row = df.loc[ix[tmpl]].copy()
            row[gcol] = name
            new.append(row.tolist())
            tmpl_rows[name] = tmpl
    df = append_rows(df, new)
    ctx.note(R_STO, "pAvailability", rel, "availability of the new battery rows copied from the zone's former "
             "battery rows (%d rows)" % len(bat_tmpl))
    ctx.note(R_FLT, "pAvailability", rel, "availability of the 2025 fleet rows copied from the zone's aggregate "
             "(%d of %d rows; a row without a custom template takes the default of its zone and technology)"
             % (len(tmpl_rows), len(fleet_rows())))
    return df


def tf_trajectories(df, rel, ctx):
    df = df.copy()
    gcol = df.columns[0]
    years = [c for c in df.columns[1:] if num(c) is not None]
    gone = all_removed()
    n_gone = df[gcol].isin(gone).sum()
    df = df[~df[gcol].isin(gone)].reset_index(drop=True)
    ix = {g: i for i, g in enumerate(df[gcol])}
    ctx.note(R_CLN, "pCapexTrajectories", rel, "%d rows of removed generators dropped" % n_gone)
    for g in phs_rows():
        if g in ix:
            for c in years:
                set_cell(df, ix[g], c, 1)
    ctx.note(R_STC, "pCapexTrajectories", rel, "Turkish pumped storage (%s) flat at 1 in every year (from a fall of "
             "3.6 points a year to 0.10 in 2050, unsourced)" % ", ".join(phs_rows()))
    new = []
    for z, p in battery_plan().items():
        row = pd.Series([""] * len(df.columns), index=df.columns)
        row[gcol] = p["name"]
        for c in years:
            row[c] = fmt(round(path_value(int(num(c))), 6))
        new.append(row.tolist())
    for name, tmpl, z, t, mw in fleet_rows():
        if tmpl in ix:
            row = df.loc[ix[tmpl]].copy()
            row[gcol] = name
            new.append(row.tolist())
    df = append_rows(df, new)
    ctx.note(R_STC, "pCapexTrajectories", rel, "new Turkish battery rows on the NREL 2025 mid case rebased to 2025: "
             "2025 1, 2030 0.875, 2035 0.76, 2040 0.69, 2050 0.55, linear in between, flat after 2050 (applies to "
             "Capex and CapexMWh)")
    ctx.note(R_FLT, "pCapexTrajectories", rel, "trajectory rows of the 2025 fleet rows copied from their aggregate")
    return df


def tf_fuel(df, rel, ctx):
    df = df.copy()
    ccol, fcol = df.columns[0], df.columns[1]
    hit = df.index[(df[ccol] == "Turkiye") & (df[fcol] == "ImportedCoal")]
    if len(hit) != 1:
        raise ValueError("one Turkiye ImportedCoal row expected in %s" % rel)
    old = df.at[hit[0], df.columns[2]]
    for c in df.columns[2:]:
        set_cell(df, hit[0], c, COAL_PRICE)
    ctx.note(R_COP, "pFuelPrice", rel, "Turkiye ImportedCoal 3.9 $/MMBtu in every year, constant in real terms "
             "(from %s): 93 $/t at 6,000 kcal/kg (23.81 MMBtu/t); 2025 customs (UN Comtrade HS 2701.12) Russian "
             "coal 93 $/t CIF, Metal Expert 2025 mean 93 $/t, Platts CIF Med 86 $/t" % old)
    return df


# Settings and new files

def settings(ctx):
    ctx.note(R_STO, "pSettings", "pSettings", "sStorageCreditHours = 4 and sStorageCapacityCredit = 0.75 (Cameroon "
             "method: storage counts at most 0.75 x its power and 0.75 x its energy / 4 h, so 1 h counts 19 %, "
             "4 h 75 %); fRORCreditMeanOutput = 1 (run-of-river credit = its mean output, profile x availability "
             "weighted by hours)")
    ctx.note(R_INT, "pSettings", "pSettings", "fCountIntercoForReserves = 1, sIntercoReserveShare = 0.5 (lines between "
             "modelled countries) and sExtIntercoReserveShare = 0.5 (import limits from external zones): every line "
             "counts at 50 % of its import limit; GB capacity market 61 to 77 % for 2029/30, lower here")
    return dict(SETTINGS)


def storage_defaults():
    d = read_table(DATA / STO_DEF_SRC)
    for i, r in d.iterrows():
        if is_tr(r["z"]) and r["tech"] == "Storage" and r["f"] == "Battery":
            set_cell(d, i, "FixedOMMWh", BAT_FOM_MWH)
        if is_tr(r["z"]) and r["tech"] == "Storage" and r["f"] == "Water":
            set_cell(d, i, "StorageDuration", PHS_HOURS)
    return d


def new_files(ctx):
    ctx.note(R_STC, "pStorageDataInputDefault", STO_DEF_OUT, "copy of %s with FixedOMMWh 3,880 $/MWh-yr (4 %% of "
             "97 $/kWh) on the nine Turkish battery default rows: the energy part of the battery fixed O&M, since "
             "the storage table has no FixedOMMWh column" % STO_DEF_SRC)
    ctx.note(R_STO, "pStorageDataInputDefault", STO_DEF_OUT, "StorageDuration 8 on the nine Turkish pumped-storage "
             "default rows (the storage table has no StorageDuration column): pumped storage at a fixed 8 h, "
             "battery default rows left empty (free duration)")
    return {STO_DEF_OUT: storage_defaults()}


def scenario_rows(ctx):
    return {"pStorageDataInputDefault": STO_DEF_OUT}


# Checks

def checks(final, ctx):
    fails = []

    def need(cond, ok, bad):
        if cond:
            ctx.check_note(ok)
        else:
            fails.append(bad)

    gen, sto, av = final.get("pGenDataInput"), final.get("pStorageDataInput"), final.get("pAvailability")
    tj, fp, st = final.get("pCapexTrajectories"), final.get("pFuelPrice"), final.get("pSettings")
    sdef, gdef, adef = final.get("pStorageDataInputDefault"), final.get("pGenDataInputDefault"), \
        final.get("pAvailabilityDefault")
    for name, t in (("pGenDataInput", gen), ("pStorageDataInput", sto), ("pAvailability", av),
                    ("pCapexTrajectories", tj), ("pFuelPrice", fp), ("pSettings", st),
                    ("pStorageDataInputDefault", sdef), ("pGenDataInputDefault", gdef),
                    ("pAvailabilityDefault", adef)):
        if t is None:
            return ["%s missing from the final tables" % name]
    G = gen.set_index("g")
    S = sto.set_index("g")
    acol = av.columns[0]
    A = {r[acol]: r for _, r in av.iterrows()}
    T = tj.set_index(tj.columns[0])
    gd = {(r[gdef.columns[0]], r["tech"], r["f"]): r for _, r in gdef.iterrows()}
    ad = {(r[adef.columns[0]], r["tech"], r[adef.columns[2]]): r for _, r in adef.iterrows()}
    sd = {(r["z"], r["tech"], r["f"]): r for _, r in sdef.iterrows()}

    def eff_gen(g, col):
        r = G.loc[g]
        if col in G.columns and r[col] != "":
            return num(r[col]), True
        d = gd.get((r["z"], r["tech"], r["f"]))
        return (num(d[col]) if d is not None and col in d.index else None), False

    def eff_av(g):
        if g not in G.index and g not in S.index:
            return None
        r = G.loc[g] if g in G.index else S.loc[g]
        if g in A:
            row = A[g]
            vals = [num(row[q]) for q in Q]
            if all(v is not None for v in vals):
                return vals
        d = ad.get((r["z"], r["tech"], r["f"]))
        return [num(d[q]) for q in Q] if d is not None else None

    def eff_sto(g, col):
        r = S.loc[g]
        if col in S.columns and r[col] != "":
            return num(r[col])
        d = sd.get((r["z"], r["tech"], r["f"]))
        return num(d[col]) if d is not None and col in d.index and d[col] != "" else None

    def close(a, b, tol=1e-6):
        return a is not None and b is not None and abs(a - b) <= tol

    def same(g, values):
        a = eff_av(g)
        return a is not None and all(close(x, y) for x, y in zip(a, values))

    def lo(g):
        a = eff_av(g)
        return min(a) if a else -1.0

    def hi(g):
        a = eff_av(g)
        return max(a) if a else -1.0

    # settings (storage row and interconnection row)
    sv = {r[st.columns[1]]: r[st.columns[2]] for _, r in st.iterrows()}
    bad = {k: sv.get(k) for k, v in SETTINGS.items() if num(sv.get(k)) != num(v)}
    need(not bad, "pSettings: " + ", ".join("%s %s" % kv for kv in SETTINGS.items()), "pSettings values %s" % bad)

    # storage rows
    plan = battery_plan()
    bats = [g for g in S.index if is_tr(S.at[g, "z"]) and S.at[g, "tech"] == "Storage" and S.at[g, "f"] == "Battery"]
    need(sorted(bats) == sorted(p["name"] for p in plan.values()),
         "Turkish battery rows: one per zone, %d rows (%s)" % (len(bats), ", ".join(bats)),
         "Turkish battery rows %s" % bats)
    probs = []
    for z, p in plan.items():
        g = p["name"]
        if g not in S.index:
            continue
        cap, mwh = num(S.at[g, "Capacity"]), num(S.at[g, "CapacityMWh"])
        if not (cap and mwh and mwh >= cap and close(mwh, cap * BAT_HOURS_CAP)):
            probs.append("%s CapacityMWh %s for Capacity %s" % (g, mwh, cap))
        if eff_sto(g, "StorageDuration") is not None:
            probs.append("%s StorageDuration not empty" % g)
        for col, want in (("Capex", BAT_CAPEX_MW), ("CapexMWh", BAT_CAPEX_MWH), ("FOMperMW", BAT_FOM_MW),
                          ("Life", BAT_LIFE), ("Efficiency", BAT_EFF), ("BuildLimitperYear", p["limit"])):
            if not close(num(S.at[g, col]), want):
                probs.append("%s %s %s (want %s)" % (g, col, S.at[g, col], fmt(want)))
        if S.at[g, "VOM"] != "0":
            probs.append("%s VOM %r not an explicit 0" % (g, S.at[g, "VOM"]))
        if not close(eff_sto(g, "FixedOMMWh"), BAT_FOM_MWH):
            probs.append("%s FixedOMMWh %s after defaults" % (g, eff_sto(g, "FixedOMMWh")))
        if g not in T.index:
            probs.append("%s has no trajectory row" % g)
        else:
            for y, v in BAT_PATH.items():
                if str(y) in T.columns and not close(num(T.at[g, str(y)]), v):
                    probs.append("%s trajectory %d %s" % (g, y, T.at[g, str(y)]))
        if eff_av(g) is None:
            probs.append("%s has no availability" % g)
    need(not probs, "Turkish batteries: CapacityMWh = 8 x Capacity = %s MWh (cap above the power), StorageDuration "
         "empty, Capex 0.15, CapexMWh 97, FOMperMW 6,000 + FixedOMMWh 3,880 after defaults, Life 15, Efficiency "
         "0.85, VOM explicit 0, limits %s MW a year, trajectory 1 / 0.875 / 0.76 / 0.69 / 0.55 in 2025 / 2030 / "
         "2035 / 2040 / 2050" % (fmt(100000 * BAT_HOURS_CAP), "+".join(fmt(p["limit"]) for p in plan.values())),
         "batteries: %s" % probs[:8])
    probs = []
    for g in phs_rows():
        if g not in S.index:
            probs.append("%s missing" % g)
            continue
        cap, mwh = num(S.at[g, "Capacity"]), num(S.at[g, "CapacityMWh"])
        if not close(mwh, PHS_HOURS * cap) or not close(eff_sto(g, "StorageDuration"), PHS_HOURS):
            probs.append("%s MWh %s, duration %s" % (g, mwh, eff_sto(g, "StorageDuration")))
        for col, want in (("Capex", PHS_CAPEX), ("Efficiency", PHS_EFF), ("Life", PHS_LIFE)):
            if not close(num(S.at[g, col]), want):
                probs.append("%s %s %s" % (g, col, S.at[g, col]))
        if g in T.index and any(not close(num(T.at[g, c]), 1.0) for c in T.columns if num(c) is not None):
            probs.append("%s trajectory not flat" % g)
    need(not probs, "Turkish pumped storage (%d rows): 8 h fixed (StorageDuration 8 after defaults, CapacityMWh = "
         "8 x Capacity), Capex 2.125, Efficiency 0.8, Life 50, trajectory 1 in every year" % len(phs_rows()),
         "pumped storage: %s" % probs[:8])
    cc = [c for c in sto.columns if c == "CapacityCredit"]
    need(not cc or (sto[cc[0]] == "").all(), "no per-unit CapacityCredit in the storage table (one approach only)",
         "CapacityCredit column filled in the storage table")

    # names this block relies on must still be there
    named = list(AKKUYU_STYR) + NUC_ROWS + list(GEO_ROWS) + list(MUSTRUN) + [g for v in AFSIN.values() for g in v[0]]
    missing = sorted({g for g in named if g not in G.index})
    need(not missing, "named rows present (%d)" % len(set(named)), "rows missing from pGenDataInput: %s" % missing)
    if missing:
        return fails

    # nuclear
    probs = ["%s StYr %s" % (g, G.at[g, "StYr"]) for g, y in AKKUYU_STYR.items() if num(G.at[g, "StYr"]) != y]
    probs += ["%s Capex %s" % (g, G.at[g, "Capex"]) for g in NUC_ROWS if not close(num(G.at[g, "Capex"]), NUC_CAPEX)]
    smr = [g for g in G.index if g.startswith("SMR_") and is_tr(G.at[g, "z"])]
    probs += ["%s Capex %s" % (g, G.at[g, "Capex"]) for g in smr if not close(num(G.at[g, "Capex"]), 8.0)]
    need(not probs, "nuclear: AKKUYU_1 StYr 2028, AKKUYU_2 to 4 StYr 2030; Capex 5.2 on %d rows (Akkuyu, Sinop, "
         "Thrace); %d SMR rows at 8" % (len(NUC_ROWS), len(smr)), "nuclear: %s" % probs)

    # geothermal CO2
    geo = [g for g in G.index if is_tr(G.at[g, "z"]) and G.at[g, "f"] == "Geothermal"]
    other = [g for g in G.index if not is_tr(G.at[g, "z"]) and G.at[g, "f"] == "Geothermal"]
    need(geo and all(G.at[g, "HeatRate"] == "1" for g in geo)
         and all(num(G.at[g, "HeatRate"]) != 1 for g in other),
         "geothermal: HeatRate 1 on the %d Turkish rows; %d rows outside Turkiye not at 1 (%s)"
         % (len(geo), len(other), ", ".join("%s %r" % (g, G.at[g, "HeatRate"]) for g in other)),
         "geothermal heat rates: %s" % [(g, G.at[g, "HeatRate"]) for g in geo + other])

    # biomass
    bio = [g for g in G.index if is_tr(G.at[g, "z"]) and G.at[g, "f"] == "Biomass"]
    run = [g for g in bio if G.at[g, "Status"] in ("1", "2")]
    cand = [g for g in bio if G.at[g, "Status"] == "3"]
    need(run and all(G.at[g, "HeatRate"] == "0" and eff_gen(g, "HeatRate") == (0.0, True) for g in run)
         and all((eff_gen(g, "HeatRate")[0] or 0) > 0 for g in cand),
         "biomass: explicit HeatRate 0 on the %d existing and committed Turkish rows (default would be 12.5), "
         "%d candidates keep a heat rate (%s) and the 5 $/MMBtu fuel"
         % (len(run), len(cand), "/".join(sorted({G.at[g, "HeatRate"] for g in cand}))),
         "biomass heat rates: %s" % [(g, G.at[g, "HeatRate"]) for g in bio][:10])
    nat = biomass_national()
    east = [g for g in bio if G.at[g, "z"] == "EastAna"]
    # From step 4, block b4 multiplies every Turkish biomass availability by its 2025 calibration factor
    k_bio = getattr(ctx, "b4_bio_k", {}).get("Turkiye", 1.0)
    want = [num(fmt(x)) if k_bio == 1.0 else num(fmt(min(1.0, num(fmt(x)) * k_bio))) for x in nat]
    need(east and all(same(g, want) for g in east) and 0.45 < sum(nat) / 4 < 0.55,
         "biomass: EastAna rows (%d) at the national value %s (mean %.3f)%s"
         % (len(east), " / ".join(fmt(x) for x in nat), sum(nat) / 4,
            "" if k_bio == 1.0 else ", times the 2025 calibration factor %.4f of block b4" % k_bio),
         "EastAna biomass availability %s" % [(g, eff_av(g)) for g in east])

    # imported coal
    row = fp[(fp[fp.columns[0]] == "Turkiye") & (fp[fp.columns[1]] == "ImportedCoal")]
    vals = [num(x) for x in row.iloc[0, 2:]] if len(row) == 1 else []
    need(vals and all(close(v, COAL_PRICE) for v in vals),
         "imported coal: Turkiye ImportedCoal 3.9 $/MMBtu in all %d year columns" % len(vals),
         "Turkiye ImportedCoal prices %s" % vals[:5])

    # 2025 fleet
    mw, info = fleet_2025()
    probs = []
    for name, tmpl, z, t, v in fleet_rows():
        if name not in G.index:
            probs.append("%s missing" % name)
            continue
        r = G.loc[name]
        if r["Status"] != "1" or r["StYr"] != "2025" or not close(num(r["Capacity"]), v, 1e-3) or r["tech"] != t:
            probs.append("%s %s %s %s" % (name, r["Status"], r["StYr"], r["Capacity"]))
        if eff_av(name) is None:
            probs.append("%s has no availability" % name)
    prof = final.get("pVREProfile")
    if prof is not None:
        keys = set(zip(prof[prof.columns[0]], prof[prof.columns[1]]))
        probs += ["%s %s without a profile" % (z, t) for _, _, z, t, _ in fleet_rows() if (z, t) not in keys]
    tot = {}
    for t in FLEET_2025:
        tot[t] = sum(cap_of(G.at[g, "Capacity"]) for g in G.index if is_tr(G.at[g, "z"]) and G.at[g, "tech"] == t
                     and (G.at[g, "Status"] == "1" or (G.at[g, "Status"] == "2" and num(G.at[g, "StYr"]) <= 2025)))
        if not close(tot[t], FLEET_2025[t], 0.01):
            probs.append("%s 2025 total %.3f" % (t, tot[t]))
    need(not probs, "2025 fleet: %d solar rows %s MW and %d wind rows %s MW (Status 1, StYr 2025, profile and "
         "availability present); Turkish fleet in 2025 now solar %s MW, wind %s MW (Ministry 25,109 and 14,774)"
         % (len(mw["PV"]), fmt(round(sum(mw["PV"].values()), 3)), len(mw["OnshoreWind"]),
            fmt(round(sum(mw["OnshoreWind"].values()), 3)), fmt(round(tot["PV"], 3)),
            fmt(round(tot["OnshoreWind"], 3))), "2025 fleet: %s" % probs[:8])

    # clean-up and removals, every table of the column
    empty, idle, bess = removed_sets()
    # rows of this block without a capacity would be an error; a row set to 0 by a later block is its own choice
    # (block b5 closes NorthWest onshore wind with a zero capacity, line 5a)
    ours = set(empty) | {f[0] for f in fleet_rows()}
    left = [g for g in G.index if is_tr(G.at[g, "z"]) and cap_of(G.at[g, "Capacity"]) == 0]
    bad_left = [g for g in left if g in ours]
    hits = []
    gone = set(empty) | set(idle) | set(bess)
    for p, t in final.items():
        if isinstance(t, pd.DataFrame) and len(t):
            m = t.isin(gone)
            if m.values.any():
                hits.append("%s: %s" % (p, sorted(set(t.values[m.values]))[:5]))
    need(not bad_left and not hits and len(empty) == 170,
         "clean-up: %d Turkish rows without a capacity removed (%d solar and wind, %d hydro); the removed names "
         "(%d with the idle gas and old battery rows) found in none of the %d tables; Turkish rows at zero "
         "capacity set by other blocks: %s" % (len(empty), sum(1 for g in empty if not g.startswith(
             ("ROR_", "Hydro_"))), sum(1 for g in empty if g.startswith(("ROR_", "Hydro_"))), len(gone), len(final),
             ", ".join(g for g in left if g not in ours) or "none"),
         "clean-up: Turkish rows without capacity left %s; removed names still in %s" % (bad_left[:5], hits))

    # gas
    keep, idle, idle_mw = gas_proposal()
    probs = ["%s %s" % (g, eff_av(g)) for g, v in keep.items() if not same(g, v)]
    trg = [g for g in G.index if is_tr(G.at[g, "z"]) and G.at[g, "f"] == "Gas"]
    low = [g for g in trg if lo(g) < 0.8 - 1e-9]
    need(trg and not probs and not low and abs(idle_mw - 1127) < 1,
         "gas: %d Turkish gas rows at the V1 values (min %.2f, max %.2f), %d idle rows (%s MW) removed"
         % (len(trg), min([lo(g) for g in trg] or [0]), max([hi(g) for g in trg] or [0]), len(idle),
            fmt(round(idle_mw, 1))), "gas availability: %s; below 0.8: %s" % (probs[:5], low[:5]))

    # geothermal availability
    cf = read_table(BLACKSEA / GEO_CF_FILE)
    sub = cf[cf[cf.columns[0]].isin(["2023", "2024", "2025"])]
    obs = [sum(num(x) for x in sub[c]) / len(sub) for c in cf.columns[1:5]]
    mr = [eff_gen(g, "MinGenShareAllHours")[0] for g in GEO_ROWS]
    need(all(same(g, GEO_AV) for g in GEO_ROWS)
         and all(abs(a - b) < 0.0005 for a, b in zip(obs, GEO_AV)) and all(m < min(GEO_AV) for m in mr),
         "geothermal: %s at %s (source mean 2023 to 2025: %s); must-run %s below the lowest quarter %.3f"
         % (" and ".join(GEO_ROWS), " / ".join("%.3f" % x for x in GEO_AV), " / ".join("%.4f" % x for x in obs),
            " and ".join(fmt(m) for m in mr), min(GEO_AV)),
         "geothermal availability %s, source %s, must-run %s" % ([eff_av(g) for g in GEO_ROWS], obs, mr))

    # spinning reserve
    hyd = [g for g in G.index if is_tr(G.at[g, "z"]) and G.at[g, "tech"] == "ReservoirHydro"]
    ocg = [g for g in G.index if is_tr(G.at[g, "z"]) and G.at[g, "tech"] == "OCGT"]
    need(all(close(num(G.at[g, "ResLimShare"]), RES_HYDRO) for g in hyd)
         and all(close(num(G.at[g, "ResLimShare"]), RES_OCGT) for g in ocg),
         "spinning reserve: ResLimShare 0.45 on %d Turkish reservoir hydro rows, 0.2 on %d Turkish OCGT rows"
         % (len(hyd), len(ocg)), "ResLimShare %s" % [(g, G.at[g, "ResLimShare"]) for g in hyd + ocg
                                                    if num(G.at[g, "ResLimShare"]) not in (RES_HYDRO, RES_OCGT)][:8])

    # coal
    coal, raw = coal_proposal()
    probs = ["%s %s" % (g, eff_av(g)) for g, v in coal.items() if g in G.index and not same(g, v)]
    src_cap = {r["g"]: cap_of(r["Capacity"]) for _, r in src_gen().iterrows()}
    energy = {}
    for key, (rows, old, new, spec) in AFSIN.items():
        cap_new = sum(num(G.at[g, "Capacity"]) for g in rows)
        if not close(cap_new, new, 1e-3) or not close(sum(src_cap[g] for g in rows), old, 1e-6):
            probs.append("Afsin %s capacity %s (source %s)" % (key, cap_new, sum(src_cap[g] for g in rows)))
        if tuple(coal[rows[0]]) != spec:
            probs.append("Afsin %s ceilings %s against the rerun table %s" % (key, coal[rows[0]], spec))
        # mean available MW over the year, before (full capacity, observed factor) and after (derated, ceiling)
        energy[key] = (sum(src_cap[g] * sum(raw[g]) / 4 for g in rows),
                       sum(num(G.at[g, "Capacity"]) * sum(coal[g]) / 4 for g in rows))
        if abs(energy[key][1] / energy[key][0] - 1) > 0.005:
            probs.append("Afsin %s energy changes: %.1f to %.1f MW on average" % (key, energy[key][0], energy[key][1]))
    for g, v in MUSTRUN.items():
        val, explicit = eff_gen(g, "MinGenShareAllHours")
        if not explicit or not close(val, v):
            probs.append("%s must-run %r" % (g, G.at[g, "MinGenShareAllHours"]))
    if "CENAL_3" in A or "AFSIN_ELBISTAN_CD" not in A or \
            [num(A["AFSIN_ELBISTAN_CD"][q]) for q in Q] != [0.5, 0.45, 0.5, 0.5]:
        probs.append("coal candidates changed")
    trc = [r["g"] for _, r in src_gen().iterrows() if is_tr(r["z"]) and r["f"] in ("DomesticCoal", "ImportedCoal")
           and r["Status"] == "1"]
    probs += ["%s not in the coal file" % g for g in trc if g not in coal]
    probs += ["%s missing from the generator table" % g for g in coal if g not in G.index]
    need(not probs,
         "coal: %d existing Turkish rows at their file values; Afsin A %s MW at %s, Afsin B %s MW at %s (mean "
         "available MW %.1f and %.1f before, %.1f and %.1f after: energy unchanged); must-run TUNCBILEK_A, B1, B2 "
         "0.2 and CUMRA_TERMIK_KONYA explicit 0; CENAL_3 and AFSIN_ELBISTAN_CD unchanged"
         % (len(trc), fmt(round(sum(num(G.at[g, "Capacity"]) for g in AFSIN["A"][0]), 3)),
            " / ".join(fmt(x) for x in AFSIN["A"][3]), fmt(round(sum(num(G.at[g, "Capacity"]) for g in AFSIN["B"][0]), 3)),
            " / ".join(fmt(x) for x in AFSIN["B"][3]), energy["A"][0], energy["B"][0], energy["A"][1], energy["B"][1]),
         "coal: %s (rows %d against %d)" % (probs[:8], len(trc), len(coal)))

    # must-run against the lowest quarterly availability, every generator of the column
    over, n = [], 0
    for g in G.index:
        m, _ = eff_gen(g, "MinGenShareAllHours")
        if not m:
            continue
        a = eff_av(g)
        n += 1
        if a is None or m > min(a) + 1e-9:
            over.append("%s must-run %s, lowest availability %s" % (g, fmt(m), None if a is None else fmt(min(a))))
    tight = min(((min(eff_av(g)) - eff_gen(g, "MinGenShareAllHours")[0], g) for g in G.index
                 if eff_gen(g, "MinGenShareAllHours")[0] and eff_av(g)), default=(None, None))
    need(not over, "must-run: %d rows with a minimum output, none above its lowest quarterly availability "
         "(tightest %s, slack %.3f)" % (n, tight[1], tight[0] if tight[0] is not None else 0),
         "must-run above availability (infeasible): %s" % over[:8])
    return fails
