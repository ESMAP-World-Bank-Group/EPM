"""Bridge step 2: technology costs, carbon content and the cost of committed and forced assets.

Rows of the rerun table (table 2, 24 December 2026) implemented here:
  "Technology costs, needed (cost review)"      OCGT, offshore wind, onshore wind, batteries outside Turkiye (B1)
  "Technology costs, coherence (cost review)"   flat paths for thermal, hydro, nuclear, geothermal and biomass; CCGT;
                                                Turkish hydro and geothermal O&M; Turkish geothermal capex; Paks 5 and 6
  "Carbon content on the gross basis"           Black Sea carbon content file, Romanian, Bulgarian and Hungarian
                                                fuel prices rebuilt on it
  "Costs of committed and forced assets"        DIRECT and CTN cost rows, Chaira units 1, 3 and 4, GEC hub links in
                                                FreeExp as candidates, hub pairs out of the Base family limit files
  "Spinning reserve cost at 0"                  ReserveCost 0 for every generator and storage unit (MB, 25 December
                                                2026), applied by finalize so that the rows of later blocks carry it
  "2025 gas price of Romania, Bulgaria and      gas commodity of 2025 at the observed 36 EUR/MWh (11.42 USD per gross
   Hungary"                                     MMBtu) instead of 9.81, Gas and GasCCS rows, 2026 onwards unchanged

Rules applied (source: deck_generators/8611614f/coherence/costs_review_v65.html and the rerun table):
  * New plant values go to the candidates (Status 3) of the technology, written in every candidate cell, and to the
    defaults of pGenDataInputDefault for OCGT and CCGT on gas, onshore and offshore wind, so that a row added later
    without its own values gets them too. Existing plants keep theirs: an existing row that took an operating cell
    (heat rate, fixed or variable O&M) from a default that changes gets the old default written in that cell.
    Committed rows keep their own values.
  * Exceptions stated in the table: the fixed O&M of Turkish hydro (2 % of the Turkish capex) and of Turkish
    geothermal (110 $/kW-yr) apply to the whole Turkish fleet (the expected effect, about +1.3 bn$ a year in every run,
    is the existing fleet: 23.9 GW of reservoirs, 8.3 GW of run of river, 1.7 GW of geothermal); Paks 5 and 6 and
    the Chaira units are committed rows named by the table.
  * Batteries outside Turkiye: the committed rows without own values (Romania_Battery_2026 and _2028) get the B1
    values with the candidates, since the new default path applies to them; existing batteries are left as they are.
    The fixed O&M per MWh needs the FixedOMMWh column of the storage table (EPM header, base.gms line 647): added.
  * Capex paths: one path per technology for every row of the trajectory tables (custom rows and the defaults by zone,
    technology and fuel), whatever the status; Turkish storage rows are left to block b3; CCS and hydrogen rows keep
    their paths; a row already flat (all 1, or all 0 meaning no trajectory) is kept as it is.
  * Spinning reserve cost: ReserveCost written 0 on every row of the generator and storage tables and of the generator
    defaults, after all blocks (finalize). The 0 is written, not left empty: an empty cell takes its default, 5 $/MWh
    in most defaults. The storage defaults are block b3's file; no storage row is left empty, so they do not act.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from v66.api import DATA, EPM, fmt, num, read_table

STEP = 2
ROWS = ["Technology costs, needed (cost review)",
        "Technology costs, coherence (cost review)",
        "Carbon content on the gross basis",
        "Costs of committed and forced assets",
        "Spinning reserve cost at 0",
        "2025 gas price of Romania, Bulgaria and Hungary"]
R_NEED, R_COH, R_CO2, R_ASSET, R_RES, R_GAS25 = ROWS
RESERVE_TABLES = ("pGenDataInput", "pStorageDataInput", "pGenDataInputDefault")

REVIEW = "cost review of 24 December 2026 (deck_generators/8611614f/coherence/costs_review_v65.html)"
ZCMAP_ALL = "zcmap_robg_geco_v6.csv"      # every zone of the six columns: the GECO map adds GEC_AZ and GEC_GE
EU = ("Romania", "Bulgaria", "Hungary")
OPERATING = ("HeatRate", "FOMperMW", "VOM")  # cells that matter for a plant in service

# ---- Technology levels (Capex in M$/MW, HeatRate in MMBtu/MWh gross, FOMperMW in $/MW-yr, VOM in $/MWh)
OCGT = {"Capex": 0.8, "HeatRate": 9.5, "FOMperMW": 20000, "VOM": 4}
CCGT = {"Capex": 1.0, "HeatRate": 6.3, "FOMperMW": 30000, "VOM": 2}
ONSHORE_CAPEX = {"EU": 1.65, "other": 1.3}
ONSHORE_FOM = 30000
OFFSHORE = {"Capex": 3.5, "FOMperMW": 50000}
BAT_POWER, BAT_ENERGY, BAT_FOM_SHARE = 0.15, 87.0, 0.04      # M$/MW, $/kWh, share of capex a year
BATTERY = {"Capex": BAT_POWER, "CapexMWh": BAT_ENERGY,
           "FOMperMW": BAT_FOM_SHARE * BAT_POWER * 1e6,         # 6,000 $/MW-yr
           "FixedOMMWh": BAT_FOM_SHARE * BAT_ENERGY * 1e3,      # 3,480 $/MWh-yr
           "Life": 15, "Efficiency": 0.85}
BATTERY_GEN = ("Capex", "FOMperMW", "Life")                   # the battery cells that also exist in pGenDataInput
TR_HYDRO_CAPEX = {"ReservoirHydro": 2.125, "ROR": 2.925}       # Turkish capex of the technology, M$/MW
TR_HYDRO_FOM = {k: 0.02 * v * 1e6 for k, v in TR_HYDRO_CAPEX.items()}   # 42,500 and 58,500 $/MW-yr
TR_GEO_CAPEX, TR_GEO_FOM = 3.75, 110000
PAKS, PAKS_LIFE = ("Hungary_Paks_5", "Hungary_Paks_6"), 60
CERNAVODA = ("Cernavoda-1_refurbished", "Cernavoda-3", "Cernavoda-4")
CHAIRA = ("Bulgaria_Chaira_U1", "Bulgaria_Chaira_U3", "Bulgaria_Chaira_U4")
CHAIRA_VALUES = {"Capex": 0.29, "Life": 50}
# Candidates with a sourced project cost keep it instead of the value of their technology (MB, 24 December 2026:
# "local value where sourced"): the floating offshore of Romania (deep water, dearer than the fixed-bottom basis of
# the 3,500), Blackstone 1 and 2 (their 3.0 kept them out in v6.5; the validated wind path sets the Romanian pace)
# and Mintia phase 2 (Romanian project cost)
KEEP_PROJECT = {"Generic Offshore Wind Floating": ("Capex", "FOMperMW"), "Blackstone": ("Capex", "FOMperMW"),
                "Blackstone 2": ("Capex", "FOMperMW"), "Mintia CCGT phase 2": ("Capex",)}

# ---- Capex paths relative to 2025, linear between the points, flat outside them
PATHS = {"DEA": ((2025, 1.0), (2030, 0.86), (2040, 0.77)),
         "CCDR": ((2025, 1.0), (2030, 0.963), (2040, 0.934)),
         "NREL": ((2025, 1.0), (2030, 0.875), (2035, 0.76), (2040, 0.69), (2050, 0.55)),
         "FLAT": ((2025, 1.0),)}
PATH_TEXT = {"DEA": "Danish Energy Agency path (0.86 in 2030, 0.77 in 2040 relative to 2025)",
             "CCDR": "CCDR path rebased to 2025 (0.963 in 2030, 0.934 in 2040), confirmed by DEA",
             "NREL": "NREL 2025 mid path rebased to 2025 (0.875 in 2030, 0.76 in 2035, 0.69 in 2040, 0.55 in 2050)",
             "FLAT": "flat real path (1 in every year)"}
FLAT_TECH = ("CCGT", "OCGT", "ICE", "ST", "BiomassPlant", "Nuclear", "ReservoirHydro", "ROR")
NO_PATH_FUELS = ("GasCCS", "Hydrogen")                       # CCS and hydrogen rows keep their paths

# ---- Carbon content (t CO2 per MMBtu): gross basis
CARBON_SHARED = EPM / "epm" / "resources" / "pFuelCarbonContent.csv"
CARBON_FILE = "supply/pFuelCarbonContent_v66.csv"
GROSS = {"Gas": 0.90, "LNG": 0.90, "Coal": 0.95, "DomesticCoal": 0.95, "ImportedCoal": 0.95,
         "HFO": 0.95, "LFO": 0.95, "Diesel": 0.95}
GEOTHERMAL_CO2 = 0.2
CCS_FUEL, CCS_SHARE = "GasCCS", 0.10      # GasCCS pays the CO2 of 10 % of the gas burnt (build_robg_v6.py)
CO2_TRACE = EPM / "pre-analysis" / "output_prices" / "robg_v6" / "edit2_gas_co2_paths.csv"
FUEL_LINES = "supply/pFuelPrice_robg_v6_lines.csv"
FUEL_DECIMALS = 4
SPLIT_TOL = 0.0006        # USD/MMBtu: rounding of the model file (4 decimals) and of the v5 split of 2024 and 2025
# 2025 gas price of Romania, Bulgaria and Hungary (MB, 25 December 2026): the observed 2025 European price, 36 EUR/MWh
# (European Commission, quarterly report on European gas markets: average wholesale price of 2025), at the EUR/USD
# rate of every euro price of the model (1.0824, eur_usd 2024 of pre-analysis/config/price_deflators.csv), per gross
# MMBtu as the TYNDP path; it replaces the 9.81 of the IEA WEO 2025 STEPS series in 2025 only
GAS_2025_EUR_MWH, GAS_EUR_USD, MMBTU_PER_MWH = 36.0, 1.0824, 3.412142
GAS_2025 = GAS_2025_EUR_MWH * GAS_EUR_USD / MMBTU_PER_MWH          # 11.4196 USD per gross MMBtu
GAS_FUELS = ("Gas", "GasCCS")

# ---- Transmission (M$ per line, MW per line)
DIRECT = {"From": "CenterAna", "To": "Trakia", "EarliestEntry": 2032, "MaximumNumOfLines": 1,
          "CapacityPerLine": 0, "CostPerLine": 3100, "Life": 30, "Status": 2}
CTN = {"From": "Georgia", "To": "Armenia", "EarliestEntry": 2030, "MaximumNumOfLines": 1,
       "CapacityPerLine": 0, "CostPerLine": 590, "Life": 30, "Status": 2}
GEC_CABLE = ("GEC_GE", "Romania")
GEC_CABLE_OLD, GEC_CABLE_NEW = 4400.0, 3450.0
HUB_LINKS = (("AzerbaijanMain", "GEC_AZ", 436.5, 25.0),
             ("GEC_AZ", "GEC_GE", 1261.0, 900.0),
             ("GEC_GE", "Georgia", 485.0, 25.0))
HUB_PAIRS = {frozenset(h[:2]) for h in HUB_LINKS}
BASE_LIMIT_FAMILY = "pTransferLimit_robg_base"


# =====================================================================================================================
# Shared readers and helpers
# =====================================================================================================================
@lru_cache(maxsize=None)
def zone_group():
    """Zone to group: TR, EU or other (the Caucasus and the hub zones), from the map of every zone."""
    df = read_table(DATA / ZCMAP_ALL)
    out = {}
    for z, c in zip(df[df.columns[0]], df[df.columns[1]]):
        out[z] = "TR" if c == "Turkiye" else ("EU" if c in EU else "other")
    return out


def group(z):
    return zone_group().get(z, "other")


def twin(rel):
    """The two year twin of a five year generator or storage file, as tools/build_v66.py reads it."""
    if rel and "_s5" in rel:
        t = rel.replace("_s5", "_2y")
        if (DATA / t).is_file():
            return t
    return rel


def path_at(points, year):
    if year <= points[0][0]:
        return points[0][1]
    for (y0, v0), (y1, v1) in zip(points, points[1:]):
        if year <= y1:
            return v0 + (v1 - v0) * (year - y0) / (y1 - y0)
    return points[-1][1]


def path_key(z, tech, f):
    """Capex path of a (zone, technology, fuel), or None when this block leaves the row alone."""
    if tech == "OffshoreWind":
        return "DEA"
    if tech == "OnshoreWind":
        return "CCDR"
    if tech == "Storage":
        return "NREL" if (f == "Battery" and group(z) != "TR") else None
    if f in NO_PATH_FUELS:
        return None
    if tech in FLAT_TECH:
        return "FLAT"
    return None


def years_of(df):
    return [c for c in df.columns if str(c).isdigit()]


def same_value(text, value):
    v = num(text)
    return v is not None and abs(v - value) < 1e-9


def put(df, i, col, value, counter=None, key=None):
    """Write a number in a cell unless the cell already holds it; count the change."""
    if same_value(df.at[i, col], value):
        return False
    df.at[i, col] = fmt(round(value, 6))
    if counter is not None:
        counter[key] = counter.get(key, 0) + 1
    return True


def gen_targets(z, tech, f, status):
    """New plant cells of a generator row (pGenDataInput), or {} when the row is not a target."""
    g = group(z)
    if status == "3":
        if tech == "OCGT" and f == "Gas":
            return dict(OCGT)
        if tech == "CCGT" and f == "Gas":
            return dict(CCGT)
        if tech == "OnshoreWind":
            return {"Capex": ONSHORE_CAPEX["EU" if g == "EU" else "other"], "FOMperMW": ONSHORE_FOM}
        if tech == "OffshoreWind":
            return dict(OFFSHORE)
    if tech == "Storage" and f == "Battery" and g != "TR" and status in ("2", "3"):
        return {k: BATTERY[k] for k in BATTERY_GEN}
    return {}


def default_targets(z, tech, f):
    """New values of a row of pGenDataInputDefault, or {}."""
    if tech == "OCGT" and f == "Gas":
        return dict(OCGT)
    if tech == "CCGT" and f == "Gas":
        return dict(CCGT)
    if tech == "OnshoreWind":
        return {"Capex": ONSHORE_CAPEX["EU" if group(z) == "EU" else "other"], "FOMperMW": ONSHORE_FOM}
    if tech == "OffshoreWind":
        return dict(OFFSHORE)
    return {}


def row_of_tech(tech):
    return R_COH if tech == "CCGT" else R_NEED


def ascii(text):
    """Console safe text (the builder prints the check notes on a cp1252 console)."""
    return str(text).encode("ascii", "replace").decode("ascii")


def ok(ctx, text):
    ctx.check_note(ascii(text))


@lru_cache(maxsize=None)
def carbon_tables():
    """(shared table, Black Sea table) as strings, and the two factor maps."""
    shared = read_table(CARBON_SHARED)
    new = shared.copy()
    new.attrs = dict(shared.attrs)
    fcol, vcol = new.columns[0], new.columns[1]
    for i in new.index:
        fuel = new.at[i, fcol]
        if fuel in GROSS:
            new.at[i, vcol] = fmt(round(num(shared.at[i, vcol]) * GROSS[fuel], 6))
        elif fuel == "Geothermal":
            new.at[i, vcol] = fmt(GEOTHERMAL_CO2)
    old_f = {f: num(v) or 0.0 for f, v in zip(shared[fcol], shared[vcol])}
    new_f = {f: num(v) or 0.0 for f, v in zip(new[fcol], new[vcol])}
    return shared, new, old_f, new_f


def carbon_factor(factors, fuel):
    if fuel == CCS_FUEL:
        return CCS_SHARE * factors.get("Gas", 0.0)
    return factors.get(fuel, 0.0)


@lru_cache(maxsize=None)
def co2_price():
    """TYNDP 2026 CO2 price used in the v6 fuel rows, USD per tonne by year (edit 2 of build_robg_v6.py)."""
    df = read_table(CO2_TRACE)
    return {int(y): num(v) for y, v in zip(df["year"], df["co2_usd_t_v6"])}


@lru_cache(maxsize=None)
def fuel_lines():
    """Commodity and CO2 lines of the v6 fuel rows: {(country, fuel): {"commodity": {year: v}, "co2": {...}}}."""
    df = read_table(DATA / FUEL_LINES)
    yrs = years_of(df)
    out = {}
    for _, r in df.iterrows():
        out.setdefault((r["country"], r["fuel"]), {})[r["line"]] = {int(y): num(r[y]) for y in yrs}
    return out


@lru_cache(maxsize=None)
def gen_index(gen_rel, stor_rel):
    """Generator name to (zone, technology, fuel), from the generator and storage tables of the columns."""
    out = {}
    for rel in (gen_rel, stor_rel):
        if rel and (DATA / rel).is_file():
            df = read_table(DATA / rel)
            for g, z, t, f in zip(df["g"], df["z"], df["tech"], df["f"]):
                out.setdefault(g, (z, t, f))
    return out


def files_index(ctx):
    return gen_index(twin(ctx.files.get("pGenDataInput", "")), twin(ctx.files.get("pStorageDataInput", "")))


@lru_cache(maxsize=None)
def default_cells(rel):
    """{(z, tech, f): row as dict} of a pGenDataInputDefault file."""
    df = read_table(DATA / rel)
    return {(r["z"], r["tech"], r["f"]): dict(r) for _, r in df.iterrows()}


@lru_cache(maxsize=None)
def generic_cells():
    df = read_table(EPM / "epm" / "resources" / "pGenDataInputGeneric.csv")
    return {(r["tech"], r["fuel"]): dict(r) for _, r in df.iterrows()}


def effective(row, field, defaults):
    """Value the model uses for a generator cell: own cell, else zone default, else generic default."""
    v = num(row.get(field, ""))
    if v is not None:
        return v
    d = defaults.get((row["z"], row["tech"], row["f"]))
    if d is not None and num(d.get(field, "")) is not None:
        return num(d[field])
    gd = generic_cells().get((row["tech"], row["f"]))
    return num(gd.get(field, "")) if gd else None


def note_counts(ctx, row, param, rel, counter, label):
    if counter:
        parts = ", ".join("%s %d" % (k, v) for k, v in sorted(counter.items()))
        ctx.note(row, param, rel, "%s (cells changed: %s)" % (label, parts))


# =====================================================================================================================
# Transforms
# =====================================================================================================================
def t_gen(rel, df, ctx):
    out = df.copy()
    dflt_rel = ctx.files.get("pGenDataInputDefault")
    old_defaults = default_cells(dflt_rel) if dflt_rel else {}
    cnt = {}
    pins = {}
    tr_hydro_mw, tr_geo_mw = {"ReservoirHydro": 0.0, "ROR": 0.0}, 0.0
    for i in out.index:
        g, z, tech, f, st = (out.at[i, c] for c in ("g", "z", "tech", "f", "Status"))
        cap = num(out.at[i, "Capacity"]) or 0.0
        targets = gen_targets(z, tech, f, st)
        if g in KEEP_PROJECT:
            targets = {c: v for c, v in targets.items() if c not in KEEP_PROJECT[g]}
            ctx.note(R_NEED, "pGenDataInput", rel, "%s keeps its project %s (%s), MB 24 December 2026"
                     % (g, " and ".join(KEEP_PROJECT[g]), ", ".join(out.at[i, c] for c in KEEP_PROJECT[g])))
        for col, v in targets.items():
            put(out, i, col, v, cnt, "%s %s/%s status %s %s" % (group(z), tech, f, st, col))
        # existing plants keep the operating cells they took from a default that changes
        if st == "1":
            new_dflt = default_targets(z, tech, f)
            d = old_defaults.get((z, tech, f))
            for col in OPERATING:
                if col in new_dflt and out.at[i, col] == "" and d is not None and d.get(col, "") != "":
                    if not same_value(d[col], new_dflt[col]):
                        out.at[i, col] = d[col]
                        pins.setdefault((tech, col, d[col]), []).append(g)
        if group(z) == "TR" and tech in TR_HYDRO_FOM:
            put(out, i, "FOMperMW", TR_HYDRO_FOM[tech], cnt, "TR %s FOMperMW" % tech)
            tr_hydro_mw[tech] += cap if st == "1" else 0.0
        if group(z) == "TR" and tech == "ST" and f == "Geothermal":
            put(out, i, "FOMperMW", TR_GEO_FOM, cnt, "TR geothermal FOMperMW")
            if st == "3":
                put(out, i, "Capex", TR_GEO_CAPEX, cnt, "TR geothermal candidate Capex")
            tr_geo_mw += cap if st == "1" else 0.0
        if g in PAKS:
            put(out, i, "Life", PAKS_LIFE, cnt, "Paks 5 and 6 Life")
        if g in CHAIRA:
            for col, v in CHAIRA_VALUES.items():
                put(out, i, col, v, cnt, "Chaira %s" % col)
    if not cnt and not pins:
        return None
    n = lambda pred: sum(1 for i in out.index if pred(out.loc[i]))
    ctx.note(R_NEED, "pGenDataInput", rel,
             "OCGT on gas, %d candidates (Status 3): Capex 0.8 M$/MW flat, HeatRate 9.5 MMBtu/MWh gross, FOMperMW "
             "20000 $/MW-yr, VOM 4 $/MWh (Turkiye had 0.425, 8.75, 15000, 2.5; others 0.8 with heat rate 9 to 9.9); "
             "%s: ACER CONE 2026 about 690 to 790 $/kW, NEA 2025 1,003 $/kW for Bulgaria, F class about 40 %% net"
             % (n(lambda r: r["tech"] == "OCGT" and r["f"] == "Gas" and r["Status"] == "3"), REVIEW))
    ctx.note(R_NEED, "pGenDataInput", rel,
             "Offshore wind, %d candidates: Capex 3.5 M$/MW in every country, FOMperMW 50000 (Turkiye had 2.75 to "
             "3.025, Romania 3 fixed and 5 floating, Azerbaijan and the GEC hub 3 by default, O&M 60000 to 70000); %s: "
             "IRENA Europe 4,179 $/kW, DEA about 3,750, World Bank Romania roadmap about 3,500"
             % (n(lambda r: r["tech"] == "OffshoreWind" and r["Status"] == "3"), REVIEW))
    ctx.note(R_NEED, "pGenDataInput", rel,
             "Onshore wind, %d candidates: Capex 1.65 M$/MW in Romania, Bulgaria and Hungary (%d rows, from 1.3, "
             "1.36 and 3.0), 1.3 in Turkiye, Georgia, Armenia, Azerbaijan and the GEC hubs; FOMperMW 30000 everywhere "
             "(from 15000 in Turkiye, 30000 to 60000 elsewhere); %s: IRENA 2025 Europe 1,725 $/kW, DEA about 1,600, "
             "Turkiye 1,345" % (n(lambda r: r["tech"] == "OnshoreWind" and r["Status"] == "3"),
                                n(lambda r: r["tech"] == "OnshoreWind" and r["Status"] == "3" and group(r["z"]) == "EU"),
                                REVIEW))
    ctx.note(R_NEED, "pGenDataInput", rel,
             "Batteries outside Turkiye, %d rows of the generator table (candidates and committed rows without own "
             "values): Capex 0.15 M$/MW, FOMperMW 6000 (4 %% of the power capex a year), Life 15, the values of the "
             "storage table (B1, NREL 2025)"
             % n(lambda r: r["tech"] == "Storage" and r["f"] == "Battery" and group(r["z"]) != "TR"
                 and r["Status"] in ("2", "3")))
    ctx.note(R_COH, "pGenDataInput", rel,
             "CCGT on gas, %d candidates: Capex 1.0 M$/MW flat (IEA WEO 2025, EU), HeatRate 6.3 gross (60 to 62 %% "
             "net for new units), FOMperMW 30000, VOM 2 (Turkiye had 0.78, 5.88, 20000, 1; Mintia CCGT phase 2 had "
             "0.64); %s" % (n(lambda r: r["tech"] == "CCGT" and r["f"] == "Gas" and r["Status"] == "3"), REVIEW))
    ctx.note(R_COH, "pGenDataInput", rel,
             "Turkish hydro, every row (existing, committed, candidate): FOMperMW 2 %% of the Turkish capex, reservoir "
             "2 %% x 2.125 M$/MW = %s $/MW-yr, run of river 2 %% x 2.925 = %s (from 10000; IRENA 2 to 3 %% of capex); "
             "existing fleet %.0f MW of reservoirs and %.0f MW of run of river, so about +%.2f bn$ a year"
             % (fmt(TR_HYDRO_FOM["ReservoirHydro"]), fmt(TR_HYDRO_FOM["ROR"]), tr_hydro_mw["ReservoirHydro"],
                tr_hydro_mw["ROR"], (tr_hydro_mw["ReservoirHydro"] * (TR_HYDRO_FOM["ReservoirHydro"] - 10000)
                                     + tr_hydro_mw["ROR"] * (TR_HYDRO_FOM["ROR"] - 10000)) / 1e9))
    ctx.note(R_COH, "pGenDataInput", rel,
             "Turkish geothermal: FOMperMW 110000 on every row (from 40000; IRENA 128 $/kW-yr), existing fleet %.0f MW "
             "so about +%.2f bn$ a year; Capex 3.75 M$/MW flat on the %d candidates (from 2.3; Kizildere III about "
             "3,860 $/kW, IICEC 3,750); the committed rows keep 2.3"
             % (tr_geo_mw, tr_geo_mw * (TR_GEO_FOM - 40000) / 1e9,
                n(lambda r: group(r["z"]) == "TR" and r["tech"] == "ST" and r["f"] == "Geothermal"
                  and r["Status"] == "3")))
    ctx.note(R_COH, "pGenDataInput", rel, "Hungary_Paks_5 and Hungary_Paks_6: Life from 30 to 60 (VVER 1200 design "
             "life); the Cernavoda rows keep 30 (CANDU units run about 30 years between refurbishments)")
    ctx.note(R_ASSET, "pGenDataInput", rel,
             "Chaira pumped storage units 1, 3 and 4 (3 x 216 MW, committed): Capex from 0 to 0.29 M$/MW, Life 50 "
             "(NEK tender of September 2024 for the replacement of units 1 and 4, BGN 220.5 m = US$125.6 m, "
             "62.8 M$ a unit)")
    for (tech, col, text), names in sorted(pins.items()):
        ctx.note(row_of_tech(tech), "pGenDataInput", rel,
                 "%d existing %s rows took %s from the defaults, which change: the old default %s is written in "
                 "their cell so that existing plants keep their value (%s)"
                 % (len(names), tech, col, text, ", ".join(names)))
    note_counts(ctx, R_NEED, "pGenDataInput", rel, cnt, "Cells written by block b2 in the generator table")
    return out


def t_gen_default(rel, df, ctx):
    out = df.copy()
    cnt = {}
    for i in out.index:
        z, tech, f = out.at[i, "z"], out.at[i, "tech"], out.at[i, "f"]
        for col, v in default_targets(z, tech, f).items():
            put(out, i, col, v, cnt, "%s/%s %s" % (tech, f, col))
    if not cnt:
        return None
    ctx.note(R_NEED, "pGenDataInputDefault", rel,
             "Defaults of every zone, so that a row without its own values gets the new plant values: OCGT on gas "
             "HeatRate 9.5 (Capex 0.8, FOMperMW 20000, VOM 4 already); onshore wind Capex 1.65 in Romania, Bulgaria "
             "and Hungary (1.3 elsewhere, unchanged) and FOMperMW 30000 (from 40000); offshore wind Capex 3.5 (from 3) "
             "and FOMperMW 50000 (from 70000); %s" % REVIEW)
    ctx.note(R_COH, "pGenDataInputDefault", rel,
             "Defaults of every zone: CCGT on gas Capex 1.0 (from 0.9) and HeatRate 6.3 (from 6.4), FOMperMW 30000 and "
             "VOM 2 unchanged; %s" % REVIEW)
    note_counts(ctx, R_NEED, "pGenDataInputDefault", rel, cnt, "Cells written by block b2 in the defaults")
    return out


def t_storage(rel, df, ctx):
    out = df.copy()
    added = False
    if "FixedOMMWh" not in out.columns:
        out["FixedOMMWh"] = ""
        added = True
    cnt = {}
    names = []
    for i in out.index:
        g, z, tech, f, st = (out.at[i, c] for c in ("g", "z", "tech", "f", "Status"))
        if tech == "Storage" and f == "Battery" and group(z) != "TR" and st in ("2", "3"):
            names.append(g)
            for col, v in BATTERY.items():
                put(out, i, col, v, cnt, "battery %s" % col)
        if g in CHAIRA:
            for col, v in CHAIRA_VALUES.items():
                put(out, i, col, v, cnt, "Chaira %s" % col)
    if not cnt and not added:
        return None
    ctx.note(R_NEED, "pStorageDataInput", rel,
             "Batteries outside Turkiye (B1), %d rows (%s): Capex 0.15 M$/MW plus CapexMWh 87 $/kWh, so 125 $/kWh for "
             "4 h (Ember, December 2025, without the Turkish import duty), split from NREL 2025; FOMperMW 6000 and "
             "FixedOMMWh 3480 (fixed O&M 4 %% of capex a year, NREL 2025), Life 15, Efficiency 0.85 (from 0.3 or 0.5 "
             "M$/MW plus 250 or 290 $/kWh, O&M 10000 or 40000, life 15 or 20); committed rows without own values "
             "included since the new path applies to them; existing batteries unchanged"
             % (len(names), ", ".join(names)))
    if added:
        ctx.note(R_NEED, "pStorageDataInput", rel,
                 "Column FixedOMMWh added at the end of the table (EPM storage header, $/MWh-yr, base.gms line 647), "
                 "filled for the battery rows above only; empty cells take the default (0)")
    ctx.note(R_ASSET, "pStorageDataInput", rel,
             "Chaira units 1, 3 and 4: Capex from 0 to 0.29 M$/MW, Life 50 (NEK tender of September 2024); CapexMWh "
             "stays empty, so 0 from the defaults")
    note_counts(ctx, R_NEED, "pStorageDataInput", rel, cnt, "Cells written by block b2 in the storage table")
    return out


def apply_path(out, i, yrs, key, cnt, label):
    vals = [num(out.at[i, y]) for y in yrs]
    if key == "FLAT":
        if all(v is not None and abs(v) < 1e-12 for v in vals) or all(v is not None and abs(v - 1) < 1e-12
                                                                       for v in vals):
            return False
    changed = False
    for y in yrs:
        changed |= put(out, i, y, round(path_at(PATHS[key], int(y)), 6))
    if changed:
        cnt[label] = cnt.get(label, 0) + 1
    return changed


def t_traj_custom(rel, df, ctx):
    out = df.copy()
    yrs = years_of(out)
    idx = files_index(ctx)
    gcol = out.columns[0]
    cnt = {}
    for i in out.index:
        info = idx.get(out.at[i, gcol])
        if info is None:
            continue
        z, tech, f = info
        key = path_key(z, tech, f)
        if key:
            apply_path(out, i, yrs, key, cnt, "%s %s/%s" % (key, tech, f))
    if not cnt:
        return None
    ctx.note(R_NEED, "pCapexTrajectories", rel,
             "Custom paths: offshore wind on the %s, onshore wind on the %s, the Romanian battery candidate on the %s"
             % (PATH_TEXT["DEA"], PATH_TEXT["CCDR"], PATH_TEXT["NREL"]))
    ctx.note(R_COH, "pCapexTrajectories", rel,
             "Custom paths of thermal, nuclear, geothermal and biomass rows set to 1 in every year (CCDR note Table 4 "
             "and section 3.2.2.2, IEA WEO 2025, NREL ATB 2025): Turkish nuclear (Akkuyu, Sinop, Thrace, SMR), "
             "Turkish biomass and geothermal, Romanian biomass and geothermal candidates; rows already at 1 kept; "
             "Turkish storage rows left to block b3, CCS and hydrogen rows kept")
    note_counts(ctx, R_NEED, "pCapexTrajectories", rel, cnt, "Rows rewritten by block b2 (custom paths)")
    return out


def t_traj_default(rel, df, ctx):
    out = df.copy()
    yrs = years_of(out)
    zc, tc, fc = out.columns[0], out.columns[1], out.columns[2]
    cnt = {}
    for i in out.index:
        key = path_key(out.at[i, zc], out.at[i, tc], out.at[i, fc])
        if key:
            apply_path(out, i, yrs, key, cnt, "%s %s/%s" % (key, out.at[i, tc], out.at[i, fc]))
    if not cnt:
        return None
    ctx.note(R_NEED, "pCapexTrajectoriesDefault", rel,
             "Default paths of every zone: offshore wind on the %s; onshore wind on the %s; batteries of the zones "
             "outside Turkiye on the %s (Turkish battery rows left to block b3); before 2025 the paths are 1, after the "
             "last point they stay flat" % (PATH_TEXT["DEA"], PATH_TEXT["CCDR"], PATH_TEXT["NREL"]))
    ctx.note(R_COH, "pCapexTrajectoriesDefault", rel,
             "Default paths of gas, oil, coal, geothermal and biomass plants set to 1 in every year in every zone (from "
             "0.95 to 0.86 by 2050 for gas, 0.99 to 0.92 for coal and geothermal, 0.97 to 0.83 for biomass); nuclear, "
             "hydro and OCGT on diesel already flat (0, no trajectory: the full capex is charged); CCS and hydrogen "
             "rows kept")
    note_counts(ctx, R_COH, "pCapexTrajectoriesDefault", rel, cnt, "Rows rewritten by block b2 (default paths)")
    return out


def gas25_delta(country, fuel, year, lines):
    """Change of the 2025 gas commodity (observed price instead of 9.81) for the EU gas rows, 0 elsewhere."""
    if country in EU and fuel in GAS_FUELS and int(year) == 2025:
        return GAS_2025 - lines[(country, fuel)]["commodity"][2025]
    return 0.0


def t_fuel(rel, df, ctx):
    _, _, old_f, new_f = carbon_tables()
    prices, lines = co2_price(), fuel_lines()
    out = df.copy()
    yrs = years_of(out)
    cc, fc = out.columns[0], out.columns[1]
    rows, worst, cells = [], 0.0, 0
    for i in out.index:
        country, fuel = out.at[i, cc], out.at[i, fc]
        if country not in EU:
            continue
        fo, fn = carbon_factor(old_f, fuel), carbon_factor(new_f, fuel)
        if fo <= 0 or abs(fo - fn) < 1e-12:
            continue
        line = lines.get((country, fuel))
        if line is None:
            raise ValueError("b2: no commodity line for %s %s in %s" % (country, fuel, FUEL_LINES))
        for y in yrs:
            old = num(out.at[i, y])
            co2 = prices.get(int(y))
            if old is None or co2 is None:
                raise ValueError("b2: %s %s %s: price or CO2 price missing" % (country, fuel, y))
            gap = abs(old - (line["commodity"][int(y)] + co2 * fo))
            worst = max(worst, gap)
            if gap > SPLIT_TOL:
                raise ValueError("b2: %s %s %s: the price %.4f is not commodity plus CO2 x carbon content (gap %.5f)"
                                 % (country, fuel, y, old, gap))
            new = round(old - co2 * (fo - fn) + gas25_delta(country, fuel, y, lines), FUEL_DECIMALS)
            if not same_value(out.at[i, y], new):
                out.at[i, y] = fmt(new)
                cells += 1
        rows.append("%s %s" % (country, fuel))
    if not rows:
        return None
    g25 = [(c, f) for c, f in lines if c in EU and f in GAS_FUELS]
    ctx.note(R_GAS25, "pFuelPrice", rel,
             "2025 gas commodity of %s: %.4f USD per gross MMBtu instead of %s (observed 2025 European price, %s "
             "EUR/MWh, European Commission quarterly report on European gas markets, x %s USD/EUR as every euro price "
             "of the model / %s MMBtu per MWh), CO2 part unchanged; 2025 only, 2026 onwards on the TYNDP path"
             % (", ".join("%s %s" % k for k in g25), GAS_2025, fmt(lines[("Romania", "Gas")]["commodity"][2025]),
                fmt(GAS_2025_EUR_MWH), GAS_EUR_USD, MMBTU_PER_MWH))
    dgas = carbon_factor(old_f, "Gas") - carbon_factor(new_f, "Gas")
    ctx.note(R_CO2, "pFuelPrice", rel,
             "CO2 part of the Romanian, Bulgarian and Hungarian fuel rows rebuilt with the gross carbon content, year "
             "by year: new price = old price minus CO2 price (TYNDP 2026 NT, USD/t, %s) x (net factor minus gross "
             "factor), rounded to 4 decimals as the file; %d rows (%s), %d cells; decomposition of the old price into "
             "commodity (%s) plus CO2 x net factor reproduced within %.5f USD/MMBtu; gas falls by %.2f USD/MMBtu in "
             "2030, %.2f in 2036, %.2f in 2040 (CO2 at %.1f, %.1f, %.1f USD/t), coal and oil by 5 %% of their CO2 part"
             % (CO2_TRACE.name, len(rows), ", ".join(rows), cells, FUEL_LINES, worst, prices[2030] * dgas,
                prices[2036] * dgas, prices[2040] * dgas, prices[2030], prices[2036], prices[2040]))
    return out


def nt_row(df, template_index, values):
    """A copy of an existing row with some fields set (the way rows are added to a table)."""
    row = df.loc[template_index].copy()
    for k, v in values.items():
        row[k] = str(v) if isinstance(v, str) else fmt(v)
    return row


def t_newtrans(rel, df, ctx):
    out = df.copy()
    pair = {i: frozenset((out.at[i, "From"], out.at[i, "To"])) for i in out.index}
    if len(out.index) == 0:
        raise ValueError("b2: %s is empty, no row to copy" % rel)
    # CTN, Georgia to Armenia: committed cost row in place of the inert candidate
    ctn = [i for i in out.index if pair[i] == frozenset((CTN["From"], CTN["To"]))]
    if len(ctn) > 1:
        raise ValueError("b2: %s holds %d Georgia to Armenia records" % (rel, len(ctn)))
    if ctn:
        i = ctn[0]
        old = ",".join(out.loc[i].tolist())
        for k, v in CTN.items():
            out.at[i, k] = str(v) if isinstance(v, str) else fmt(v)
    else:
        old = "none"
        out = pd.concat([out, nt_row(out, out.index[0], CTN).to_frame().T], ignore_index=True)
    ctx.note(R_ASSET, "pNewTransmission", rel,
             "CTN, Georgia to Armenia, 500 MW from 2030 (overlay of the limit file kept): committed cost row "
             "Georgia,Armenia,2030,1,0,590,30,2 in place of %s; 590 M$ = EUR 542.75 m x 1.08 (Armenian government "
             "estimate of November 2024: Ayrum converter, 350 MW first phase, 400 and 500 kV lines)" % old)
    # DIRECT, CenterAna to Trakia: committed cost row, no capacity (the 4 GW overlay of the limit files is kept)
    pair = {i: frozenset((out.at[i, "From"], out.at[i, "To"])) for i in out.index}
    if any(p == frozenset((DIRECT["From"], DIRECT["To"])) for p in pair.values()):
        raise ValueError("b2: %s already holds a CenterAna to Trakia record" % rel)
    out = pd.concat([out, nt_row(out, out.index[0], DIRECT).to_frame().T], ignore_index=True)
    ctx.note(R_ASSET, "pNewTransmission", rel,
             "HVDC DIRECT, CenterAna to Trakia, 4,000 MW from 2032: committed cost row CenterAna,Trakia,2032,1,0,3100,"
             "30,2 (one line, no capacity: the 4 GW overlay of the limit files carries the flows); 3,100 M$ overnight, "
             "range 2,400 to 3,600, from World Bank unit costs (TEIAS aide memoire 2024: two 4 GW converter stations at "
             "about 300 $/kW, two bipoles over about 550 km at 0.3 to 0.5 M$/km, plus 10 % for the strait crossing)")
    # FreeExp files: GEC hub links as candidates, cable cut so that the chain still costs 4,400 M$ a link
    pair = {i: (out.at[i, "From"], out.at[i, "To"]) for i in out.index}
    cable = [i for i in out.index if frozenset(pair[i]) == frozenset(GEC_CABLE)]
    if cable:
        i = cable[0]
        cost_old = num(out.at[i, "CostPerLine"])
        scale = cost_old / GEC_CABLE_OLD
        out.at[i, "CostPerLine"] = fmt(round(GEC_CABLE_NEW * scale, 6))
        for a, b, cap, cost in HUB_LINKS:
            if any(frozenset(p) == frozenset((a, b)) for p in pair.values()):
                raise ValueError("b2: %s already holds a %s to %s record" % (rel, a, b))
            vals = {"From": a, "To": b, "EarliestEntry": out.at[i, "EarliestEntry"],
                    "MaximumNumOfLines": out.at[i, "MaximumNumOfLines"], "CapacityPerLine": cap,
                    "CostPerLine": round(cost * scale, 6), "Life": 30, "Status": 3}
            row = out.loc[i].copy()
            for k, v in vals.items():
                row[k] = v if isinstance(v, str) else fmt(v)
            out = pd.concat([out, row.to_frame().T], ignore_index=True)
        ctx.note(R_ASSET, "pNewTransmission", rel,
                 "GEC hub links of the FreeExp columns as candidates (Status 3, from 2032, up to %s lines, life 30) "
                 "instead of free forced links: AzerbaijanMain to GEC_AZ 436.5 MW and %s M$ a link, GEC_AZ to GEC_GE "
                 "1,261 MW and %s M$ a link (the Azerbaijan to Georgia leg), GEC_GE to Georgia 485 MW and %s M$ a "
                 "link; cable GEC_GE to Romania from %s to %s M$ a link, so the chain still costs %s M$ a link "
                 "(estimate from World Bank unit costs: converters 300 $/kW, line 0.4 M$/km, AC substations 50 $/kW; "
                 "no public split of the GEC cost)"
                 % (out.at[i, "MaximumNumOfLines"], fmt(25 * scale), fmt(900 * scale), fmt(25 * scale),
                    fmt(cost_old), out.at[i, "CostPerLine"], fmt(round(GEC_CABLE_OLD * scale, 6))))
    return out


def t_transfer(rel, df, ctx):
    if BASE_LIMIT_FAMILY not in rel:
        return None
    zc, z2c = df.columns[0], df.columns[1]
    keep = [frozenset((a, b)) not in HUB_PAIRS for a, b in zip(df[zc], df[z2c])]
    dropped = len(keep) - sum(keep)
    if not dropped:
        return None
    out = df[keep].reset_index(drop=True)
    ctx.note(R_ASSET, "pTransferLimit", rel,
             "%d rows of the three GEC hub pairs (AzerbaijanMain and GEC_AZ, GEC_AZ and GEC_GE, GEC_GE and Georgia, "
             "both directions, four quarters) dropped from this Base family limit file: they acted only in the FreeExp "
             "columns, where the links are now candidates; inert elsewhere (no hub zone in the Base zone map)"
             % dropped)
    return out


TRANSFORMS = {"pGenDataInput": t_gen, "pGenDataInputDefault": t_gen_default, "pStorageDataInput": t_storage,
              "pCapexTrajectories": t_traj_custom, "pCapexTrajectoriesDefault": t_traj_default,
              "pFuelPrice": t_fuel, "pNewTransmission": t_newtrans, "pTransferLimit": t_transfer}


def transform(param, rel, df, ctx):
    fn = TRANSFORMS.get(param)
    return fn(rel, df, ctx) if fn else None


def finalize(param, rel, df, ctx):
    """ReserveCost 0 on every row of the generator and storage tables and of the generator defaults.

    Run after the transforms of every block, so the rows added by blocks b3 to b5 carry it too.
    """
    if param not in RESERVE_TABLES:
        return None
    out = df.copy()
    if "ReserveCost" not in out.columns:
        out["ReserveCost"] = ""
    vals = out["ReserveCost"]
    n_empty = int((vals.str.strip() == "").sum())
    n_set = int(((vals.str.strip() != "") & (vals.map(num) != 0)).sum())
    out["ReserveCost"] = "0"
    ctx.note(R_RES, param, rel,
             "ReserveCost written 0 on all %d rows (MB, 25 December 2026: no cost for holding spinning reserve, in "
             "every country and technology); before, %d rows carried a value (Turkish rows 0 to 10 $/MWh by "
             "technology, 5 elsewhere) and %d were empty and took their default" % (len(out), n_set, n_empty))
    return out


def new_files(ctx):
    _, cached, _, _ = carbon_tables()
    new = cached.copy()
    new.attrs = dict(cached.attrs)
    ctx.note(R_CO2, "pFuelCarbonContent", CARBON_FILE,
             "Copy of epm/resources/pFuelCarbonContent.csv (CCDR Table 13, IPCC values on the net basis) on the gross "
             "basis of the model (gas prices gross since build_robg_v6.py line 288, heat rates gross): Gas and LNG x "
             "0.90 (0.0592 to 0.05328), Coal, DomesticCoal and ImportedCoal x 0.95 (0.1031 to 0.097945), HFO and LFO "
             "x 0.95 (0.0819 to 0.077805), Diesel x 0.95 (0.0784 to 0.07448); Geothermal 0.2 (row Geothermal CO2, "
             "line 27: Akin et al., Stanford Geothermal Workshop 2020, mean of the decline over the horizon); other "
             "fuels unchanged; the shared resource file is left as it is")
    return {CARBON_FILE: new}


def scenario_rows(ctx):
    ctx.note(R_CO2, "pFuelCarbonContent", CARBON_FILE,
             "Passed by the scenario row pFuelCarbonContent (input_readers.gms line 77 reads %pFuelCarbonContent%, "
             "epm.py keeps scenario rows absent from config.csv), as pTechFuel is")
    return {"pFuelCarbonContent": CARBON_FILE}


# =====================================================================================================================
# Checks
# =====================================================================================================================
def _close(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


def _same(a, b):
    """Same value used by the model, both absent included (a wind row has no heat rate)."""
    return (a is None and b is None) or _close(a, b)


def _source(ctx, param):
    """The v6.5 table read by the column for a parameter (two year twin for generators and storage)."""
    rel = ctx.files.get(param)
    if not rel:
        return None, None
    rel = twin(rel)
    return rel, ctx.source(rel)


class _Quiet:
    """A ctx that drops the notes, to rerun a transform of the block inside the checks."""

    def __init__(self, ctx):
        self.files = ctx.files
        self.data = ctx.data

    def note(self, *args):
        pass


def check_gen(final, ctx, fails):
    gen = final.get("pGenDataInput")
    dflt = final.get("pGenDataInputDefault")
    if gen is None or dflt is None:
        fails.append("pGenDataInput or pGenDataInputDefault missing")
        return
    dmap = {(r["z"], r["tech"], r["f"]): dict(r) for _, r in dflt.iterrows()}
    # candidates: value used by the model (own cell, else default) at the new plant value
    groups = {}
    for _, r in gen.iterrows():
        row = dict(r)
        targets = gen_targets(row["z"], row["tech"], row["f"], row["Status"])
        if row["g"] in KEEP_PROJECT:
            targets = {c: v for c, v in targets.items() if c not in KEEP_PROJECT[row["g"]]}
        if not targets or row["tech"] == "Storage":
            continue
        key = "%s/%s" % (row["tech"], row["f"])
        if row["tech"] == "OnshoreWind":
            key += " EU" if group(row["z"]) == "EU" else " TR and Caucasus"
        groups.setdefault(key, [0, 0])
        groups[key][0] += 1
        bad = [c for c, v in targets.items() if not _close(effective(row, c, dmap), v)]
        if bad:
            groups[key][1] += 1
            fails.append("%s (%s, Status 3): %s not at the new value" % (row["g"], key, ", ".join(bad)))
    text = {"OCGT": "0.8 M$/MW, heat rate 9.5, O&M 20000 $/MW-yr and 4 $/MWh",
            "CCGT": "1.0 M$/MW, heat rate 6.3, O&M 30000 $/MW-yr and 2 $/MWh",
            "OffshoreWind": "3.5 M$/MW, O&M 50000 $/MW-yr"}
    for key, (n, nbad) in sorted(groups.items()):
        if not nbad:
            tech = key.split("/")[0]
            vals = text.get(tech) or "%s M$/MW, O&M 30000 $/MW-yr" % fmt(
                ONSHORE_CAPEX["EU" if key.endswith(" EU") else "other"])
            ok(ctx, "%d candidates %s at %s (own cell or default)" % (n, key, vals))
    # candidates that keep their project cost: same cells as in the v6.5 table
    _src_rel, _src = _source(ctx, "pGenDataInput")
    if _src is not None:
        srows = {r["g"]: dict(r) for _, r in _src.iterrows()}
        frows_k = {r["g"]: dict(r) for _, r in gen.iterrows()}
        kept_bad = [(g, c) for g, cols in KEEP_PROJECT.items() if g in srows and g in frows_k
                    for c in cols if frows_k[g][c] != srows[g][c]]
        missing = [g for g in KEEP_PROJECT if g not in frows_k]
        if kept_bad or missing:
            fails.append("project costs not kept: %s, rows missing %s" % (kept_bad, missing))
        else:
            ok(ctx, "project costs kept: %s" % "; ".join("%s %s" % (g, ", ".join("%s %s" % (c, frows_k[g][c])
                                                                                  for c in cols))
                                                       for g, cols in KEEP_PROJECT.items()))
    # defaults of the four generator technologies
    for t, f in (("OCGT", "Gas"), ("CCGT", "Gas"), ("OnshoreWind", "Wind"), ("OffshoreWind", "Wind")):
        rows = [r for k, r in dmap.items() if k[1] == t and k[2] == f]
        bad = [r["z"] for r in rows if any(not _close(num(r[c]), v) for c, v in default_targets(r["z"], t, f).items())]
        if bad or not rows:
            fails.append("pGenDataInputDefault %s/%s: zones off the new values %s" % (t, f, bad))
        else:
            ok(ctx, "pGenDataInputDefault %s/%s: %d zones at the new plant values" % (t, f, len(rows)))
    # existing plants keep their operating values, committed plants their own values: rerun of the two transforms of
    # the block on the v6.5 tables, so that later blocks may edit these rows without a false failure here
    src_rel, src = _source(ctx, "pGenDataInput")
    dsrc_rel, dsrc = _source(ctx, "pGenDataInputDefault")
    if src is not None and dsrc is not None:
        smap = {(r["z"], r["tech"], r["f"]): dict(r) for _, r in dsrc.iterrows()}
        mine_g = t_gen(src_rel, src, _Quiet(ctx))
        mine_d = t_gen_default(dsrc_rel, dsrc, _Quiet(ctx))
        mine_g = src if mine_g is None else mine_g
        mine_d = dsrc if mine_d is None else mine_d
        bmap = {(r["z"], r["tech"], r["f"]): dict(r) for _, r in mine_d.iterrows()}
        frows = {r["g"]: dict(r) for _, r in mine_g.iterrows()}
        n, bad, rows = 0, [], 0
        for _, r in src.iterrows():
            row = dict(r)
            if row["Status"] not in ("1", "2") or not default_targets(row["z"], row["tech"], row["f"]):
                continue
            fr = frows.get(row["g"])
            if fr is None:
                continue
            rows += 1
            fields = OPERATING if row["Status"] == "1" else OPERATING + ("Capex", "Life")
            for c in fields:
                n += 1
                if not _same(effective(row, c, smap), effective(fr, c, bmap)):
                    bad.append("%s %s" % (row["g"], c))
        if bad:
            fails.append("existing or committed rows changed by block b2: %s" % bad[:10])
        else:
            ok(ctx, "%d existing and committed OCGT, CCGT and wind rows: %d values used by the model left as in v6.5 "
                    "by block b2 (heat rate, O&M; also capex and life for committed rows)" % (rows, n))
    # Turkish hydro and geothermal, Paks, Cernavoda
    tr_h = [r for _, r in gen.iterrows() if group(r["z"]) == "TR" and r["tech"] in TR_HYDRO_FOM]
    bad = [r["g"] for r in tr_h if not _close(num(r["FOMperMW"]), TR_HYDRO_FOM[r["tech"]])]
    if bad or not tr_h:
        fails.append("Turkish hydro FOMperMW off 42500 or 58500: %s" % bad[:10])
    else:
        mw = {t: sum(num(r["Capacity"]) or 0 for r in tr_h if r["Status"] == "1" and r["tech"] == t)
              for t in TR_HYDRO_FOM}
        ok(ctx, "Turkish hydro: %d rows at FOMperMW 42500 (reservoir) or 58500 (run of river); in service %.0f MW and "
                "%.0f MW, so +%.2f bn$ a year against 10000" % (
                    len(tr_h), mw["ReservoirHydro"], mw["ROR"],
                    sum(mw[t] * (TR_HYDRO_FOM[t] - 10000) for t in TR_HYDRO_FOM) / 1e9))
    tr_g = [r for _, r in gen.iterrows() if group(r["z"]) == "TR" and r["tech"] == "ST" and r["f"] == "Geothermal"]
    bad = [r["g"] for r in tr_g if not _close(num(r["FOMperMW"]), TR_GEO_FOM)]
    bad += [r["g"] for r in tr_g if r["Status"] == "3" and not _close(num(r["Capex"]), TR_GEO_CAPEX)]
    if bad or not tr_g:
        fails.append("Turkish geothermal off FOMperMW 110000 or candidate Capex 3.75: %s" % bad)
    else:
        mw = sum(num(r["Capacity"]) or 0 for r in tr_g if r["Status"] == "1")
        ok(ctx, "Turkish geothermal: %d rows at FOMperMW 110000 (%.0f MW in service, +%.2f bn$ a year against 40000), "
                "%d candidates at 3.75 M$/MW" % (len(tr_g), mw, mw * (TR_GEO_FOM - 40000) / 1e9,
                                                  sum(1 for r in tr_g if r["Status"] == "3")))
    paks = {r["g"]: num(r["Life"]) for _, r in gen.iterrows() if r["g"] in PAKS}
    cern = {r["g"]: num(r["Life"]) for _, r in gen.iterrows() if r["g"] in CERNAVODA}
    if len(paks) != 2 or any(not _close(v, PAKS_LIFE) for v in paks.values()):
        fails.append("Paks 5 and 6 life: %s" % paks)
    elif any(not _close(v, 30) for v in cern.values()):
        fails.append("Cernavoda life changed: %s" % cern)
    else:
        ok(ctx, "Paks 5 and 6 life 60; %d Cernavoda rows still 30" % len(cern))


def check_storage(final, ctx, fails):
    st = final.get("pStorageDataInput")
    gen = final.get("pGenDataInput")
    if st is None or gen is None:
        fails.append("pStorageDataInput missing")
        return
    if "FixedOMMWh" not in st.columns:
        fails.append("pStorageDataInput: no FixedOMMWh column")
        return
    src_rel, src = _source(ctx, "pStorageDataInput")
    own = set(src["g"]) if src is not None else set()
    allbats = [dict(r) for _, r in st.iterrows()
               if r["tech"] == "Storage" and r["f"] == "Battery" and group(r["z"]) != "TR" and r["Status"] in ("2", "3")]
    bats = [r for r in allbats if r["g"] in own]
    later = [r["g"] for r in allbats if r["g"] not in own
             and any(not _close(num(r[c]), v) for c, v in BATTERY.items())]
    if later:
        ok(ctx, "information: batteries outside Turkiye added after block b2 without the B1 values: %s" % later)
    grows = {r["g"]: dict(r) for _, r in gen.iterrows()}
    bad = []
    for r in bats:
        bad += ["%s %s" % (r["g"], c) for c, v in BATTERY.items() if not _close(num(r[c]), v)]
        gr = grows.get(r["g"])
        if gr is not None:
            bad += ["%s %s (generator table)" % (r["g"], c) for c in BATTERY_GEN if not _close(num(gr[c]), BATTERY[c])]
    if bad or not bats:
        fails.append("batteries outside Turkiye off the B1 values: %s" % bad[:10])
    else:
        ok(ctx, "%d batteries outside Turkiye (%d candidates, %d committed): 0.15 M$/MW + 87 $/kWh (%.1f $/kWh for 4 h), "
                "O&M 6000 $/MW-yr + 3480 $/MWh-yr (4 %% of capex), life 15, efficiency 0.85"
           % (len(bats), sum(1 for r in bats if r["Status"] == "3"), sum(1 for r in bats if r["Status"] == "2"),
              BAT_POWER * 1e3 / 4 + BAT_ENERGY))
    for name, table in (("storage", st), ("generator", gen)):
        rows = [dict(r) for _, r in table.iterrows() if r["g"] in CHAIRA]
        if len(rows) != 3 or any(not _close(num(r["Capex"]), 0.29) or not _close(num(r["Life"]), 50) for r in rows):
            fails.append("Chaira units in the %s table: %s" % (name, [(r["g"], r["Capex"], r["Life"]) for r in rows]))
        else:
            ok(ctx, "Chaira units 1, 3 and 4 in the %s table: Capex 0.29 M$/MW, Life 50 (%.0f M$ for 648 MW)"
               % (name, 0.29 * 648))
    # block b2 leaves the Turkish storage rows to block b3 and fills FixedOMMWh for its batteries only: rerun of the
    # transform on the v6.5 table (later blocks may fill the column for their own rows)
    if src is not None:
        mine = t_storage(src_rel, src, _Quiet(ctx))
        if mine is not None:
            tr = [i for i in src.index if group(src.at[i, "z"]) == "TR"]
            diff = [src.at[i, "g"] for i in tr if list(src.loc[i]) != list(mine.loc[i, list(src.columns)])]
            other = [mine.at[i, "g"] for i in mine.index if mine.at[i, "FixedOMMWh"] != ""
                     and not (mine.at[i, "tech"] == "Storage" and mine.at[i, "f"] == "Battery"
                              and group(mine.at[i, "z"]) != "TR" and mine.at[i, "Status"] in ("2", "3"))]
            if diff or other:
                fails.append("block b2 changes Turkish storage rows %s or fills FixedOMMWh elsewhere %s"
                             % (diff[:5], other[:5]))
            else:
                ok(ctx, "Turkish storage rows untouched by block b2 (%d rows, left to block b3); FixedOMMWh filled by "
                        "block b2 on its %d battery rows only" % (len(tr), len(bats)))


def check_paths(final, ctx, fails):
    cust, dflt = final.get("pCapexTrajectories"), final.get("pCapexTrajectoriesDefault")
    if cust is None or dflt is None:
        fails.append("trajectory tables missing")
        return
    idx = files_index(ctx)
    probe = (2025, 2030, 2035, 2040, 2050)
    tally, bad = {}, []

    def test(label, key, values):
        tally[(label, key)] = tally.get((label, key), 0) + 1
        if key == "FLAT":
            return all(_close(v, 1) for v in values.values()) or all(_close(v, 0) for v in values.values())
        return all(_close(values[y], round(path_at(PATHS[key], y), 6)) for y in probe if y in values)

    g0 = cust.columns[0]
    cy = years_of(cust)
    for _, r in cust.iterrows():
        info = idx.get(r[g0])
        key = path_key(*info) if info else None
        if key and not test("custom", key, {int(y): num(r[y]) for y in cy}):
            bad.append("custom %s (%s)" % (r[g0], key))
    dy = years_of(dflt)
    zc, tc, fc = dflt.columns[0], dflt.columns[1], dflt.columns[2]
    for _, r in dflt.iterrows():
        key = path_key(r[zc], r[tc], r[fc])
        if key and not test("default", key, {int(y): num(r[y]) for y in dy}):
            bad.append("default %s %s/%s (%s)" % (r[zc], r[tc], r[fc], key))
    if bad:
        fails.append("capex paths off target: %s" % bad[:10])
    else:
        for (label, key), n in sorted(tally.items()):
            pts = ", ".join("%d %s" % (y, fmt(round(path_at(PATHS[key], y), 6))) for y in probe)
            ok(ctx, "%d %s rows on the %s path (%s)" % (n, label, key, "1 in every year, or 0 = no trajectory"
                                                         if key == "FLAT" else pts))
    # Turkish storage paths left to block b3: rerun of the transform on the v6.5 table
    src_rel, src = _source(ctx, "pCapexTrajectories")
    if src is not None:
        mine = t_traj_custom(src_rel, src, _Quiet(ctx))
        if mine is not None:
            s0 = src.columns[0]
            tr = [i for i in src.index if src.at[i, s0] in idx and idx[src.at[i, s0]][1] == "Storage"
                  and group(idx[src.at[i, s0]][0]) == "TR"]
            diff = [src.at[i, s0] for i in tr if list(src.loc[i]) != list(mine.loc[i])]
            if diff:
                fails.append("block b2 changes Turkish storage paths: %s" % diff[:5])
            else:
                ok(ctx, "Turkish storage paths untouched by block b2 (%d custom rows, left to block b3)" % len(tr))


def check_carbon(final, ctx, fails):
    cc = final.get("pFuelCarbonContent")
    _, _, old_f, new_f = carbon_tables()
    if cc is None:
        fails.append("pFuelCarbonContent not mapped to %s" % CARBON_FILE)
        return
    got = {f: num(v) for f, v in zip(cc[cc.columns[0]], cc[cc.columns[1]])}
    bad = []
    for fuel, v in old_f.items():
        want = round(v * GROSS[fuel], 6) if fuel in GROSS else (GEOTHERMAL_CO2 if fuel == "Geothermal" else v)
        if not _close(got.get(fuel), want, 1e-9):
            bad.append("%s %s (want %s)" % (fuel, got.get(fuel), want))
    if bad or set(got) != set(old_f):
        fails.append("pFuelCarbonContent: %s" % bad)
    else:
        ok(ctx, "pFuelCarbonContent mapped to %s: Gas and LNG %s, coal types %s, HFO and LFO %s, Diesel %s, Geothermal "
                "%s; %d other fuels as in the shared file"
           % (CARBON_FILE, fmt(got["Gas"]), fmt(got["Coal"]), fmt(got["HFO"]), fmt(got["Diesel"]),
              fmt(got["Geothermal"]), len(got) - 9))
    # fuel prices: old = commodity plus CO2 x net factor; new = old minus CO2 x (net factor minus gross factor)
    fp = final.get("pFuelPrice")
    src_rel, src = _source(ctx, "pFuelPrice")
    if fp is None or src is None:
        fails.append("pFuelPrice missing")
        return
    prices, lines = co2_price(), fuel_lines()
    yrs = years_of(src)
    fkey = {(r[fp.columns[0]], r[fp.columns[1]]): dict(r) for _, r in fp.iterrows()}
    worst_new, worst_split, n, rows, samples = 0.0, 0.0, 0, 0, []
    want_samples = {("Romania", "Gas", 2030), ("Romania", "Gas", 2036), ("Romania", "Gas", 2040),
                    ("Bulgaria", "ImportedCoal", 2040), ("Romania", "GasCCS", 2040), ("Hungary", "Diesel", 2030)}
    for _, r in src.iterrows():
        c, fuel = r[src.columns[0]], r[src.columns[1]]
        fo, fn = carbon_factor(old_f, fuel), carbon_factor(new_f, fuel)
        if c not in EU or fo <= 0:
            continue
        rows += 1
        fr = fkey.get((c, fuel))
        if fr is None:
            fails.append("pFuelPrice: row %s %s missing" % (c, fuel))
            continue
        for y in yrs:
            old, new, co2 = num(r[y]), num(fr[y]), prices[int(y)]
            com = lines[(c, fuel)]["commodity"][int(y)]
            worst_split = max(worst_split, abs(old - com - co2 * fo))
            worst_new = max(worst_new, abs(new - (old - co2 * (fo - fn) + gas25_delta(c, fuel, y, lines))))
            n += 1
            if (c, fuel, int(y)) in want_samples:
                samples.append("%s %s %s: old %s = commodity %s + CO2 %.4f USD/t x %s; new %s = old minus %.4f x "
                               "(%s minus %s)" % (c, fuel, y, r[y], fmt(com), co2, fmt(fo), fr[y], co2, fmt(fo),
                                                   fmt(fn)))
    if worst_new > 0.5 * 10 ** -FUEL_DECIMALS + 1e-9 or worst_split > SPLIT_TOL or not rows:
        fails.append("pFuelPrice: largest gap %.6f on the new price, %.6f on the old split" % (worst_new, worst_split))
    else:
        ok(ctx, "pFuelPrice: %d Romanian, Bulgarian and Hungarian rows with carbon, %d cells; old price = commodity + "
                "CO2 x net factor within %.5f USD/MMBtu; new price = old minus CO2 x (net minus gross) within %.5f "
                "(4 decimals)" % (rows, n, worst_split, worst_new))
        for s in samples:
            ok(ctx, "  " + s)
    # 2025 gas price of Romania, Bulgaria and Hungary: observed commodity plus the gross CO2 part
    g_bad, g_ok = [], []
    for c in EU:
        fr = fkey.get((c, "Gas"))
        want = GAS_2025 + prices[2025] * carbon_factor(new_f, "Gas")
        got = num(fr["2025"]) if fr is not None and "2025" in fr else None
        (g_ok if got is not None and abs(got - want) <= 0.5 * 10 ** -FUEL_DECIMALS + 1e-9 else g_bad).append(
            "%s %s" % (c, fr["2025"] if fr is not None else "missing"))
    if g_bad:
        fails.append("pFuelPrice: 2025 gas price not %.4f + CO2 part: %s" % (GAS_2025, g_bad))
    else:
        ok(ctx, "pFuelPrice: 2025 gas of %s = %.4f commodity (36 EUR/MWh observed) + %.4f CO2 = %s USD/MMBtu"
           % (", ".join(EU), GAS_2025, prices[2025] * carbon_factor(new_f, "Gas"), g_ok[0].split()[-1]))


def check_transmission(final, ctx, fails):
    nt = final.get("pNewTransmission")
    if nt is None:
        fails.append("pNewTransmission missing")
        return
    zones = set(ctx.zone_country())
    recs = {}
    for _, r in nt.iterrows():
        recs.setdefault(frozenset((r["From"], r["To"])), []).append(dict(r))
    dup = [sorted(k) for k, v in recs.items() if len(v) > 1]
    if dup:
        fails.append("pNewTransmission: pairs given twice %s" % dup)

    def is_row(rows, want):
        if not rows or len(rows) != 1:
            return False
        r = rows[0]
        return all((r[k] == v) if isinstance(v, str) else _close(num(r[k]), v) for k, v in want.items())

    for name, want, mw in (("DIRECT", DIRECT, 4000), ("CTN", CTN, 500)):
        rows = recs.get(frozenset((want["From"], want["To"])))
        if not is_row(rows, want):
            fails.append("pNewTransmission: %s row wrong %s" % (name, rows))
        else:
            ok(ctx, "%s: committed cost row %s to %s, %s M$, life 30, one line of capacity 0, from %d (the %d MW overlay "
                    "of the limit file carries the flows)"
               % (name, want["From"], want["To"], fmt(want["CostPerLine"]), want["EarliestEntry"], mw))
    off = sorted({z for k in recs for z in k} - zones)
    if off:
        fails.append("pNewTransmission: zones not in the zone map of the column %s" % off)
    else:
        ok(ctx, "pNewTransmission: %d records, each pair once, every zone in the zone map of the column" % len(nt))
    cable = recs.get(frozenset(GEC_CABLE))
    if cable:
        scale = num(cable[0]["CostPerLine"]) / GEC_CABLE_NEW
        hub_cost, bad = 0.0, []
        for a, b, cap, cost in HUB_LINKS:
            rows = recs.get(frozenset((a, b)))
            want = {"CapacityPerLine": cap, "CostPerLine": cost * scale, "Status": 3, "Life": 30,
                    "EarliestEntry": num(cable[0]["EarliestEntry"]),
                    "MaximumNumOfLines": num(cable[0]["MaximumNumOfLines"])}
            if not is_row(rows, want):
                bad.append("%s to %s" % (a, b))
            else:
                hub_cost += cost * scale
        chain = hub_cost + num(cable[0]["CostPerLine"])
        if bad or not _close(chain, GEC_CABLE_OLD * scale):
            fails.append("GEC hub links wrong %s, chain %.1f" % (bad, chain))
        else:
            ok(ctx, "GEC hub links as candidates (Status 3, from %s, up to %s lines): 436.5 MW at %s, 1,261 MW at %s, "
                    "485 MW at %s M$ a link; cable GEC_GE to Romania %s M$; chain %s M$ a link"
               % (cable[0]["EarliestEntry"], cable[0]["MaximumNumOfLines"], fmt(25 * scale), fmt(900 * scale),
                  fmt(25 * scale), cable[0]["CostPerLine"], fmt(chain)))
    tl = final.get("pTransferLimit")
    rel = ctx.files.get("pTransferLimit", "")
    if tl is not None:
        hub_rows = sum(1 for a, b in zip(tl[tl.columns[0]], tl[tl.columns[1]]) if frozenset((a, b)) in HUB_PAIRS)
        if BASE_LIMIT_FAMILY in rel:
            if hub_rows:
                fails.append("pTransferLimit (%s): %d hub pair rows left" % (rel, hub_rows))
            else:
                ok(ctx, "pTransferLimit from %s (Base family): no GEC hub pair left, %d rows" % (rel, len(tl)))
        else:
            src = ctx.source(rel)
            n0 = sum(1 for a, b in zip(src[src.columns[0]], src[src.columns[1]]) if frozenset((a, b)) in HUB_PAIRS)
            if n0 != hub_rows:
                fails.append("pTransferLimit (%s): hub pair rows %d, v6.5 %d" % (rel, hub_rows, n0))
            else:
                ok(ctx, "pTransferLimit from %s (not Base family): %d hub pair rows kept as in v6.5" % (rel, hub_rows))


def check_reserve(final, ctx, fails):
    for param in RESERVE_TABLES:
        df = final.get(param)
        if df is None:
            fails.append("%s missing from the final tables" % param)
            continue
        if "ReserveCost" not in df.columns:
            fails.append("%s: no ReserveCost column" % param)
            continue
        bad = df.loc[df["ReserveCost"] != "0", df.columns[0]].tolist()
        if bad:
            fails.append("%s: ReserveCost not 0 on %d rows, first %s" % (param, len(bad), bad[:5]))
        else:
            ok(ctx, "%s: ReserveCost 0 on all %d rows (spinning reserve cost at 0)" % (param, len(df)))


def checks(final, ctx):
    fails = []
    for fn in (check_gen, check_storage, check_paths, check_carbon, check_transmission, check_reserve):
        try:
            fn(final, ctx, fails)
        except Exception as exc:          # a check that cannot run is a failure, with its reason
            fails.append("%s: %s: %s" % (fn.__name__, type(exc).__name__, exc))
    return [ascii(f) for f in fails]
