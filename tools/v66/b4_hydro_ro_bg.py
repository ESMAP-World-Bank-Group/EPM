"""Bridge step 4: hydro in every country and the Romanian and Bulgarian rows of the rerun table (table 2 of
24 December 2026).

Rows:
  Common    "Hydro, every country (line 17)", central only: quarterly availability of every hydro row set to
            the observed mean of 2018 to 2025 (Data/regional_hydro/V66_HYDRO_CHANGES.md and the proposal files
            it lists), with the structural changes of the row: Georgian, Armenian, Azerbaijani and Romanian
            rows, Batak and Dospat moved to the storage rows, Turnu Magurele out of the central (Status 0).
  Common    "Biomass fuel in Romania and Hungary (F1)": 15 to 5 $/MMBtu.
  Common    "Biomass availability on the 2025 output" (MB, 25 December 2026): in each country with biomass rows,
            every biomass availability (custom rows and the zone defaults) times one factor, so that the 2025
            fleet's yearly energy cap equals the observed 2025 output (Ember, Bioenergy). Applied by finalize,
            after the generator table of the column is known.
  Romania   "Cernavodă 3 and 4 capex (N1)", "Clean-up (E1)", "2025 wind fleet".
  Bulgaria  "Kozloduy 7 (N2)", "Bulgarian battery fleet (B2)", "Coal availability".

The hydro proposal files repeat the structural columns of the five-year generator file. Only the changes the
row names are taken from them, so the start years of the two-year twin read by v6.6 stay as they are
elsewhere. New rows copy a similar existing row and take their real years (the committed-plant rule of b1
builds committed rows in the first model year at or after their start year).
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from v66.api import BLACKSEA, DATA, fmt, num, read_table, same_table

STEP = 4
R_HYDRO = "Hydro, every country (line 17)"
R_BIO = "Biomass fuel in Romania and Hungary (F1)"
R_N1 = "Cernavodă 3 and 4 capex (N1)"
R_E1 = "Clean-up (E1)"
R_WIND = "2025 wind fleet"
R_N2 = "Kozloduy 7 (N2)"
R_B2 = "Bulgarian battery fleet (B2)"
R_COAL = "Coal availability"
R_BIOAV = "Biomass availability on the 2025 output"
ROWS = [R_HYDRO, R_BIO, R_N1, R_E1, R_WIND, R_N2, R_B2, R_COAL, R_BIOAV]

# Biomass availability: observed 2025 output by country (Ember yearly release, Bioenergy, TWh)
F_EMBER = "Data/regional_hydro/long_series/raw/ember_yearly/release_generation_yearly_global.csv"
EMBER_NAME = {"Türkiye": "Turkiye", "Hungary": "Hungary", "Romania": "Romania", "Azerbaijan": "Azerbaijan",
              "Bulgaria": "Bulgaria", "Georgia": "Georgia", "Armenia": "Armenia"}
BIO_YEAR = 2025
BIO_HOURS = [2160.0, 2184.0, 2208.0, 2208.0]     # calendar hours by quarter, as _quarter_hours without pHours
ZCMAP_ALL = "zcmap_robg_geco_v6.csv"            # every zone of the six columns, so one file serves all columns

Q = ["Q1", "Q2", "Q3", "Q4"]
HYDRO = ("ROR", "ReservoirHydro")

# Proposal files, relative to blacksea_2026
F_EU = "Data/regional_hydro/eu/proposed_availability_eu.csv"
F_CAU = "Data/regional_hydro/caucasus/proposed_availability_caucasus.csv"
F_TR = "Data/Turkey/epias_hydro/proposed_inputs/pAvailability_tr_hydro_average_2y.csv"
F_TR5 = "Data/Turkey/epias_hydro/proposed_inputs/pAvailability_tr_hydro_average_s5.csv"
F_COAL = "Data/checks_other_countries_v66/bulgaria/coal_availability/proposed_pAvailabilityCustom_rows.csv"
F_RO_NUC = "Data/checks_other_countries_v66/romania/proposed_nuclear.csv"
F_BG_NUC = "Data/checks_other_countries_v66/bulgaria/proposed_nuclear.csv"
F_RO_BIO = "Data/checks_other_countries_v66/romania/proposed_biomass_fuel.csv"
F_HU_BIO = "Data/checks_other_countries_v66/hungary/proposed_biomass_fuel.csv"
SOURCE_LABEL = {"tr": F_TR, "cau": F_CAU, "eu": F_EU}

# Hydro, Romania: storage plants tagged run of river in v6.5 (ENTSO-E B12, storage lakes), and their _ext rows
# (the Sugag key holds a no-break space before the bracket, as in the data files)
RETAG = ["Vidraru", "\u0218ugag\u00a0(T\u0103u Bistra)", "Tismana (Motru)", "Siriu", "St\u00e2nca-Coste\u0219ti"]
RETAG = RETAG + [g + "_ext" for g in RETAG]
# R-Hydro split (option B of the EU review): the run of river part keeps the name, the reservoir part is new
SPLIT = {"R-Hydro": "R-Hydro_Res", "R-Hydro_ext": "R-Hydro_Res_ext"}
# Hydro, Caucasus: fields taken from the Caucasus proposal file, by row
CAU_FIELDS = {
    "Georgia_Kirnati_ROR": ["Capacity"],
    "Georgia_Bakhvi2b_Cand": ["Status", "StYr"],
    "Armenia_SmallHydro": ["Capacity"],
    "Azerbaijan_Khudafarin_Khoda_Afa_ReservoirHydro": ["Status", "StYr"],
    "Azerbaijan_Gyz_Galasy_ReservoirHydro": ["Status", "StYr"],
    "Nakhchivan_Arpachay_ReservoirHydro": ["Capacity"],
}
CAU_WHY = {
    "Georgia_Kirnati_ROR": "51.2 MW in the WB repository and GEM wiki; the GENEX 2022 list gave 27.47",
    "Georgia_Bakhvi2b_Cand": "in operation since April 2026, GSE balance 2026",
    "Armenia_SmallHydro": "174 plants, MTAD Energy Balance 2023",
    "Azerbaijan_Khudafarin_Khoda_Afa_ReservoirHydro": "dam in service, power station at design and tender stage "
                                                      "at the end of 2025; date assumed",
    "Azerbaijan_Gyz_Galasy_ReservoirHydro": "same as Khudafarin; date assumed",
    "Nakhchivan_Arpachay_ReservoirHydro": "the Nakhchivan hydro total: Araz, Arpachay 1 and 2, Bilav, Vaykhir, "
                                          "Ministry of Energy",
}
# New rows of the Caucasus proposal, by name: template row, anchor row in the generator and availability tables
CAU_NEW = {
    "Georgia_ROR_Commissioned_2024_2025": ("Georgia_Kirnati_ROR", "Georgia_AGG_SmallHydro",
                                           "Khobi 2, Mtkvari HPP and Chiora, GSE balances"),
    "AzerbaijanMain_SmallHydro_AGG": ("Azerbaijan_Mingechevir_ReservoirHydro", "Azerbaijan_Sarsang_ReservoirHydro",
                                      "mainland hydro of the Ministry of Energy plant chart minus the model rows"),
}
# Candidates without an availability row in v6.5: analog values of the Caucasus proposal (anchor row)
CAU_NEW_AVAIL = {
    "Georgia_TekhuraCascade_Cand": "Georgia_Khaishura2_Cand",
    "Georgia_IltoAlazani_Cand": "Georgia_TekhuraCascade_Cand",
    "AzerbaijanMain_Hydro_Cand": "Nakhchivan_Arpachay_ReservoirHydro",
}
# Georgian small HPP group: 318.6 MW at the end of 2025 (GSE) minus the five named rows of the model (59.6 MW)
SMALL_GE, SMALL_GE_MW = "Georgia_AGG_SmallHydro", 259.0
# Georgia_HydroSHP_Com (549 MW, GSE pipeline) in four committed tranches at the observed pace of additions
SHP = "Georgia_HydroSHP_Com"
SHP_TRANCHES = [(SHP + "_2028", 2028), (SHP, 2030), (SHP + "_2032", 2032), (SHP + "_2036", 2036)]
# Bulgaria: pumped-storage projects moved from the reservoir rows to the storage rows (Chaira as template)
MOVED = {"Bulgaria_Batak_Hydro": "Bulgaria_Batak_Storage", "Bulgaria_Dospat_Hydro": "Bulgaria_Dospat_Storage"}
MOVED_VALUES = {"Status": 3, "StYr": 2032, "Capacity": 800, "BuildLimitperYear": 800, "Capex": 1.2}
# Decisions of MB, 24 December 2026: Batak and Dospat at the EIB cost (about EUR 900 m each for 800 MW, so about
# 1.2 M$/MW, energy part 0), inside the cost review range for schemes on an existing reservoir (1,100 to 1,300 $/kW);
# assets already built but coded committed carry no capex (already paid): the Khudafarin and Gyz Galasy dams and the
# Bulgarian batteries installed in 2026; Kozloduy 8 at 2039, the year of the state roadmap (built in 2040 on both
# grids, as the row says)
SUNK = ("Azerbaijan_Khudafarin_Khoda_Afa_ReservoirHydro", "Azerbaijan_Gyz_Galasy_ReservoirHydro")
K8_STYR = 2039
CHAIRA, CHAIRA_LAST = "Bulgaria_Chaira_Storage", "Bulgaria_Chaira_U4"
ALEKO, ALEKO_STYR = "Bulgaria_Aleko_Hydro", 1959   # StYr of Bulgaria_Peshtera_Hydro, same Batak cascade
TURNU = "Bulgaria_Turnu_Magurele_Hydro"
EU_SKIP = {TURNU} | set(MOVED)                     # rows of the EU file not applied in the central

# 2025 hydro fleet energy at the availability caps, TWh: (value of the row, tolerance), counted with the
# model's quarter hours (pHours: 2,160, 2,184, 2,208, 2,208), which reproduce every "today" value of the row.
# Romania, Bulgaria and Hungary to the precision of Data/regional_hydro/eu/proposed_energy_2025_fleet.csv (the
# row rounds the Romanian run of river 3.43 up to 3.5); Georgian run of river is the 5.5 of the proposal plus the
# 0.11 of the small hydro group at 259 MW. The Turkish values of the row count 2,190 hours in every quarter
# (18.57 and 51.94 TWh); the model's quarter hours give 18.53 and 51.91 with the same availability, hence the
# wider tolerance on Turkish run of river (both values are printed by the check).
EQUAL_QUARTERS = [2190.0] * 4
ENERGY_2025 = {
    ("Turkiye", "ROR"): (18.6, 0.08), ("Turkiye", "ReservoirHydro"): (51.9, 0.05),
    ("Georgia", "ROR"): (5.61, 0.05), ("Georgia", "ReservoirHydro"): (5.3, 0.05),
    ("Armenia", "ROR"): (0.88, 0.005), ("Armenia", "ReservoirHydro"): (1.37, 0.005),
    ("Azerbaijan", "ROR"): (0.55, 0.005), ("Azerbaijan", "ReservoirHydro"): (1.6, 0.05),
    ("Romania", "ROR"): (3.433, 0.005), ("Romania", "ReservoirHydro"): (12.195, 0.005),
    ("Bulgaria", "ROR"): (1.314, 0.005), ("Bulgaria", "ReservoirHydro"): (2.206, 0.005),
    ("Hungary", "ROR"): (0.222, 0.002),
}
ROMANIA_TOTAL = (15.63, 0.01)
PDF1 = ("HPP Portile de Fier I", [0.579, 0.566, 0.367, 0.415])

E1_ROWS = ["Generic_Nuclear", "R-Coal", "Generic Onshore WindLow3", "Generic Geothermal"]
CERNAVODA = ["Cernavoda-3", "Cernavoda-4"]
K7, K8, K7_STYR = "Bulgaria_Kozloduy_7", "Bulgaria_Kozloduy_8", 2038
WIND_TEMPLATE, WIND_ANCHOR, WIND_NEW = "Eolica Casimcea", "Crucea Nord", "Romania_AGG_Wind_2025"
WIND_MODEL, WIND_OBSERVED = 2860.0, 3136.0         # MW in service: model 2025, Transelectrica 1 January 2026
BATT, BATT_NEW = "Bulgaria_Battery", "Bulgaria_Battery_2026"
BATT_MW, BATT_MWH, BATT_LIFE = 1000.0, 2500.0, 15  # fleet observed at the end of 2025; NREL life as in Türkiye
# The committed part takes the cost cells of the other committed batteries outside Türkiye, which block b2 sets to
# the B1 values (committed rows without own values); the cells stay empty when b2 is not active
BATT_PEERS = ("Romania", "Hungary", "Bulgaria")
BATT_COST = {"pStorageDataInput": ("Capex", "CapexMWh", "FOMperMW", "FixedOMMWh", "Efficiency"),
             "pGenDataInput": ("Capex", "FOMperMW")}
COAL_ROWS = ["Bulgaria_Agg_Lignite", "Bulgaria_Agg_Lignite_2029", "Bulgaria_Agg_Lignite_2033",
             "Bulgaria_Agg_Coal", "Bulgaria_Agg_Coal_2029", "Bulgaria_Agg_Coal_2033"]

_CACHE = {}


# Helpers
def _proposal(rel):
    if rel not in _CACHE:
        _CACHE[rel] = read_table(BLACKSEA / rel)
    return _CACHE[rel]


def _hydro_q():
    """For every row of the three hydro proposal files, by name: source label and Q1 to Q4 as written."""
    if "_q" not in _CACHE:
        if not same_table(_proposal(F_TR), _proposal(F_TR5)):
            raise ValueError("block b4: the Turkish hydro proposals for the two grids differ (%s)" % F_TR)
        out = {}
        for label, key in (("tr", "gen"), ("cau", "g"), ("eu", "g")):
            for _, r in _proposal(SOURCE_LABEL[label]).iterrows():
                if r[key] in out:
                    raise ValueError("block b4: %s appears in two hydro proposal files" % r[key])
                vals = [r[q].strip() for q in Q]
                if any(num(v) is None for v in vals):
                    raise ValueError("block b4: %s has a non numeric availability in %s" % (r[key], label))
                out[r[key]] = (label, vals)
        _CACHE["_q"] = out
    return _CACHE["_q"]


def _cell(old, new):
    """Text of a cell set to the number written new: the old text when the value does not change, else the
    number in fmt form, or as written when fmt would round it."""
    v = num(new)
    if num(old) is not None and abs(num(old) - v) < 1e-12:
        return old
    t = fmt(v)
    return t if abs(num(t) - v) < 1e-12 else new.strip()


def _find(df, name):
    hits = df.index[df.iloc[:, 0] == name].tolist()
    if len(hits) != 1:
        raise ValueError("block b4: row %r found %d times (table %s)" % (name, len(hits), list(df.columns)[:3]))
    return hits[0]


def _insert_after(df, anchor, rows):
    pos = df.index.get_loc(_find(df, anchor))
    out = pd.concat([df.iloc[:pos + 1], rows, df.iloc[pos + 1:]], ignore_index=True)
    out.attrs = dict(df.attrs)
    return out


def _copy(df, template, values):
    row = df.loc[[_find(df, template)]].copy()
    for k, v in values.items():
        row.loc[:, k] = v
    return row


def _new_row(df, values):
    return pd.DataFrame([[values.get(c, "") for c in df.columns]], columns=df.columns)


def _set_capacity(df, i, cap):
    """Capacity, with BuildLimitperYear kept equal to it where it was (named-row convention)."""
    old = num(df.at[i, "Capacity"])
    if "BuildLimitperYear" in df.columns and old is not None and num(df.at[i, "BuildLimitperYear"]) == old:
        df.at[i, "BuildLimitperYear"] = fmt(cap)
    df.at[i, "Capacity"] = fmt(cap)
    return old


def _drop(df, names):
    keep = ~df.iloc[:, 0].isin(names)
    gone = df.loc[~keep].iloc[:, 0].tolist()
    out = df.loc[keep].reset_index(drop=True)
    out.attrs = dict(df.attrs)
    return out, gone


def _qtext(vals):
    return " / ".join(vals)


def _battery_peer_costs(df, param):
    """Copy into the committed Bulgarian battery row the non empty cost cells of the first other committed battery
    outside Türkiye (Romania_Battery_2026 in v6.5). Returns (peer name, copied cells)."""
    g0 = df.columns[0]
    target = _find(df, BATT_NEW)
    for i in df.index:
        if df.at[i, g0] != BATT_NEW and df.at[i, "tech"] == "Storage" and df.at[i, "f"] == "Battery" and \
                df.at[i, "Status"].strip() == "2" and df.at[i, "z"] in BATT_PEERS:
            copied = []
            for c in BATT_COST[param]:
                if c in df.columns and df.at[i, c].strip() and not df.at[target, c].strip():
                    df.at[target, c] = df.at[i, c]
                    copied.append("%s %s" % (c, df.at[i, c]))
            return df.at[i, g0], copied
    return None, []


# Transforms
def transform(param, rel, df, ctx):
    fn = {"pGenDataInput": _gen, "pStorageDataInput": _storage, "pAvailability": _avail,
          "pCapexTrajectories": _trajectories, "pFuelPrice": _fuel}.get(param)
    return fn(df, rel, ctx) if fn else None


def _gen(df, rel, ctx):
    P = "pGenDataInput"
    df = df.copy()
    g0 = df.columns[0]
    cau = _proposal(F_CAU).set_index("g")
    eu = _proposal(F_EU).set_index("g")

    # Clean-up (E1)
    for g in E1_ROWS:
        if num(df.at[_find(df, g), "Capacity"]):
            raise ValueError("block b4, E1: %s has a capacity" % g)
    df, gone = _drop(df, E1_ROWS)
    ctx.note(R_E1, P, rel, "removed the four Romanian rows without capacity (0 MW each): %s "
             "(Data/checks_other_countries_v66/romania/row_issues.csv, proposal E1)" % ", ".join(gone))

    # Hydro, Romania: re-tags and R-Hydro split
    for g in RETAG:
        i = _find(df, g)
        if df.at[i, "tech"] != "ROR":
            raise ValueError("block b4: %s is not a run of river row" % g)
        df.at[i, "tech"] = "ReservoirHydro"
    ctx.note(R_HYDRO, P, rel, "tech ROR to ReservoirHydro for %d Romanian storage plants (ENTSO-E B12 storage "
             "lakes, EU review R4): %s" % (len(RETAG), ", ".join(RETAG)))
    for ror, res in SPLIT.items():
        i = _find(df, ror)
        c_ror, c_res = num(eu.at[ror, "Capacity"]), num(eu.at[res, "Capacity"])
        old = num(df.at[i, "Capacity"])
        if abs(c_ror + c_res - old) > 1e-6:
            raise ValueError("block b4: %s split %s + %s differs from %s MW" % (ror, c_ror, c_res, old))
        bl = df.at[i, "BuildLimitperYear"]
        new = _copy(df, ror, {g0: res, "tech": "ReservoirHydro", "Capacity": fmt(c_res),
                              "BuildLimitperYear": fmt(c_res) if num(bl) == old else bl})
        _set_capacity(df, i, c_ror)
        df = _insert_after(df, ror, new)
        ctx.note(R_HYDRO, P, rel, "%s %s MW split into %s %s MW (ROR) and the new row %s %s MW (ReservoirHydro, "
                 "copy of %s: same dates, status and costs), the ENTSO-E capacity of each type not covered by "
                 "named rows (EU review R6, option B)" % (ror, fmt(old), ror, fmt(c_ror), res, fmt(c_res), ror))

    # Hydro, Caucasus: changed fields
    for g, fields in CAU_FIELDS.items():
        i = _find(df, g)
        parts = []
        for f in fields:
            v = num(cau.at[g, f])
            old = df.at[i, f]
            if f == "Capacity":
                _set_capacity(df, i, v)
            else:
                df.at[i, f] = fmt(v)
            parts.append("%s %s to %s" % (f, old or "empty", fmt(v)))
        ctx.note(R_HYDRO, P, rel, "%s: %s (%s; %s)" % (g, ", ".join(parts), CAU_WHY[g], F_CAU))
    i = _find(df, SMALL_GE)
    old = _set_capacity(df, i, SMALL_GE_MW)
    ctx.note(R_HYDRO, P, rel, "%s: Capacity %s to %s MW, the small HPP group (318.6 MW at the end of 2025, GSE) "
             "minus the five named rows already in the model (59.6 MW); approved 24 December about 15:40"
             % (SMALL_GE, fmt(old), fmt(SMALL_GE_MW)))
    # Hydro, Caucasus: new rows
    for g, (tpl, anchor, why) in CAU_NEW.items():
        p = cau.loc[g]
        t = _find(df, tpl)
        if df.at[t, "z"] != p["z"]:
            raise ValueError("block b4: template %s is not in zone %s" % (tpl, p["z"]))
        cap = num(p["Capacity"])
        vals = {g0: g, "tech": p["tech"], "Status": fmt(num(p["Status"])), "StYr": fmt(num(p["StYr"])),
                "RetrYr": fmt(num(p["RetrYr"])), "Capacity": fmt(cap),
                "BuildLimitperYear": fmt(cap) if num(df.at[t, "BuildLimitperYear"]) else ""}
        df = _insert_after(df, anchor, _copy(df, tpl, vals))
        ctx.note(R_HYDRO, P, rel, "new row %s: %s %s MW, Status %s, StYr %s, RetrYr %s, copy of %s (%s; %s)"
                 % (g, p["tech"], fmt(cap), vals["Status"], vals["StYr"], vals["RetrYr"], tpl, why, F_CAU))
    # Hydro, Georgia: Georgia_HydroSHP_Com in four committed tranches
    i = _find(df, SHP)
    total, old_styr = num(df.at[i, "Capacity"]), df.at[i, "StYr"]
    each = total / len(SHP_TRANCHES)
    rows = []
    for name, year in SHP_TRANCHES:
        if name == SHP:
            continue
        rows.append(_copy(df, SHP, {g0: name, "StYr": str(year), "Capacity": fmt(each),
                                    "BuildLimitperYear": fmt(each)}))
    _set_capacity(df, i, each)
    df.at[i, "StYr"] = str(dict(SHP_TRANCHES)[SHP])
    df = _insert_after(df, SHP, pd.concat(rows, ignore_index=True))
    ctx.note(R_HYDRO, P, rel, "%s (%s MW, StYr %s in the two-year file, 2030 on the five-year grid) split into "
             "four committed tranches of %s MW with StYr %s; names %s; same availability and costs (observed "
             "pace of Georgian run-of-river additions, about 55 MW a year; an assumption on the pace)"
             % (SHP, fmt(total), old_styr, fmt(each), ", ".join(str(y) for _, y in SHP_TRANCHES),
                ", ".join(n for n, _ in SHP_TRANCHES)))
    # Hydro, Bulgaria: Batak and Dospat to storage, Aleko start year, Turnu Magurele out of the central
    for old_name, new_name in MOVED.items():
        i = _find(df, old_name)
        for f, v in MOVED_VALUES.items():
            if f != "Capex" and num(df.at[i, f]) != v:
                raise ValueError("block b4: %s %s is %s, expected %s" % (old_name, f, df.at[i, f], v))
        old_capex = df.at[i, "Capex"]
        df.at[i, g0] = new_name
        df.at[i, "tech"] = "Storage"
        df.at[i, "Capex"] = fmt(MOVED_VALUES["Capex"])
    ctx.note(R_HYDRO, P, rel, "Bulgaria_Batak_Hydro and Bulgaria_Dospat_Hydro (ReservoirHydro, 800 MW each, "
             "candidates from 2032) moved to storage rows named Bulgaria_Batak_Storage and Bulgaria_Dospat_Storage "
             "(tech Storage, fuel Water, as the Chaira rows), Status 3, StYr 2032, BuildLimitperYear 800 kept; Capex "
             "%s to %s M$/MW, the EIB cost (about EUR 900 m each, MB 24 December 2026); pumped-storage projects, EIB "
             "press release of 12 June 2024" % (old_capex, fmt(MOVED_VALUES["Capex"])))
    for g in SUNK:
        i = _find(df, g)
        old = df.at[i, "Capex"]
        df.at[i, "Capex"] = "0"
        ctx.note(R_HYDRO, P, rel, "%s: Capex %s to an explicit 0 (dam already built and paid; committed only for "
                 "its date; MB 24 December 2026)" % (g, old or "empty, so the 3.3 M$/MW default"))
    i = _find(df, ALEKO)
    if not df.at[i, "StYr"].strip():
        df.at[i, "StYr"] = str(ALEKO_STYR)
        ctx.note(R_HYDRO, P, rel, "%s: empty StYr set to %d, the StYr of Bulgaria_Peshtera_Hydro in the same Batak "
                 "cascade (EU review B4: any year before 2025; EPM already read the empty cell as existing, so no "
                 "effect on results)" % (ALEKO, ALEKO_STYR))
    i = _find(df, TURNU)
    old = df.at[i, "Status"]
    df.at[i, "Status"] = "0"
    ctx.note(R_HYDRO, P, rel, "%s (840 MW, Danube): Status %s to 0, out of the central run (MB's decision; kept "
             "for the hydro sensitivity: 420 MW in Bulgaria and 420 MW in Romania)" % (TURNU, old))

    # Cernavodă 3 and 4 capex (N1)
    nuc = _proposal(F_RO_NUC)
    for _, r in nuc.iterrows():
        if r["field"] != "Capex" or r["gen"] not in CERNAVODA:
            continue
        i = _find(df, r["gen"])
        old = df.at[i, "Capex"]
        df.at[i, "Capex"] = fmt(num(r["proposed"]))
        ctx.note(R_N1, P, rel, "%s Capex %s to %s M$/MW (SNN project page: about EUR 7 bn for units 3 and 4, "
                 "2 x 665 MW net, at 1.08 USD/EUR; %s); date unchanged" % (r["gen"], old, df.at[i, "Capex"],
                                                                            F_RO_NUC))

    # Kozloduy 7 (N2)
    bg = _proposal(F_BG_NUC)
    two_year = [num(r["proposed"]) for _, r in bg.iterrows()
                if r["gen"] == K7 and r["field"].startswith("StYr (2-year")]
    if two_year != [K7_STYR]:
        raise ValueError("block b4: %s does not give StYr %d for %s" % (F_BG_NUC, K7_STYR, K7))
    i = _find(df, K7)
    old = df.at[i, "StYr"]
    df.at[i, "StYr"] = str(K7_STYR)
    ctx.note(R_N2, P, rel, "%s StYr %s to %d, the real year of the state roadmap reported in September 2026 "
             "(units 7 and 8 in 2038 and 2039; %s); built in 2040 on the five-year grid and 2038 on the "
             "two-year grid" % (K7, old, K7_STYR, F_BG_NUC))
    j = _find(df, K8)
    old8 = df.at[j, "StYr"]
    df.at[j, "StYr"] = str(K8_STYR)
    ctx.note(R_N2, P, rel, "%s StYr %s to %d, the roadmap year: built in 2040 on both grids, as before on the "
             "five-year grid (MB 24 December 2026)" % (K8, old8, K8_STYR))

    # 2025 wind fleet (Romania)
    is_ro_wind = (df["z"] == "Romania") & (df["tech"] == "OnshoreWind")
    fleet = 0.0
    for j in df.index[is_ro_wind]:
        st, ret = num(df.at[j, "StYr"]) or 0, num(df.at[j, "RetrYr"])
        if num(df.at[j, "Status"]) == 1 and st <= 2025 and not (ret and ret <= 2025):
            fleet += num(df.at[j, "Capacity"]) or 0
    if abs(fleet - WIND_MODEL) > 1e-6:
        raise ValueError("block b4: Romanian onshore wind in service in 2025 is %s MW, expected %s"
                         % (fmt(fleet), fmt(WIND_MODEL)))
    gap = WIND_OBSERVED - fleet
    t = _find(df, WIND_TEMPLATE)
    life = int(num(df.at[t, "Life"]))
    df = _insert_after(df, WIND_ANCHOR, _copy(df, WIND_TEMPLATE, {
        g0: WIND_NEW, "StYr": "2025", "RetrYr": str(2025 + life), "Capacity": fmt(gap),
        "BuildLimitperYear": fmt(gap)}))
    ctx.note(R_WIND, P, rel, "new row %s: %s MW of onshore wind in service from 2025 (Status 1, StYr 2025, RetrYr "
             "%d), copy of %s (Life %d, O&M); Romanian wind in service %s to %s MW (Transelectrica, installed "
             "capacity on 1 January 2026), same rule as the Turkish 2025 fleet (line 2)"
             % (WIND_NEW, fmt(gap), 2025 + life, WIND_TEMPLATE, life, fmt(fleet), fmt(WIND_OBSERVED)))

    # Bulgarian battery fleet (B2)
    i = _find(df, BATT)
    cap, life_old = num(df.at[i, "Capacity"]), df.at[i, "Life"]
    df.at[i, "Capacity"] = fmt(BATT_MW)
    df.at[i, "Life"] = str(BATT_LIFE)
    df = _insert_after(df, BATT, _copy(df, BATT, {g0: BATT_NEW, "Status": "2", "StYr": "2026",
                                                  "Capacity": fmt(cap - BATT_MW)}))
    peer, copied = _battery_peer_costs(df, P)
    df.at[_find(df, BATT_NEW), "Capex"] = "0"
    ctx.note(R_B2, P, rel, "%s: Capex an explicit 0, installed in 2026 and already paid (MB 24 December 2026); "
             "fixed O&M and life as the committed peer" % BATT_NEW)
    ctx.note(R_B2, P, rel, "%s %s MW (existing, life %s) split into %s %s MW (existing, the fleet observed at the "
             "end of 2025) and %s %s MW (committed, StYr 2026, built in 2030 on the five-year grid); life %d "
             "years for both (NREL, as in Türkiye); 6.2 GW total from Mihaela's comments (checked: aligned); cost "
             "cells of the committed part from %s, the other committed battery outside Türkiye: %s"
             % (BATT, fmt(cap), life_old, BATT, fmt(BATT_MW), BATT_NEW, fmt(cap - BATT_MW), BATT_LIFE, peer,
                ", ".join(copied) if copied else "none filled there, so empty as in the parent row"))
    return df


def _storage(df, rel, ctx):
    P = "pStorageDataInput"
    df = df.copy()
    g0 = df.columns[0]

    # Bulgarian battery fleet (B2)
    i = _find(df, BATT)
    cap, mwh, life_old = num(df.at[i, "Capacity"]), num(df.at[i, "CapacityMWh"]), df.at[i, "Life"]
    df.at[i, "Capacity"] = fmt(BATT_MW)
    df.at[i, "CapacityMWh"] = fmt(BATT_MWH)
    df.at[i, "Life"] = str(BATT_LIFE)
    df = _insert_after(df, BATT, _copy(df, BATT, {g0: BATT_NEW, "Status": "2", "StYr": "2026",
                                                  "Capacity": fmt(cap - BATT_MW),
                                                  "CapacityMWh": fmt(mwh - BATT_MWH)}))
    peer, copied = _battery_peer_costs(df, P)
    k = _find(df, BATT_NEW)
    df.at[k, "Capex"] = "0"
    if "CapexMWh" in df.columns:
        df.at[k, "CapexMWh"] = "0"
    ctx.note(R_B2, P, rel, "%s: Capex and CapexMWh explicit 0, installed in 2026 and already paid (MB 24 December "
             "2026); fixed O&M, life and efficiency as the committed peer" % BATT_NEW)
    ctx.note(R_B2, P, rel, "%s %s MW and %s MWh (life %s) split into %s %s MW and %s MWh (existing, observed at the "
             "end of 2025) and %s %s MW and %s MWh (Status 2, StYr 2026); life %d; cost cells of the committed part "
             "from %s, the other committed battery outside Türkiye (block b2 gives committed rows without own values "
             "the B1 costs): %s"
             % (BATT, fmt(cap), fmt(mwh), life_old, BATT, fmt(BATT_MW), fmt(BATT_MWH), BATT_NEW,
                fmt(cap - BATT_MW), fmt(mwh - BATT_MWH), BATT_LIFE, peer,
                ", ".join(copied) if copied else "none filled there, so empty as in the parent row and the "
                                                 "Bulgarian battery defaults apply"))

    # Hydro, Bulgaria: Batak and Dospat as pumped-storage rows, Chaira as template
    c = _find(df, CHAIRA)
    hours = num(df.at[c, "CapacityMWh"]) / num(df.at[c, "Capacity"])
    rows = []
    for new_name in MOVED.values():
        mw = MOVED_VALUES["Capacity"]
        rows.append(_copy(df, CHAIRA, {
            g0: new_name, "Status": fmt(MOVED_VALUES["Status"]), "StYr": fmt(MOVED_VALUES["StYr"]), "RetrYr": "",
            "Capacity": fmt(mw), "BuildLimitperYear": fmt(MOVED_VALUES["BuildLimitperYear"]),
            "CapacityMWh": fmt(mw * hours), "Capex": fmt(MOVED_VALUES["Capex"]),
            **({"CapexMWh": "0"} if "CapexMWh" in df.columns else {})}))
    df = _insert_after(df, CHAIRA_LAST, pd.concat(rows, ignore_index=True))
    ctx.note(R_HYDRO, P, rel, "new storage rows %s, copies of %s: candidates (Status 3) from 2032, 800 MW each, "
             "%s h as Chaira (%s MWh each), Capex 1.2 M$/MW for the whole plant (EIB, about EUR 900 m each, MB 24 "
             "December 2026) with an explicit CapexMWh 0, BuildLimitperYear 800 carried from the reservoir rows, other "
             "cells empty as in the template (Bulgarian pumped-storage defaults); power and hours are not published, "
             "so these values are assumptions (EIB press release of 12 June 2024)"
             % (" and ".join(MOVED.values()), CHAIRA, fmt(hours), fmt(MOVED_VALUES["Capacity"] * hours)))
    return df


def _avail(df, rel, ctx):
    P = "pAvailability"
    df = df.copy()
    g0 = df.columns[0]
    df, gone = _drop(df, E1_ROWS + list(MOVED))
    gone_e1 = [g for g in gone if g in E1_ROWS]
    gone_moved = [g for g in gone if g in MOVED]
    if gone_e1:
        ctx.note(R_E1, P, rel, "availability rows of the removed rows dropped: %s" % ", ".join(gone_e1))
    if gone_moved:
        ctx.note(R_HYDRO, P, rel, "availability rows of %s dropped (moved to storage rows, which carry no "
                 "availability row, as Chaira)" % ", ".join(gone_moved))

    q = _hydro_q()
    added = {g: v[1] for g, v in CAU_NEW.items()}
    added.update(CAU_NEW_AVAIL)
    added.update({res: ror for ror, res in SPLIT.items()})
    counts, skipped = {"tr": 0, "cau": 0, "eu": 0}, []
    examples = {}
    for name, (label, vals) in q.items():
        if name in EU_SKIP or name in added:
            continue
        hits = df.index[df[g0] == name].tolist()
        if not hits:
            if label == "tr":
                skipped.append(name)
                continue
            raise ValueError("block b4: no availability row for %s" % name)
        i = hits[0]
        if label not in examples:
            examples[label] = "%s %s to %s" % (name, _qtext([df.at[i, c] for c in Q]), _qtext(vals))
        for c, v in zip(Q, vals):
            df.at[i, c] = _cell(df.at[i, c], v)
        counts[label] += 1
    for label, what in (("tr", "Turkish hydro rows, EPİAŞ 2018 to 2025 averages by zone"),
                        ("cau", "Georgian, Armenian and Azerbaijani hydro rows, GSE, PSRC, MTAD and Ministry of "
                                "Energy data, 2018 to 2025 means by plant or analog"),
                        ("eu", "Romanian, Bulgarian and Hungarian hydro rows, ENTSO-E 2018 to 2025 by plant or "
                               "type, final version of 24 December (Portile de Fier I 0.579 / 0.566 / 0.367 / "
                               "0.415 after the February to June 2021 unit correction)")):
        extra = ""
        if label == "tr" and skipped:
            extra = "; %d rows absent from the table (removed by another block): %s" % (len(skipped),
                                                                                        ", ".join(skipped))
        ctx.note(R_HYDRO, P, rel, "quarterly availability of %d %s (%s), for example %s%s"
                 % (counts[label], what, SOURCE_LABEL[label], examples.get(label, "none"), extra))

    # New availability rows: new generator rows, candidates without a row, tranches, 2025 wind
    new = [(g, v[1], q[g][1], "new row") for g, v in CAU_NEW.items()]
    new += [(g, anchor, q[g][1], "candidate without an availability row in v6.5, analog values")
            for g, anchor in CAU_NEW_AVAIL.items()]
    new += [(res, ror, q[res][1], "new row") for ror, res in SPLIT.items()]
    prev = SHP
    for name, _ in SHP_TRANCHES:
        if name != SHP:
            new.append((name, prev, q[SHP][1], "tranche of %s" % SHP))
            prev = name
    w = _find(df, WIND_TEMPLATE)
    new.append((WIND_NEW, WIND_ANCHOR, [df.at[w, c] for c in Q], "copy of %s" % WIND_TEMPLATE))
    for name, anchor, vals, why in new:
        if (df[g0] == name).any():
            raise ValueError("block b4: availability row %s already exists" % name)
        vals = [_cell("", v) for v in vals]
        df = _insert_after(df, anchor, _new_row(df, dict({g0: name}, **dict(zip(Q, vals)))))
        row = R_WIND if name == WIND_NEW else R_HYDRO
        ctx.note(row, P, rel, "added %s: %s (%s)" % (name, _qtext(vals), why))

    # Coal availability (Bulgaria): every row at the lignite values
    coal = _proposal(F_COAL).set_index("gen")
    lig = [fmt(num(coal.at["Bulgaria_Agg_Lignite", c])) for c in Q]
    for g in COAL_ROWS:
        i = _find(df, g)
        old = _qtext([df.at[i, c] for c in Q])
        for c, v in zip(Q, lig):
            df.at[i, c] = _cell(df.at[i, c], v)
        src = [fmt(num(coal.at[g, c])) for c in Q]
        how = "file value" if src == lig else "lignite values instead of the file's %s (heat-led CHP)" % _qtext(src)
        ctx.note(R_COAL, P, rel, "%s %s to %s, %s: best quarterly capacity factor of the Bulgarian lignite fleet "
                 "in 2018 to 2025, ENTSO-E (%s)" % (g, old, _qtext(lig), how, F_COAL))
    return df


def _trajectories(df, rel, ctx):
    out, gone = _drop(df, E1_ROWS + list(MOVED))
    if not gone:
        return None
    ctx.note(R_E1, "pCapexTrajectories", rel, "trajectory rows of the removed rows dropped: %s" % ", ".join(gone))
    return out


def _fuel(df, rel, ctx):
    P = "pFuelPrice"
    df = df.copy()
    years = [c for c in df.columns if c.strip().isdigit()]
    for country, src in (("Romania", F_RO_BIO), ("Hungary", F_HU_BIO)):
        p = _proposal(src)
        p = p[(p["country"] == country) & (p["fuel"] == "Biomass")]
        if len(p) != 1:
            raise ValueError("block b4: no biomass proposal for %s in %s" % (country, src))
        value = num(p.iloc[0]["proposed"])
        m = (df["country"] == country) & (df["fuel"] == "Biomass")
        if m.sum() != 1:
            raise ValueError("block b4: one biomass price row expected for %s" % country)
        old = sorted({num(v) for v in df.loc[m, years].values.ravel()})
        df.loc[m, years] = fmt(value)
        ctx.note(R_BIO, P, rel, "%s Biomass %s to %s $/MMBtu in every year, the Bulgarian and Turkish value (%s); "
                 "fuel cost at heat rate 12.5 from %s to %s $/MWh"
                 % (country, "/".join(fmt(v) for v in old), fmt(value), src, fmt(12.5 * old[-1]),
                    fmt(12.5 * value)))
    return df


# Biomass availability on the 2025 output (finalize: needs the generator table of the column)
@lru_cache(maxsize=None)
def _ember_bio():
    """Observed bioenergy output of the modelled countries in BIO_YEAR, TWh (Ember yearly release)."""
    df = pd.read_csv(BLACKSEA / F_EMBER, usecols=["Area", "Year", "Area type", "Electricity source",
                                                  "Generation (TWh)"])
    df = df[(df["Area type"] == "Country or economy") & (df["Year"] == BIO_YEAR)
            & (df["Electricity source"] == "Bioenergy") & df["Area"].isin(EMBER_NAME)]
    return {EMBER_NAME[a]: float(v) for a, v in zip(df["Area"], df["Generation (TWh)"])}


@lru_cache(maxsize=None)
def _zone_country_all():
    df = read_table(DATA / ZCMAP_ALL)
    zc = [c for c in df.columns if c.lower() in ("z", "zone")][0]
    cc = [c for c in df.columns if c.lower() in ("c", "country")][0]
    return dict(zip(df[zc], df[cc]))


def _bio_rows(gen):
    """Biomass generator rows by country: [(g, z, tech, status, StYr, RetrYr, capacity)]."""
    zc = _zone_country_all()
    out = {}
    for _, r in gen.iterrows():
        if r["f"] != "Biomass":
            continue
        out.setdefault(zc.get(r["z"]), []).append((r.iloc[0], r["z"], r["tech"], num(r["Status"]), num(r["StYr"]),
                                                   num(r["RetrYr"]), num(r["Capacity"]) or 0.0))
    return out


def _bio_energy(rows, custom, default):
    """Yearly energy cap (TWh) of the biomass rows in service in BIO_YEAR, custom row first, then zone default."""
    e = 0.0
    for g, z, tech, status, st, ret, cap in rows:
        if status not in (1, 2) or (st or 0) > BIO_YEAR or (ret and ret <= BIO_YEAR):
            continue
        a = custom.get(g) or default.get((z, tech, "Biomass"))
        if a is None or any(x is None for x in a):
            raise ValueError("block b4: no availability for the biomass row %s" % g)
        e += cap * sum(x * h for x, h in zip(a, BIO_HOURS)) / 1e6
    return e


def _bio_factors(custom_df, ctx):
    gen = getattr(ctx, "b4_gen", None)
    if gen is None:
        raise ValueError("block b4: the generator table must be finalized before the availability table")
    dflt = ctx.source(ctx.files["pAvailabilityDefault"])
    D = {(r.iloc[0], r["tech"], r["fuel"]): [num(r[q]) for q in Q] for _, r in dflt.iterrows()}
    C = {r.iloc[0]: [num(r[q]) for q in Q] for _, r in custom_df.iterrows()}
    obs = _ember_bio()
    k, energy = {}, {}
    for c, rows in _bio_rows(gen).items():
        if c not in obs:
            continue
        energy[c] = _bio_energy(rows, C, D)
        if energy[c] <= 0:
            continue
        k[c] = obs[c] / energy[c]
    return k, energy, obs


def finalize(param, rel, df, ctx):
    if param == "pGenDataInput":
        ctx.b4_gen = df.copy()
        return None
    if param == "pAvailability":
        return _bio_custom(df, rel, ctx)
    if param == "pAvailabilityDefault":
        return _bio_default(df, rel, ctx)
    return None


def _scale(df, i, k):
    for q in Q:
        v = num(df.at[i, q])
        if v is not None:
            df.at[i, q] = fmt(min(1.0, v * k))


def _bio_custom(df, rel, ctx):
    P = "pAvailability"
    k, energy, obs = _bio_factors(df, ctx)
    ctx.b4_bio_k = k
    df = df.copy()
    g0 = df.columns[0]
    names = {c: {row[0] for row in rows} for c, rows in _bio_rows(ctx.b4_gen).items()}
    for c in sorted(k):
        hits = df.index[df[g0].isin(names[c])].tolist()
        for i in hits:
            _scale(df, i, k[c])
        ctx.note(R_BIOAV, P, rel,
                 "%s: biomass availability x %.4f on %d custom rows (the zone defaults too, if any row uses them): "
                 "the 2025 fleet could produce %.3f TWh, Ember %d gives %.3f TWh (%s)"
                 % (c, k[c], len(hits), energy[c], BIO_YEAR, obs[c], F_EMBER))
    left = sorted(set(obs) - set(k))
    if left:
        ctx.note(R_BIOAV, P, rel, "no biomass row in the model, nothing to calibrate: %s (Ember %d: %s TWh)"
                 % (", ".join(left), BIO_YEAR, ", ".join("%s %.2f" % (c, obs[c]) for c in left)))
    return df


def _bio_default(df, rel, ctx):
    P = "pAvailabilityDefault"
    k = getattr(ctx, "b4_bio_k", None)
    if k is None:
        raise ValueError("block b4: the custom availability table must be finalized before the default table")
    zc = _zone_country_all()
    df = df.copy()
    z0 = df.columns[0]
    n = {}
    for i in df.index:
        c = zc.get(df.at[i, z0])
        if c in k and df.at[i, "tech"] == "BiomassPlant" and df.at[i, "fuel"] == "Biomass":
            _scale(df, i, k[c])
            n[c] = n.get(c, 0) + 1
    ctx.note(R_BIOAV, P, rel, "biomass zone defaults times the same factor: %s"
             % ", ".join("%s %d rows x %.4f" % (c, n[c], k[c]) for c in sorted(n)))
    return df


# Checks
def _index(df):
    return {r.iloc[0]: r for _, r in df.iterrows()} if df is not None else {}


def _avail_map(df):
    return {r.iloc[0]: [num(r[c]) for c in Q] for _, r in df.iterrows()} if df is not None else {}


def _quarter_hours(final):
    h = final.get("pHours")
    if h is None:
        return [2160.0, 2184.0, 2208.0, 2208.0]
    cols = [c for c in h.columns[2:]]
    tot = {}
    for _, r in h.iterrows():
        tot[r.iloc[0]] = tot.get(r.iloc[0], 0.0) + sum(num(r[c]) or 0 for c in cols)
    return [tot.get(c, 0.0) for c in Q]


def _zone_country(final, ctx):
    z = final.get("zcmap")
    if z is None:
        return ctx.zone_country()
    zc = [c for c in z.columns if c.lower() in ("z", "zone")][0]
    cc = [c for c in z.columns if c.lower() in ("c", "country")][0]
    return dict(zip(z[zc], z[cc]))


def _fleet(gen, avail, zc, hours, year=2025):
    """Energy (TWh) and planning-reserve credit (MW) of the hydro rows in service in the year."""
    energy, credit, missing = {}, {}, []
    for _, r in gen.iterrows():
        if r["tech"] not in HYDRO or num(r["Status"]) != 1:
            continue
        st, ret = num(r["StYr"]) or 0, num(r["RetrYr"])
        if st > year or (ret and ret <= year):
            continue
        a = avail.get(r.iloc[0])
        if a is None:
            missing.append(r.iloc[0])
            continue
        cap = num(r["Capacity"]) or 0
        key = (zc.get(r["z"]), r["tech"])
        e = cap * sum(x * h for x, h in zip(a, hours))
        energy[key] = energy.get(key, 0.0) + e / 1e6
        c = cap if r["tech"] == "ReservoirHydro" else e / sum(hours)
        credit[zc.get(r["z"])] = credit.get(zc.get(r["z"]), 0.0) + c
    return energy, credit, missing


def _twin(ctx, param):
    rel = ctx.files.get(param, "")
    twin = rel.replace("_s5", "_2y")
    return twin if "_s5" in rel and (ctx.data / twin).is_file() else rel


def _build_year(styr, years):
    later = [y for y in years if y >= styr]
    return later[0] if later else None


def checks(final, ctx):
    fails = []
    gen, st, av = final.get("pGenDataInput"), final.get("pStorageDataInput"), final.get("pAvailability")
    if gen is None or st is None or av is None:
        return ["generator, storage or availability table missing"]
    G, S, A = _index(gen), _index(st), _avail_map(av)
    zc = _zone_country(final, ctx)
    hours = _quarter_hours(final)
    years = sorted(int(num(v)) for v in final["y"].iloc[:, 0]) if final.get("y") is not None else []
    grid = "%d to %d, %d years" % (years[0], years[-1], len(years)) if years else "unknown"

    def ok(cond, good, bad):
        (ctx.check_note if cond else fails.append)(good if cond else bad)

    s = final.get("pSettings")
    commit = None
    if s is not None:
        hit = s[s[s.columns[1]] == "fCommitNextModelYear"]
        commit = num(hit.iloc[0, 2]) if not hit.empty else None
    ok(commit == 1, "fCommitNextModelYear = 1, so the rows with real years (2026, 2028, 2038) are built in the next "
       "model year (grid %s)" % grid, "fCommitNextModelYear is not 1: the rows entered at real years need it")

    # Check of the rowHydro, every country (line 17)
    q = _hydro_q()
    applied, wrong, absent = 0, [], []
    for name, (label, vals) in q.items():
        if name in EU_SKIP:
            continue
        if name not in G:
            if label != "tr":
                absent.append(name)
            continue
        a = A.get(name)
        if a is None or any(abs(x - num(v)) > 1e-9 for x, v in zip(a, vals)):
            wrong.append(name)
        else:
            applied += 1
    ok(not wrong and not absent, "hydro availability equal to the proposal files on %d rows (Türkiye, Caucasus, "
       "Romania, Bulgaria, Hungary; Turnu Magurele, Batak and Dospat excluded)" % applied,
       "hydro availability: %d rows differ from the proposals %s, %d proposal rows missing %s"
       % (len(wrong), wrong[:8], len(absent), absent[:8]))
    no_avail = [g for g, r in G.items() if r["tech"] in HYDRO and num(r["Status"]) in (1, 2, 3) and g not in A]
    ok(not no_avail, "every hydro row of status 1 to 3 (%d) has an availability row"
       % sum(1 for r in G.values() if r["tech"] in HYDRO and num(r["Status"]) in (1, 2, 3)),
       "hydro rows without availability: %s" % no_avail[:10])
    a = A.get(PDF1[0])
    ok(a is not None and all(abs(x - y) < 6e-4 for x, y in zip(a, PDF1[1])),
       "%s at %s (2021 unit error corrected)" % (PDF1[0], _qtext([fmt(x) for x in a or []])),
       "%s availability is %s, expected %s" % (PDF1[0], a, PDF1[1]))

    gen0 = ctx.source(_twin(ctx, "pGenDataInput"))
    av0 = _avail_map(ctx.source(ctx.files.get("pAvailability")))
    e0, c0, _ = _fleet(gen0, av0, zc, hours)
    e1, c1, missing = _fleet(gen, A, zc, hours)
    ok(not missing, "every hydro row in service in 2025 has an availability row",
       "hydro rows in service in 2025 without availability: %s" % missing)
    for key, (target, tol) in ENERGY_2025.items():
        v, v0 = e1.get(key, 0.0), e0.get(key, 0.0)
        ok(abs(v - target) <= tol, "hydro energy of the 2025 fleet, %s %s: %.2f to %.3f TWh (target %s)"
           % (key[0], key[1], v0, v, fmt(target)),
           "hydro energy of the 2025 fleet, %s %s: %.3f TWh, target %s (tolerance %s)"
           % (key[0], key[1], v, fmt(target), fmt(tol)))
    eq, _, _ = _fleet(gen, A, zc, EQUAL_QUARTERS)
    ok(abs(eq.get(("Turkiye", "ROR"), 0.0) - 18.6) <= 0.05 and abs(eq.get(("Turkiye", "ReservoirHydro"), 0.0) - 51.9)
       <= 0.05, "Turkish hydro of the 2025 fleet at 2,190 hours a quarter, the count of the row: run of river %.2f, "
       "reservoirs %.2f TWh (row 18.6 and 51.9)" % (eq.get(("Turkiye", "ROR"), 0.0),
                                                    eq.get(("Turkiye", "ReservoirHydro"), 0.0)),
       "Turkish hydro at 2,190 hours a quarter: %.3f and %.3f TWh, row 18.6 and 51.9"
       % (eq.get(("Turkiye", "ROR"), 0.0), eq.get(("Turkiye", "ReservoirHydro"), 0.0)))
    ro = e1.get(("Romania", "ROR"), 0.0) + e1.get(("Romania", "ReservoirHydro"), 0.0)
    ro0 = e0.get(("Romania", "ROR"), 0.0) + e0.get(("Romania", "ReservoirHydro"), 0.0)
    ok(abs(ro - ROMANIA_TOTAL[0]) <= ROMANIA_TOTAL[1], "Romanian hydro of the 2025 fleet %.2f to %.3f TWh (row "
       "15.63)" % (ro0, ro), "Romanian hydro of the 2025 fleet %.3f TWh, row 15.63" % ro)
    d = c1.get("Romania", 0.0) - c0.get("Romania", 0.0)
    ok(0.79e3 <= d <= 0.89e3, "Romanian hydro planning-reserve credit in 2025 %.0f to %.0f MW (+%.0f MW; row: "
       "about 0.84 GW, reservoir credit 1, run of river at its mean output)" % (c0["Romania"], c1["Romania"], d),
       "Romanian hydro credit change %.0f MW, row about 840" % d)

    def val(g, f, table=None):
        r = (table or G).get(g)
        return None if r is None else num(r[f])

    struct = [
        ("Georgia_Kirnati_ROR", "Capacity", 51.22), (SMALL_GE, "Capacity", SMALL_GE_MW),
        ("Georgia_ROR_Commissioned_2024_2025", "Capacity", 115.6),
        ("Georgia_ROR_Commissioned_2024_2025", "StYr", 2025),
        ("Georgia_Bakhvi2b_Cand", "Status", 1), ("Georgia_Bakhvi2b_Cand", "StYr", 2026),
        ("Armenia_SmallHydro", "Capacity", 385.3), ("AzerbaijanMain_SmallHydro_AGG", "Capacity", 371.1),
        ("AzerbaijanMain_SmallHydro_AGG", "Status", 1),
        ("Azerbaijan_Khudafarin_Khoda_Afa_ReservoirHydro", "Status", 2),
        ("Azerbaijan_Khudafarin_Khoda_Afa_ReservoirHydro", "StYr", 2030),
        ("Azerbaijan_Gyz_Galasy_ReservoirHydro", "Status", 2), ("Azerbaijan_Gyz_Galasy_ReservoirHydro", "StYr", 2030),
        ("Nakhchivan_Arpachay_ReservoirHydro", "Capacity", 68.4),
        ("R-Hydro", "Capacity", 982), ("R-Hydro_Res", "Capacity", 918),
        ("R-Hydro_ext", "Capacity", 982), ("R-Hydro_Res_ext", "Capacity", 918),
        (TURNU, "Status", 0), (ALEKO, "StYr", ALEKO_STYR),
    ]
    bad = ["%s %s = %s (expected %s)" % (g, f, val(g, f), fmt(v)) for g, f, v in struct if val(g, f) != v]
    ok(not bad, "hydro structure: Kirnati 51.22 MW, Georgian small hydro 259 MW, new Georgian row 115.6 MW (2025), "
       "Bakhvi 2b existing from 2026, Armenian small hydro 385.3 MW, new Azerbaijani small hydro 371.1 MW, "
       "Khudafarin and Gyz Galasy committed 2030, Nakhchivan 68.4 MW, R-Hydro 982 + 918 MW (and _ext), Turnu "
       "Magurele Status 0, Aleko StYr %d" % ALEKO_STYR, "hydro structure: %s" % bad)
    retag_bad = [g for g in RETAG if G.get(g) is None or G[g]["tech"] != "ReservoirHydro"]
    split_bad = [r for r in SPLIT.values() if G.get(r) is None or G[r]["tech"] != "ReservoirHydro"]
    ok(not retag_bad and not split_bad, "Romanian re-tags: %d rows ReservoirHydro, R-Hydro_Res and R-Hydro_Res_ext "
       "ReservoirHydro" % len(RETAG), "Romanian tags wrong: %s %s" % (retag_bad, split_bad))
    tr = [(n, val(n, "StYr"), val(n, "Capacity"), val(n, "Status")) for n, _ in SHP_TRANCHES]
    good = all(t[1] == y and abs((t[2] or 0) - 137.25) < 1e-9 and t[3] == 2 for t, (_, y) in zip(tr, SHP_TRANCHES))
    ok(good and all(A.get(n) is not None and A.get(n) == A.get(SHP) for n, _ in SHP_TRANCHES),
       "%s: 4 committed tranches of 137.25 MW (549 MW), StYr 2028, 2030, 2032, 2036, built in %s on this grid"
       % (SHP, ", ".join(str(_build_year(y, years)) for _, y in SHP_TRANCHES)),
       "%s tranches wrong: %s" % (SHP, tr))
    cand = [g for g in CAU_NEW_AVAIL if g not in A]
    ok(not cand, "availability rows added for %s (analog values)" % ", ".join(CAU_NEW_AVAIL),
       "candidates still without availability: %s" % cand)
    moved_bad = []
    for old_name, new_name in MOVED.items():
        for table, label in ((G, "generator"), (S, "storage"), (A, "availability")):
            if old_name in table:
                moved_bad.append("%s still in the %s table" % (old_name, label))
        if new_name in A:
            moved_bad.append("%s has an availability row" % new_name)
        r, g = S.get(new_name), G.get(new_name)
        if r is None or g is None or g["tech"] != "Storage" or num(r["Capacity"]) != 800 or \
                num(r["CapacityMWh"]) != 6800 or num(r["Status"]) != 3 or num(r["StYr"]) != 2032 or \
                num(g["Capacity"]) != 800 or num(r["BuildLimitperYear"]) != 800:
            moved_bad.append("%s storage or generator row wrong" % new_name)
        elif num(r["Capex"]) != MOVED_VALUES["Capex"] or num(g["Capex"]) != MOVED_VALUES["Capex"] or \
                ("CapexMWh" in r.index and (r["CapexMWh"] == "" or num(r["CapexMWh"]) != 0)):
            moved_bad.append("%s capex %s / %s, CapexMWh %s" % (new_name, r["Capex"], g["Capex"],
                                                              r.get("CapexMWh", "")))
    ok(not moved_bad, "Batak and Dospat: storage rows of 800 MW and 6,800 MWh (8.5 h), candidates from 2032, Capex "
       "1.2 M$/MW and an explicit CapexMWh 0 (EIB), in the generator and storage tables, no reservoir or "
       "availability row left", "Batak and Dospat: %s" % moved_bad)
    sunk_bad = [g for g in SUNK if g not in G or G[g]["Capex"] == "" or num(G[g]["Capex"]) != 0]
    ok(not sunk_bad, "Khudafarin and Gyz Galasy dams: explicit Capex 0 (already built)",
       "dams without an explicit Capex 0: %s" % sunk_bad)

    # Check of the rowBiomass fuel in Romania and Hungary (F1)
    fp = final.get("pFuelPrice")
    if fp is None:
        fails.append("pFuelPrice missing")
    else:
        years_fp = [c for c in fp.columns if c.strip().isdigit()]
        res = {}
        for country in ("Romania", "Hungary", "Bulgaria", "Turkiye"):
            m = (fp["country"] == country) & (fp["fuel"] == "Biomass")
            res[country] = sorted({num(v) for v in fp.loc[m, years_fp].values.ravel()})
        ok(res["Romania"] == [5.0] and res["Hungary"] == [5.0], "biomass fuel 5 $/MMBtu in every year in Romania "
           "and Hungary (fuel cost 62.5 $/MWh at heat rate 12.5, 115 and 620 MW); Bulgaria %s and Türkiye %s"
           % ("/".join(fmt(v) for v in res["Bulgaria"]), "/".join(fmt(v) for v in res["Turkiye"])),
           "biomass fuel prices: %s" % res)

    # Check of the rowCernavodă 3 and 4 capex (N1)
    capex = [val(g, "Capex") for g in CERNAVODA]
    caps = [val(g, "Capacity") for g in CERNAVODA]
    ok(capex == [5.7, 5.7], "Cernavoda-3 and Cernavoda-4 Capex 5.7 M$/MW (2 x 665 MW): overnight cost %.2f bn$ "
       "lower than at 7.857 (row: about 2.9)" % (sum(caps) * (7.85714286 - 5.7) / 1e3),
       "Cernavodă capex %s" % capex)

    # Check of the rowClean-up (E1)
    traj = _index(final.get("pCapexTrajectories"))
    left = [(g, t) for g in E1_ROWS for t, tab in (("generator", G), ("availability", A), ("trajectory", traj),
                                                    ("storage", S)) if g in tab]
    ok(not left, "Romanian clean-up: %s absent from the generator, availability, trajectory and storage tables"
       % ", ".join(E1_ROWS), "E1 rows left: %s" % left)

    # Check of the row2025 wind fleet
    wind = 0.0
    for r in G.values():
        st_, ret = num(r["StYr"]) or 0, num(r["RetrYr"])
        if r["z"] == "Romania" and r["tech"] == "OnshoreWind" and num(r["Status"]) == 1 and st_ <= 2025 and \
                not (ret and ret <= 2025):
            wind += num(r["Capacity"]) or 0
    ok(abs(wind - WIND_OBSERVED) < 1e-6 and A.get(WIND_NEW) == A.get(WIND_TEMPLATE),
       "Romanian onshore wind in service in 2025: %s MW (2,860 + %s), new row at the availability of %s (%s)"
       % (fmt(wind), fmt(val(WIND_NEW, "Capacity")), WIND_TEMPLATE, fmt((A.get(WIND_NEW) or [None])[0])),
       "Romanian wind in service in 2025 %s MW, expected 3,136" % fmt(wind))

    # Check of the rowKozloduy 7 (N2)
    k8_ok = K8 in G and val(K8, "StYr") == K8_STYR
    ok(val(K7, "StYr") == K7_STYR and val(K7, "Status") == 2 and k8_ok,
       "%s StYr 2038, built in %s on this grid; %s StYr %s (roadmap), built in %s"
       % (K7, _build_year(K7_STYR, years), K8, fmt(val(K8, "StYr")), _build_year(val(K8, "StYr") or 0, years)),
       "Kozloduy: unit 7 StYr %s, unit 8 StYr %s" % (val(K7, "StYr"), val(K8, "StYr")))

    # Check of the rowBulgarian battery fleet (B2)
    b_bad = []
    for g, status, styr, mw, mwh in ((BATT, 1, None, BATT_MW, BATT_MWH), (BATT_NEW, 2, 2026, 5200.0, 16865.5)):
        for table, label in ((G, "generator"), (S, "storage")):
            r = table.get(g)
            if r is None:
                b_bad.append("%s missing from the %s table" % (g, label))
                continue
            if num(r["Capacity"]) != mw or num(r["Status"]) != status or num(r["Life"]) != BATT_LIFE or \
                    (styr and num(r["StYr"]) != styr):
                b_bad.append("%s %s row: %s MW, Status %s, Life %s" % (g, label, r["Capacity"], r["Status"],
                                                                         r["Life"]))
        if S.get(g) is not None and num(S[g]["CapacityMWh"]) != mwh:
            b_bad.append("%s %s MWh" % (g, S[g]["CapacityMWh"]))
    tot_mw = sum(val(g, "Capacity", S) or 0 for g in (BATT, BATT_NEW))
    tot_mwh = sum(val(g, "CapacityMWh", S) or 0 for g in (BATT, BATT_NEW))
    ok(not b_bad and tot_mw == 6200 and abs(tot_mwh - 19365.5) < 1e-6,
       "Bulgarian batteries: %s 1,000 MW and 2,500 MWh existing, %s 5,200 MW and 16,865.5 MWh committed 2026 "
       "(built in %s on this grid), life 15, total 6,200 MW and 19,365.5 MWh as in v6.5"
       % (BATT, BATT_NEW, _build_year(2026, years)), "Bulgarian batteries: %s, total %s MW %s MWh"
       % (b_bad, fmt(tot_mw), fmt(tot_mwh)))
    p_bad, peers = [], []
    for table, param in ((S, "pStorageDataInput"), (G, "pGenDataInput")):
        peer = next((g for g, r in table.items() if g != BATT_NEW and r["tech"] == "Storage" and r["f"] == "Battery"
                     and str(r["Status"]).strip() == "2" and r["z"] in BATT_PEERS), None)
        peers.append(peer)
        mine = table.get(BATT_NEW)
        if peer is None or mine is None:
            continue
        for c in BATT_COST[param]:
            if c in ("Capex", "CapexMWh"):
                if c in mine.index and (mine[c] == "" or num(mine[c]) != 0):
                    p_bad.append("%s %s %s instead of an explicit 0 (already paid)" % (param, c, mine[c]))
                continue
            if c in mine.index and num(table[peer][c]) != num(mine[c]):
                p_bad.append("%s %s %s against %s %s" % (param, c, mine[c], peer, table[peer][c]))
    r = S.get(BATT_NEW)
    if r is not None and num(r["Capex"]) is not None:
        cost = "overnight %.2f bn$ before the capex path (%s M$/MW and %s $/kWh)" % (
            (num(r["Capex"]) * num(r["Capacity"]) + (num(r["CapexMWh"]) or 0) * num(r["CapacityMWh"]) / 1e3) / 1e3,
            r["Capex"], r["CapexMWh"] or "0")
    else:
        cost = "cells empty, so the Bulgarian battery defaults of the storage default table apply"
    ok(not p_bad, "%s: Capex and CapexMWh explicit 0 (already paid), other cost cells equal to those of %s "
       "(committed battery outside Türkiye): %s" % (BATT_NEW, peers[0], cost),
       "%s cost cells: %s" % (BATT_NEW, p_bad))

    # Check of the rowCoal availability (Bulgaria)
    target = [0.78, 0.58, 0.57, 0.74]
    c_bad = [g for g in COAL_ROWS if A.get(g) != target]
    mw = sum(val(g, "Capacity") or 0 for g in COAL_ROWS)
    ok(not c_bad, "Bulgarian coal: the six rows at 0.78 / 0.58 / 0.57 / 0.74 (hard coal rows at the lignite "
       "values), %s MW, at most %.1f TWh a year" % (fmt(mw), mw * sum(x * h for x, h in zip(target, hours)) / 1e6),
       "Bulgarian coal availability differs on %s" % c_bad)

    # Check of the row Biomass availability on the 2025 output
    dflt = final.get("pAvailabilityDefault")
    if dflt is None:
        fails.append("pAvailabilityDefault missing from the final tables")
    else:
        Dm = {(r.iloc[0], r["tech"], r["fuel"]): [num(r[q]) for q in Q] for _, r in dflt.iterrows()}
        obs = _ember_bio()
        rows = _bio_rows(gen)
        done, b_bad = [], []
        for c in sorted(rows):
            if c not in obs:
                continue
            e = _bio_energy(rows[c], A, Dm)
            (done if abs(e - obs[c]) <= 0.005 * obs[c] else b_bad).append("%s %.3f TWh (Ember %.3f)" % (c, e, obs[c]))
        over = [g for c in rows for g, *_ in rows[c] if A.get(g) and max(A[g]) > 1 + 1e-9]
        ok(done and not b_bad and not over, "biomass 2025 energy cap equal to the observed output: %s"
           % "; ".join(done), "biomass 2025 energy cap off: %s; availability above 1: %s" % (b_bad, over))
    return fails
