"""
v6.3 inputs on the five year grid: 14 new input files and one scenario file of 32 columns, built from v6.2.

    python tools/build_v63.py              write the files, then check them against their v6.2 parents
    python tools/build_v63.py --check      check only

Generator files (three v6.2 parents: Int, Int GeorgiaPolicy, Ext; Ext has no RO, BG or HU zone)
  supply/pGenDataInput_v63_s5.csv            from supply/pGenDataInput_v62_s5.csv
  supply/pGenDataInput_v63_s5_gepolicy.csv   from supply/pGenDataInput_v62_s5_gepolicy.csv
  supply/pGenDataInput_v63_s5_ext.csv        from supply/pGenDataInput_v62_s5_ext.csv
  Romania (Int files only):
    removed: Doicesti (no decision), Generic OCGT + CCS (heat rate 6.8 below the CCGT + CCS row), Crucea North
             (duplicate of Crucea Nord, same plant, same 108 MW; the two rows differ only in capex, unused for
             an existing plant)
    Cernavoda-3 and Cernavoda-4 at 665 MW net (Capacity, BuildLimitperYear, UnitSize)
    Blackstone (500 MW onshore wind) from committed to candidate
    solar fleet at the 9.0 GW installed in 2025: Romania_PV_2026, PV_INECP_1 and PV_INECP_2 become existing
    from 2025, plus one new existing row Romania_PV_installed_2025 for the rest
    Generic Solar Fixed opens in 2026 instead of 2033
  VRE build ceilings, MW a year, on the candidate rows that build at a yearly pace (BuildLimitperYear below
  Capacity), scaled by one factor per country and family so that the rows that can build sum to the ceiling.
  Named one shot projects keep their size. Offshore wind counts in the wind ceiling in Romania only.
    wind   RO 550, BG 220, HU 110, GE 130, AZ 270, TR 1,900
    solar  RO 1,020, BG 390, HU 300, GE 140, AZ 290, AM 100, TR 4,700
  GEC hubs: the five hub rows (full 2040 size from 2032) become 14 candidate tranches, one per step of the
  hub ramp of supply/pGenDataInput_v62_s5_gechubs.csv (2032, 2036, 2040), each a ceiling on what can be built.

Demand
  load/pDemandForecast_v63.csv   Bulgaria energy on the CCDR net zero path rebased on 2025 (36.5, 37.6, 39.7,
  43.6 TWh in 2025, 2030, 2035, 2040, linear between, v6 growth after 2040), peak scaled by the same ratio.

Borders (MW, TYNDP 2026 reference grid; RO-HU and HU-RO given as RO to HU / HU to RO)
  central, pTransferLimit_robg_{base,bssc,geco,onland2r}_hvdc_v63.csv and pExtTransferLimit_robg_v63.csv:
    RO-HU 1,000 / 1,000 to 2029, 2,650 / 1,450 in 2030 to 2034, 3,700 / 3,600 from 2035
    RO-BG 1,900 / 1,900 to 2029, then RO to BG 2,100 and BG to RO 2,200
    RO-RS 900 / 900 to 2029, then RO to RS 2,650 and RS to RO 2,250
  GECO adds the GEC leg Constanta to Albertirsa (TYNDP 2026 P1248) from 2032: RO to HU +2,000, HU to RO +1,050.
  T24 variant (v6.2 borders): v6.2 files for Base and BSSC; pTransferLimit_robg_geco_t24_hvdc_v63.csv is the
    v6.2 GECO file plus the leg.
  Fixed variant (2025 values held flat): pTransferLimit_robg_{base,bssc,geco}_fixed_hvdc_v63.csv with RO-HU
    1,000 / 1,000 and RO-BG 1,900 / 1,900 every year (GECO plus the leg), and pExtTransferLimit_robg_v63_fixed.csv
    with RO-RS 900 / 900, BG-RS 380 / 380, BG-GR 1,200 / 1,000 (export / import), RO-MD 315 / 82,
    HU-SK 1,800 / 2,513, HU-RS 700 / 800 every year. Ukraine borders keep the central path.

scenarios_v63.csv, 32 columns, each a v6.2 column with its files swapped
  wave 1 (14): Int_{Base,BSSC,GECO,Onland2R}_v63_5y, Int_{Base,BSSC,GECO}_T24_v63_5y,
               Int_{Base,BSSC,GECO}_Fixed_v63_5y, Ext_{Base,BSSC,GECO,Onland2R}_v63_5y
  wave 2 (18): Int_{Base,BSSC,GECO}_{GeorgiaPolicy,WorldGasHigh,WorldGasLow,EU24NT}_v63_5y,
               Ext_{Base,BSSC,GECO}_{EUCBAM,EU24NT}_v63_5y
  Int columns swap pGenDataInput, pDemandForecast, pTransferLimit and pExtTransferLimit; Ext columns swap
  pGenDataInput only.
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "epm" / "input" / "data_blacksea"
YEARS = list(range(2024, 2054))
G, Z, TECH, F, STATUS, STYR, RETR, CAP, BL, LIFE = range(10)
CAPEX, UNIT = 14, 18
VRE = ("PV", "OnshoreWind", "OffshoreWind")

# ---------------------------------------------------------------- generator files
GEN = [  # v6.3 file, v6.2 parent, holds the RO BG HU zones
    ("supply/pGenDataInput_v63_s5.csv", "supply/pGenDataInput_v62_s5.csv", True),
    ("supply/pGenDataInput_v63_s5_gepolicy.csv", "supply/pGenDataInput_v62_s5_gepolicy.csv", True),
    ("supply/pGenDataInput_v63_s5_ext.csv", "supply/pGenDataInput_v62_s5_ext.csv", False),
]
HUB_SRC = "supply/pGenDataInput_v62_s5_gechubs.csv"
HUB_OLD = ["GEC_AZ_PV_Hub", "GEC_AZ_OnshoreWind_Hub", "GEC_AZ_OffshoreWind_Hub", "GEC_GE_PV_Hub",
           "GEC_GE_OnshoreWind_Hub"]
RO_DROP = ["Doicești", "Generic OCGT + CCS", "Crucea North"]
RO_SET = [  # row, {column: (v6.2 value, v6.3 value)}
    ("Cernavoda-3", {CAP: ("720", "665"), BL: ("720", "665"), UNIT: ("720", "665")}),
    ("Cernavoda-4", {CAP: ("720", "665"), BL: ("720", "665"), UNIT: ("720", "665")}),
    ("Blackstone", {STATUS: ("2", "3")}),
    ("Romania_PV_2026", {STATUS: ("2", "1"), STYR: ("2030", "2025")}),
    ("PV_INECP_1", {STATUS: ("2", "1"), STYR: ("2030", "2025")}),
    ("PV_INECP_2", {STATUS: ("2", "1"), STYR: ("2030", "2025")}),
    ("Generic Solar Fixed", {STYR: ("2033", "2026")}),
]
RO_PV_FLOOR, RO_PV_NEW, RO_PV_AFTER = 9000.0, "Romania_PV_installed_2025", "Romania_Rooftop_PV"
RO_PV_NEW_TAIL = ["47", "", "0", "0", "0", "1.3", "20000", "0", "5", "", ""]  # Life to MinGen, as Romania_Rooftop_PV

TR_ZONES = ["WestMed", "WestAna", "EastMed", "EastAna", "SouthEast", "NorthWest", "CenterAna", "CenterBlack", "Trakia"]
ZONES = {"RO": ["Romania"], "BG": ["Bulgaria"], "HU": ["Hungary"], "GE": ["Georgia"], "AM": ["Armenia"],
         "AZ": ["AzerbaijanMain", "Nakhchivan"], "TR": TR_ZONES}
RO_WIND = ["Generic Onshore Wind%s" % s for s in ("Low1", "Low2", "Low3", "Med1", "Med2", "Med3", "High1",
                                                  "High2_2026", "High2_2027")]
RO_WIND += ["Generic Offshore Wind Fixed", "Generic Offshore Wind Floating"]
TR_WIND = ["%s_Agg_Onshore_Cand" % z for z in TR_ZONES if z != "CenterBlack"] + ["CenterBlack_Agg_Oshore_Cand"]
TR_PV = ["%s_PV_Cand2025" % z for z in TR_ZONES]
CAPS = [  # country, family, MW a year, rows
    ("RO", "wind", 550, RO_WIND),
    ("BG", "wind", 220, ["Generic_Wind_Bulgaria"]),
    ("HU", "wind", 110, ["Generic_Wind_Hungary"]),
    ("GE", "wind", 130, ["Georgia_Wind_Cand"]),
    ("AZ", "wind", 270, ["AzerbaijanMain_Wind_Generic", "Nakhchivan_Wind_Generic",
                         "Azerbaijan_Absheron-Garadagh_OnshoreWind"]),
    ("TR", "wind", 1900, TR_WIND),
    ("RO", "solar", 1020, ["Generic Solar Fixed"]),
    ("BG", "solar", 390, ["Generic_Solar_Bulgaria"]),
    ("HU", "solar", 300, ["Generic_Solar_Hungary"]),
    ("GE", "solar", 140, ["Georgia_PV_Cand"]),
    ("AZ", "solar", 290, ["AzerbaijanMain_PV_Generic", "Nakhchivan_PV_Generic"]),
    ("AM", "solar", 100, ["Armenia_PV_Cand"]),
    ("TR", "solar", 4700, TR_PV),
]
OUTSIDE = ["AzerbaijanMain_Offshore_Generic", "Offshore_Trakia_Cand2030", "Offshore_WestAna_Cand2030",
           "Offshore_NorthWestAna_Cand2030",  # paced offshore candidates left outside the wind ceilings
           "Armenia_Wind_Cand"]  # no Armenian wind ceiling in the list chosen on 2026-11-30 (500 MW in all)

# ---------------------------------------------------------------- demand
DEM_SRC, DEM_OUT = "load/pDemandForecast_v6.csv", "load/pDemandForecast_v63.csv"
K_BG = 36.5 / 32.63
BG_PATH = {2025: 36500.0, 2030: 33650 * K_BG, 2035: 35450 * K_BG, 2040: 38940 * K_BG}  # GWh

# ---------------------------------------------------------------- borders
LEG_FROM, LEG = 2032, {("Romania", "Hungary"): 2000.0, ("Hungary", "Romania"): 1050.0}


def step(*pts):
    """Value by year from (first year, value) pairs."""
    def f(y, old):
        v = None
        for y0, val in pts:
            if y >= y0:
                v = val
        return float(v)
    return f


def keep(y, old):
    return old


def flat(v):
    return lambda y, old: float(v)


def plus_leg(pair, fn):
    return lambda y, old: fn(y, old) + (LEG[pair] if y >= LEG_FROM else 0.0)


CENTRAL = {("Romania", "Hungary"): step((2024, 1000), (2030, 2650), (2035, 3700)),
           ("Hungary", "Romania"): step((2024, 1000), (2030, 1450), (2035, 3600)),
           ("Romania", "Bulgaria"): step((2024, 1900), (2030, 2100)),
           ("Bulgaria", "Romania"): step((2024, 1900), (2030, 2200))}
FIXED = {("Romania", "Hungary"): flat(1000), ("Hungary", "Romania"): flat(1000),
         ("Romania", "Bulgaria"): flat(1900), ("Bulgaria", "Romania"): flat(1900)}
T24 = {("Romania", "Hungary"): keep, ("Hungary", "Romania"): keep}


def with_leg(rules):
    out = dict(rules)
    for pair in LEG:
        out[pair] = plus_leg(pair, rules.get(pair, keep))
    return out


TL = "trade/pTransferLimit_robg_%s_hvdc_%s.csv"
TRANSFER = [  # v6.3 file, v6.2 parent, rules by (z, z2)
    (TL % ("base", "v63"), TL % ("base", "v62"), CENTRAL),
    (TL % ("bssc", "v63"), TL % ("bssc", "v62"), CENTRAL),
    (TL % ("geco", "v63"), TL % ("geco", "v62"), with_leg(CENTRAL)),
    (TL % ("onland2r", "v63"), TL % ("onland2r", "v62"), CENTRAL),
    (TL % ("geco_t24", "v63"), TL % ("geco", "v62"), with_leg(T24)),
    (TL % ("base_fixed", "v63"), TL % ("base", "v62"), FIXED),
    (TL % ("bssc_fixed", "v63"), TL % ("bssc", "v62"), FIXED),
    (TL % ("geco_fixed", "v63"), TL % ("geco", "v62"), with_leg(FIXED)),
]
EXT_V62 = "trade/pExtTransferLimit_robg_v62.csv"
EXT_CENTRAL = {("Romania", "Serbia", "Export"): step((2024, 900), (2030, 2650)),
               ("Romania", "Serbia", "Import"): step((2024, 900), (2030, 2250))}
EXT_FIXED = {("Romania", "Serbia", "Export"): flat(900), ("Romania", "Serbia", "Import"): flat(900),
             ("Bulgaria", "Serbia", "Export"): flat(380), ("Bulgaria", "Serbia", "Import"): flat(380),
             ("Bulgaria", "Greece", "Export"): flat(1200), ("Bulgaria", "Greece", "Import"): flat(1000),
             ("Romania", "Moldova", "Export"): flat(315), ("Romania", "Moldova", "Import"): flat(82),
             ("Hungary", "Slovakia", "Export"): flat(1800), ("Hungary", "Slovakia", "Import"): flat(2513),
             ("Hungary", "Serbia", "Export"): flat(700), ("Hungary", "Serbia", "Import"): flat(800)}
EXT_FLAT_KEPT = [("Hungary", "Austria"), ("Hungary", "Croatia"), ("Hungary", "Slovenia"), ("Bulgaria", "NorthMacedonia"),
                 ("Hungary", "Ukraine")]  # already flat in v6.2, so already at their 2025 value
EXT = [("trade/pExtTransferLimit_robg_v63.csv", EXT_V62, EXT_CENTRAL),
       ("trade/pExtTransferLimit_robg_v63_fixed.csv", EXT_V62, EXT_FIXED)]

# ---------------------------------------------------------------- scenarios
SCEN_OUT = "scenarios_v63.csv"
CASES3, CASES4 = ("Base", "BSSC", "GECO"), ("Base", "BSSC", "GECO", "Onland2R")
GEN_MAP = {parent: new for new, parent, _ in GEN}
EXT_MAP = {"central": "trade/pExtTransferLimit_robg_v63.csv", "t24": EXT_V62,
           "fixed": "trade/pExtTransferLimit_robg_v63_fixed.csv"}


def tl_new(parent, variant):
    case = parent.split("_robg_")[1].split("_hvdc_")[0]
    if variant == "central":
        return TL % (case, "v63")
    if variant == "t24":
        return TL % ("geco_t24", "v63") if case == "geco" else parent
    return TL % (case + "_fixed", "v63")


def columns():
    """(v6.3 column, v6.2 scenario file, v6.2 column, scope, border variant, wave)"""
    cols = []
    for c in CASES4:
        cols.append(("Int_%s_v63_5y" % c, "scenarios_v62.csv", "Int_%s_v62_5y" % c, "Int", "central", 1))
    for v, tag in (("t24", "T24"), ("fixed", "Fixed")):
        for c in CASES3:
            cols.append(("Int_%s_%s_v63_5y" % (c, tag), "scenarios_v62.csv", "Int_%s_v62_5y" % c, "Int", v, 1))
    for c in CASES4:
        cols.append(("Ext_%s_v63_5y" % c, "scenarios_v62.csv", "Ext_%s_v62_5y" % c, "Ext", None, 1))
    for s, f in (("GeorgiaPolicy", 2), ("WorldGasHigh", 1), ("WorldGasLow", 1), ("EU24NT", 2)):
        for c in CASES3:
            cols.append(("Int_%s_%s_v63_5y" % (c, s), "scenarios_v62_screen%d.csv" % f, "Int_%s_%s_v62_5y" % (c, s),
                         "Int", "central", 2))
    for s, f in (("EUCBAM", 1), ("EU24NT", 2)):
        for c in CASES3:
            cols.append(("Ext_%s_%s_v63_5y" % (c, s), "scenarios_v62_screen%d.csv" % f, "Ext_%s_%s_v62_5y" % (c, s),
                         "Ext", None, 2))
    return cols


# ---------------------------------------------------------------- helpers
def die(msg):
    sys.exit("STOP: " + msg)


def read(rel):
    raw = (DATA / rel).read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    ls = raw.decode("utf-8-sig").splitlines(keepends=True)
    eol = "\r\n" if ls[0].endswith("\r\n") else "\n"
    if any(not x.endswith(eol) for x in ls[:-1]):
        die("%s: mixed line ends" % rel)
    return ls, bom, eol


def encode(ls, bom):
    return (b"\xef\xbb\xbf" if bom else b"") + "".join(ls).encode("utf-8")


def fields(line):
    return line.rstrip("\r\n").split(",")


def num(s):
    return float(s) if s.strip() else 0.0


def fmt1(v):
    s = "%.1f" % round(v, 1)
    return s[:-2] if s.endswith(".0") else s


def index(ls, rel):
    idx = {}
    for i, x in enumerate(ls[1:], 1):
        name = fields(x)[G]
        if name in idx:
            die("%s: row %s twice" % (rel, name))
        idx[name] = i
    return idx


# ---------------------------------------------------------------- builders
def build_gen(new, parent, robghu):
    ls, bom, eol = read(parent)
    if any('"' in x for x in ls):
        die("%s: quoted field, the row editor splits on commas" % parent)
    rows = [fields(x) for x in ls]
    width = len(rows[0])
    idx = index(ls, parent)
    edits = {}  # name -> new field list, or None to drop

    def row(name):
        if name not in idx:
            die("%s: row %s missing" % (parent, name))
        return list(edits.get(name) or rows[idx[name]])

    if robghu:
        north, nord = rows[idx["Crucea North"]], rows[idx["Crucea Nord"]]
        if [v for j, v in enumerate(north) if j not in (G, CAPEX)] != [v for j, v in enumerate(nord) if j not in (G, CAPEX)]:
            die("Crucea North and Crucea Nord differ beyond the name and the capex")
        for name in RO_DROP:
            row(name)
            edits[name] = None
        for name, changes in RO_SET:
            r = row(name)
            for j, (old, val) in changes.items():
                if r[j] != old:
                    die("%s %s column %d is %s, expected %s" % (parent, name, j, r[j], old))
                r[j] = val
            edits[name] = r
        exist = sum(num(r[CAP]) for r in rows[1:] if r[Z] == "Romania" and r[TECH] == "PV" and r[STATUS] == "1"
                    and int(r[STYR]) <= 2025 and (not r[RETR].strip() or int(r[RETR]) > 2025))
        moved = sum(num(rows[idx[n]][CAP]) for n in ("Romania_PV_2026", "PV_INECP_1", "PV_INECP_2"))
        add = RO_PV_FLOOR - exist - moved
        if abs(exist - 6138.5) > 0.05 or abs(add - 747.0) > 0.05:
            die("Romanian solar: existing %.1f, moved %.1f, top up %.1f (expected 6138.5 and 747)" % (exist, moved, add))
        if RO_PV_NEW in idx:
            die("%s already has %s" % (parent, RO_PV_NEW))
        pv_new = [RO_PV_NEW, "Romania", "PV", "Solar", "1", "2025", "2060", fmt1(add), fmt1(add)] + RO_PV_NEW_TAIL
        if len(pv_new) != width:
            die("new solar row has %d fields, header %d" % (len(pv_new), width))
    else:
        for name in RO_DROP + [n for n, _ in RO_SET] + ["Crucea Nord"]:
            if name in idx:
                die("%s holds the Romanian row %s" % (parent, name))

    caps = []
    for cty, fam, cap, names in CAPS:
        present = [n for n in names if n in idx]
        if cty in ("RO", "BG", "HU") and not robghu:
            if present:
                die("%s holds %s rows of %s" % (parent, cty, fam))
            continue
        if len(present) != len(names):
            die("%s: %s %s rows missing: %s" % (parent, cty, fam, sorted(set(names) - set(present))))
        rs = [row(n) for n in names]
        for n, r in zip(names, rs):
            if r[STATUS] != "3" or not num(r[BL]) < num(r[CAP]) and num(r[CAP]) > 0 or r[Z] not in ZONES[cty]:
                die("%s %s: not a paced candidate of %s (Status %s, Capacity %s, BuildLimitperYear %s)"
                    % (parent, n, cty, r[STATUS], r[CAP], r[BL]))
        live = sum(num(r[BL]) for r in rs if num(r[CAP]) > 0)
        fac = cap / live
        if fac > 1.0 + 1e-9:
            die("%s %s %s: ceiling %d above the v6.2 pace %.1f" % (parent, cty, fam, cap, live))
        for n, r in zip(names, rs):
            r[BL] = fmt1(num(r[BL]) * fac)
            edits[n] = r
        caps.append((cty, fam, cap, live, fac, sum(num(r[BL]) for r in rs if num(r[CAP]) > 0)))

    # every paced VRE candidate of a capped country is either capped or listed outside on purpose
    capped = {n for _, _, _, names in CAPS for n in names}
    zone_cty = {z: c for c, zs in ZONES.items() for z in zs}
    stray = [r[G] for r in rows[1:] if r[Z] in zone_cty and r[TECH] in VRE and r[STATUS] == "3" and r[BL].strip()
             and num(r[BL]) < num(r[CAP]) and r[G] not in capped and r[G] not in OUTSIDE]
    if stray:
        die("%s: paced VRE candidates neither capped nor listed outside: %s" % (parent, stray))

    hub_ls, _, _ = read(HUB_SRC)
    tranches = [fields(x) for x in hub_ls[1:] if fields(x)[G].startswith("GEC_")]
    if len(tranches) != 14:
        die("%s: %d hub tranches, expected 14" % (HUB_SRC, len(tranches)))
    for r in tranches:
        if r[STATUS] != "2" or r[CAP] != r[BL] or len(r) != width:
            die("%s %s: unexpected tranche row" % (HUB_SRC, r[G]))
        r[STATUS] = "3"
    for name in HUB_OLD:
        old = row(name)
        if old[STATUS] != "3":
            die("%s %s: Status %s" % (parent, name, old[STATUS]))
        tot = sum(num(r[CAP]) for r in tranches if r[G].startswith(name + "_"))
        if abs(tot - num(old[CAP])) > 0.05 or any(r[RETR] != old[RETR] for r in tranches if r[G].startswith(name + "_")):
            die("%s: tranches of %s sum to %.1f against %s, or another retirement year" % (HUB_SRC, name, tot, old[CAP]))
        edits[name] = None

    out = [ls[0]]
    for i, x in enumerate(ls[1:], 1):
        name = fields(x)[G]
        if name in edits:
            if edits[name] is not None:
                out.append(",".join(edits[name]) + eol)
            if name == HUB_OLD[0]:
                out += [",".join(r) + eol for r in tranches]
        else:
            out.append(x)
        if robghu and name == RO_PV_AFTER:
            out.append(",".join(pv_new) + eol)
    if not out[-1].endswith(eol) and ls[-1].endswith(eol):
        die("line end lost")
    return encode(out, bom), caps


def build_demand():
    ls, bom, eol = read(DEM_SRC)
    hdr = fields(ls[0])
    yc = {int(h): j for j, h in enumerate(hdr) if h.isdigit()}
    idx = {(fields(x)[0], fields(x)[1]): i for i, x in enumerate(ls)}
    e_i, p_i = idx[("Bulgaria", "Energy")], idx[("Bulgaria", "Peak")]
    e, p = fields(ls[e_i]), fields(ls[p_i])
    if abs(float(e[yc[2025]]) - 36500.0) > 0.05:
        die("Bulgaria 2025 energy is %s, expected 36500.0" % e[yc[2025]])
    ks = sorted(BG_PATH)
    new_e = {}
    for y in yc:
        if y < 2025:
            new_e[y] = float(e[yc[y]])
        elif y > 2040:
            new_e[y] = float(e[yc[y]]) * BG_PATH[2040] / float(e[yc[2040]])
        else:
            a = max(k for k in ks if k <= y)
            b = min(k for k in ks if k >= y)
            new_e[y] = BG_PATH[a] if a == b else BG_PATH[a] + (BG_PATH[b] - BG_PATH[a]) * (y - a) / (b - a)
    for y, j in yc.items():
        ratio = new_e[y] / float(e[j])
        e[j] = "%.1f" % new_e[y]
        p[j] = "%.1f" % (float(p[j]) * ratio)
    out = list(ls)
    out[e_i], out[p_i] = ",".join(e) + eol, ",".join(p) + eol
    return encode(out, bom)


def build_transfer(parent, rules, key_len, fmt):
    ls, bom, eol = read(parent)
    hdr = fields(ls[0])
    yc = {int(h): j for j, h in enumerate(hdr) if h.isdigit()}
    if sorted(yc) != YEARS:
        die("%s: years %s" % (parent, sorted(yc)))
    out, hits = [ls[0]], {k: 0 for k in rules}
    for x in ls[1:]:
        r = fields(x)
        k = tuple(r[:2]) if key_len == 2 else (r[0], r[1], r[3])
        if k in rules:
            hits[k] += 1
            for y, j in yc.items():
                r[j] = fmt(rules[k](y, float(r[j])))
            out.append(",".join(r) + eol)
        else:
            out.append(x)
    if any(n != 4 for n in hits.values()):
        die("%s: rows per pair %s, expected 4 (Q1 to Q4)" % (parent, hits))
    return encode(out, bom)


def build_scenarios():
    tables, order = {}, None
    bom, eol = None, None
    for _, f, _, _, _, _ in columns():
        if f not in tables:
            ls, b, e = read(f)
            r = list(csv.reader(io.StringIO("".join(ls))))
            tables[f] = {r[0][j]: {x[0]: x[j] for x in r[1:]} for j in range(1, len(r[0]))}
            order = order or [x[0] for x in r[1:]]
            if [x[0] for x in r[1:]] != order:
                die("%s: other parameter rows" % f)
            bom, eol = (b, e) if bom is None else (bom, eol)
    cols = []
    for name, f, parent, scope, variant, _ in columns():
        col = dict(tables[f][parent])
        exp = expected_swaps(col, scope, variant, parent)
        col.update({k: v[1] for k, v in exp.items()})
        cols.append((name, col))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(["paramNames"] + [n for n, _ in cols])
    for p in order:
        w.writerow([p] + [c[p] for _, c in cols])
    return encode(buf.getvalue().splitlines(keepends=True), bom)


def expected_swaps(col, scope, variant, parent):
    """{parameter: (v6.2 file, v6.3 file)} for one column; stops on an unexpected parent file."""
    g = col["pGenDataInput"]
    if g not in GEN_MAP or (scope == "Ext") != g.endswith("_ext.csv"):
        die("%s: pGenDataInput %s" % (parent, g))
    out = {"pGenDataInput": (g, GEN_MAP[g])}
    if scope == "Int":
        if col["pDemandForecast"] != DEM_SRC or col["pExtTransferLimit"] != EXT_V62:
            die("%s: pDemandForecast %s, pExtTransferLimit %s" % (parent, col["pDemandForecast"], col["pExtTransferLimit"]))
        t = col["pTransferLimit"]
        if t not in {p for _, p, _ in TRANSFER}:
            die("%s: pTransferLimit %s" % (parent, t))
        out["pDemandForecast"] = (DEM_SRC, DEM_OUT)
        if tl_new(t, variant) != t:
            out["pTransferLimit"] = (t, tl_new(t, variant))
        if EXT_MAP[variant] != EXT_V62:
            out["pExtTransferLimit"] = (EXT_V62, EXT_MAP[variant])
    return out


def products():
    """Every file to write, as {relative path: bytes}, plus the ceiling report."""
    files, report = {}, {}
    for new, parent, robghu in GEN:
        files[new], report[new] = build_gen(new, parent, robghu)
    files[DEM_OUT] = build_demand()
    for new, parent, rules in TRANSFER:
        files[new] = build_transfer(parent, rules, 2, lambda v: "%.1f" % v)
    for new, parent, rules in EXT:
        files[new] = build_transfer(parent, rules, 3, lambda v: "%d" % round(v))
    files[SCEN_OUT] = build_scenarios()
    return files, report


def build():
    print("Building in %s" % DATA)
    files, _ = products()
    clash = [k for k in files if (DATA / k).exists()]
    if clash:
        die("files already there, nothing written: %s" % ", ".join(clash))
    for rel, data in files.items():
        with open(DATA / rel, "xb") as fh:
            fh.write(data)
        print("  written %s, %d lines" % (rel, data.count(b"\n")))


# ---------------------------------------------------------------- checks
def check():
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    files, report = products()
    print("Checks")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)

    def same_format(new, parent):
        a, b = (DATA / new).read_bytes(), (DATA / parent).read_bytes()
        return a.startswith(b"\xef\xbb\xbf") == b.startswith(b"\xef\xbb\xbf") and \
            (a.count(b"\r\n") == a.count(b"\n")) == (b.count(b"\r\n") == b.count(b"\n"))

    # generator files: which rows moved, by name
    for new, parent, robghu in GEN:
        pl, nl = read(parent)[0], read(new)[0]
        prow = {fields(x)[G]: fields(x) for x in pl[1:]}
        nrow = {fields(x)[G]: fields(x) for x in nl[1:]}
        gone, added = sorted(set(prow) - set(nrow)), sorted(set(nrow) - set(prow))
        changed = {n: [(j, prow[n][j], nrow[n][j]) for j in range(len(prow[n])) if prow[n][j] != nrow[n][j]]
                   for n in set(prow) & set(nrow)}
        changed = {n: d for n, d in changed.items() if d}
        exp_gone = sorted(HUB_OLD + (RO_DROP if robghu else []))
        exp_added = sorted([r for r in nrow if r.startswith("GEC_") and r not in prow] + ([RO_PV_NEW] if robghu else []))
        capped = {n for c, _, _, names in CAPS for n in names if robghu or c not in ("RO", "BG", "HU")}
        exp_changed = capped | ({n for n, _ in RO_SET} if robghu else set())
        say(gone == exp_gone, "%s: removed %s" % (new, ", ".join(gone)))
        say(added == exp_added and len(added) == 14 + robghu, "%s: added %d rows (14 hub tranches%s)"
            % (new, len(added), " and the Romanian solar top up" if robghu else ""))
        say(set(changed) == exp_changed, "%s: %d rows edited, all expected" % (new, len(changed)))
        cols_ok = all(j == BL for n, d in changed.items() if n in capped and n != "Generic Solar Fixed" for j, _, _ in d)
        say(cols_ok, "%s: ceiling rows change BuildLimitperYear only" % new)
        say(len(nl) == len(pl) - len(gone) + len(added), "%s: %d lines against %d" % (new, len(nl), len(pl)))
        say(same_format(new, parent), "%s: same encoding and line ends as its parent" % new)
        for cty, fam, cap, live, fac, after in report[new]:
            say(abs(after - cap) <= 0.6, "%s: %s %s pace %.1f to %.1f MW a year (factor %.4f), ceiling %d"
                % (new.split("/")[1], cty, fam, live, after, fac, cap))
        if robghu:
            ro_pv = sum(num(r[CAP]) for r in nrow.values() if r[Z] == "Romania" and r[TECH] == "PV" and r[STATUS] == "1"
                        and int(r[STYR]) <= 2025 and (not r[RETR].strip() or int(r[RETR]) > 2025))
            say(abs(ro_pv - RO_PV_FLOOR) < 0.05, "%s: Romanian solar existing in 2025 = %.1f MW" % (new, ro_pv))

    # demand: Bulgaria only
    pl, nl = read(DEM_SRC)[0], read(DEM_OUT)[0]
    diff = [fields(b)[:2] for a, b in zip(pl, nl) if a != b]
    say(len(pl) == len(nl) and diff == [["Bulgaria", "Energy"], ["Bulgaria", "Peak"]], "%s: only the Bulgarian rows" % DEM_OUT)
    hdr = fields(nl[0])
    for x, y in zip(pl, nl):
        if fields(y)[:2] in (["Bulgaria", "Energy"], ["Bulgaria", "Peak"]):
            a, b = fields(x), fields(y)
            print("        %-6s %s" % (b[1], "  ".join("%s %s>%s" % (hdr[j], a[j], b[j]) for j in range(len(hdr))
                                                     if hdr[j] in ("2025", "2030", "2032", "2036", "2040"))))
    say(same_format(DEM_OUT, DEM_SRC), "%s: same encoding and line ends as its parent" % DEM_OUT)

    # borders: only the pairs named
    for new, parent, rules in TRANSFER + EXT:
        pl, nl = read(parent)[0], read(new)[0]
        ext = new in [e for e, _, _ in EXT]
        key = (lambda r: (r[0], r[1], r[3])) if ext else (lambda r: tuple(r[:2]))
        moved = sorted({key(fields(b)) for a, b in zip(pl, nl) if a != b})
        say(len(pl) == len(nl) and set(moved) <= set(rules), "%s: %d lines, changed %s" % (new, len(nl), moved))
        say(same_format(new, parent), "%s: same encoding and line ends as its parent" % new)
        hdr = fields(nl[0])
        for x in nl[1:]:
            r = fields(x)
            if key(r) in rules and r[2] == "Q1":
                print("        %-30s %s" % (">".join(key(r)), " ".join("%s:%s" % (hdr[j], r[j]) for j in range(len(hdr))
                                                                         if hdr[j] in ("2025", "2030", "2032", "2036", "2040"))))
    pl = read(EXT_V62)[0]
    for a, b in EXT_FLAT_KEPT:
        vals = [fields(x)[4:] for x in pl[1:] if fields(x)[:2] == [a, b]]
        say(len(vals) == 8 and all(len(set(v)) == 1 for v in vals), "%s %s flat in v6.2, kept in the fixed variant" % (a, b))

    # scenarios
    r = list(csv.reader(io.StringIO((DATA / SCEN_OUT).read_text(encoding="utf-8-sig"))))
    sc = {r[0][j]: {x[0]: x[j] for x in r[1:]} for j in range(1, len(r[0]))}
    cols = columns()
    say(list(sc) == [c[0] for c in cols] and len(cols) == 32, "%s: %d columns, wave 1 %d, wave 2 %d"
        % (SCEN_OUT, len(sc), sum(c[5] == 1 for c in cols), sum(c[5] == 2 for c in cols)))
    for name, f, parent, scope, variant, wave in cols:
        pr = list(csv.reader(io.StringIO((DATA / f).read_text(encoding="utf-8-sig"))))
        pcol = {x[0]: x[pr[0].index(parent)] for x in pr[1:]}
        d = {k: (pcol.get(k), v) for k, v in sc[name].items() if v != pcol.get(k)}
        missing = [v for v in sc[name].values() if v and not (DATA / v).exists()]
        say(d == expected_swaps(pcol, scope, variant, parent) and not missing,
            "%-34s from %-30s %s%s" % (name, parent, ", ".join("%s>%s" % (k, v[1].split("/")[-1]) for k, v in sorted(d.items())),
                                       "  MISSING %s" % missing if missing else ""))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
