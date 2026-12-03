"""
v6.3 screen 2 on the five year grid: the corridors under free expansion (FreeExp), all corridors forced together
(AllCorridors) and seven new Int sensitivities. Writes the 87 columns of scenarios_v63_screen2.csv and the 16
input files they need, and installs 8 price files built elsewhere.

    python tools/build_v63_screen2.py --prices DIR    install the prices, write the files, then check them
    python tools/build_v63_screen2.py --check         check only

Cases
  AllCorridors  GECO (Albertirsa leg included) plus the Onland2R lines, all forced.
      Int: trade/pTransferLimit_robg_allcorridors_hvdc_v63.csv and its variants (noctn, fixed, t24) = the GECO file
      of the variant plus the cells that the Onland2R file changes against the Base file (Turkish trunk, Georgian
      branch, exit to Bulgaria, Nakhchivan feeders). Zone map and loss file of the v6.2 AllCorridors column. The
      same rule rebuilds trade/pTransferLimit_robg_allcorridors_hvdc_v62.csv from the v6.2 files (checked).
      Ext: trade/pExtTransferLimit_ext_allcorridors_v63.csv = the GECO external limits plus the cells that Onland2R
      changes against Base, with the other files of Ext Onland2R and the GECO zone map.
  FreeExp  the Base column with the GECO zone map, the AllCorridors loss file and the corridor lines as candidates.
      The model sizes them (RMIP, so continuous) and pays them at the capex of the project nets:
        Georgia to Romania (BSSC)        1 x 1,300 MW from 2031
        GEC_GE to Romania (GEC)          3 x 1,261 MW from 2032
        Georgia to EastAna               1 x 2,000 MW from 2031 (reinforcement)
        EastAna to Trakia (trunk)        1 x 3,000 MW from 2031 (capex provisional)
        Trakia to Bulgaria (exit)        1 x 2,000 MW from 2031 (reinforcement, capex provisional)
        AzerbaijanMain to Nakhchivan     1 x   800 MW from 2032
        Nakhchivan to EastAna            1 x 1,000 MW from 2032
      Sizes and first years equal the increments of the forced AllCorridors lines (checked). No Albertirsa leg:
      Romania to Hungary stays at Base. The hub links of the GEC stay as in Base (forced, no cost). The closed rows
      of trade/pNewTransmission_none_v6.csv on other pairs stay, so the topology equals the AllCorridors topology
      (checked). In Ext the three lines into Romania and Bulgaria are external candidates.
New Int sensitivities, on Base BSSC GECO Onland2R AllCorridors, and on FreeExp except CBAMBan
  EU26LEV, EU26HEV  TYNDP 2026 price paths at the Int borders, central fuel (no TYNDP 2026 fuel file).
  EU24GA, EU24DE    TYNDP 2024 price paths at the Int borders, the fuel file of EU24NT (no GA or DE fuel file).
                    Ukraine and Moldova stay on NT (the DE and GA tables have no UA or MD price).
  CBAMBan           proxy of CBAM: from 2030 no flow from the region into the EU. Georgia and GEC_GE to Romania and
                    Trakia to Bulgaria are capped at 0.001 MW, not 0: a direction at 0 in every year has no record,
                    which fails the symmetry check of the input and would let the reverse flow leave one zone
                    without reaching the other. Trakia to Greece (an external limit) is set to 0. Imports into the
                    EU zones from Serbia, Ukraine or Moldova are not blocked. Not on FreeExp: a new line adds the same
                    capacity in both directions.
  NoNukeAM          Armenia_Nuclear starts in 2060, outside the horizon. The ANPP retirement is unchanged.
  NoNukeEU          the six rows that EUNuclearDelay moves (Cernavoda-3 and 4, Kozloduy 7 and 8, Paks 5 and 6) start
                    in 2060. The Cernavoda-1 life extension stays.
Existing sensitivities on AllCorridors and FreeExp: the files that the Base column of the sensitivity swaps against
Int_Base_v63_5y (Ext_Base_v63_5y). A border file swap becomes the AllCorridors variant of the GECO border file
(AllCorridors) or stays as it is (FreeExp keeps the Base borders).
Price files: built by deck_generators/8611614f/screen3/build_int_cases.py (local, TYNDP tables under Data/EU),
copied from DIR after an md5 check.

Waves in tools/run_v63.sh, prefix v63y5: W5 the 4 centrals, W6 AllCorridors on 21 sensitivities, W7 the 7 new Int
sensitivities on the 5 forced cases (35 runs), W8 FreeExp on 27 sensitivities.
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402
import build_v63_screen as S  # noqa: E402

DATA = V.DATA
SCEN_OUT = "scenarios_v63_screen2.csv"
BOM = b"\xef\xbb\xbf"


def tl(case, tag="v63"):
    return V.TL % (case, tag)


# ---------------------------------------------------------------- AllCorridors
CENTRAL_PAIR = (tl("base"), tl("onland2r"))
ALLC = {  # variant: (output, GECO file of the variant, its Base and Onland2R files, or None to take the central ones)
    "central": (tl("allcorridors"), tl("geco"), CENTRAL_PAIR),
    "noctn": (tl("allcorridors", "noctn_v63"), tl("geco", "noctn_v63"),
              (tl("base", "noctn_v63"), tl("onland2r", "noctn_v63"))),
    "fixed": (tl("allcorridors_fixed"), tl("geco_fixed"), None),
    "t24": (tl("allcorridors_t24"), tl("geco_t24"), None),
}
ALLC_V62 = (tl("allcorridors", "v62"), tl("geco", "v62"), tl("base", "v62"), tl("onland2r", "v62"))
EXT_ALLC = ("trade/pExtTransferLimit_ext_allcorridors_v63.csv", "trade/pExtTransferLimit_ext_geco_v62.csv",
            "trade/pExtTransferLimit_ext_v62.csv", "trade/pExtTransferLimit_ext_onland2r_v62.csv")
LOSS_INT = "trade/pLossFactorInternal_robg_geco_onland2r_hvdc_v62.csv"
LOSS_EXT = "trade/pLossFactorInternal_ext_onland2r_v62.csv"
ZC_INT, ZC_EXT = "zcmap_robg_geco_v6.csv", "zcmap_ext_geco_v6.csv"
ALLC_V62_COL = ("scenarios_v62_lot1.csv", "Int_AllCorridors_v62_5y")

# ---------------------------------------------------------------- FreeExp
NONE = "trade/pNewTransmission_none_v6.csv"
NT_HEAD = "From,To,EarliestEntry,MaximumNumOfLines,CapacityPerLine,CostPerLine,Life,Status"
CAND = [  # From, To, EarliestEntry, MaximumNumOfLines, CapacityPerLine, CostPerLine (MUSD), external in Ext
    ("Georgia", "Romania", 2031, 1, 1300.0, 3700, True),
    ("GEC_GE", "Romania", 2032, 3, 1261.0, 4400, True),
    ("Georgia", "EastAna", 2031, 1, 2000.0, 1280, False),
    ("EastAna", "Trakia", 2031, 1, 3000.0, 3000, False),
    ("Trakia", "Bulgaria", 2031, 1, 2000.0, 650, True),
    ("AzerbaijanMain", "Nakhchivan", 2032, 1, 800.0, 220, False),
    ("Nakhchivan", "EastAna", 2032, 1, 1000.0, 1450, False),
]
LIFE, STATUS_CAND = 30, 3
FREE_INT = "trade/pNewTransmission_robg_freeexp_v63.csv"
FREE_EXT = "trade/pNewTransmission_ext_freeexp_v63.csv"
FREE_EXTX = "trade/pNewTransmissionExt_ext_freeexp_v63.csv"
LEG_PAIR = frozenset(("Romania", "Hungary"))  # forced in AllCorridors (GECO), not a FreeExp candidate

# ---------------------------------------------------------------- CBAMBan
EU_IN = {"Romania", "Bulgaria", "Hungary"}
EU_EXT = {"Greece", "Austria", "Croatia", "Slovakia", "Slovenia"}
SEASONS = {"Q1", "Q2", "Q3", "Q4"}
BAN_FROM, BAN_CAP = 2030, 0.001
BAN_INT = {  # case: (source, output, directions into the EU, all capped)
    "Base": (tl("base"), tl("base", "cbam_v63"), {("Trakia", "Bulgaria")}),
    "BSSC": (tl("bssc"), tl("bssc", "cbam_v63"), {("Trakia", "Bulgaria"), ("Georgia", "Romania")}),
    "GECO": (tl("geco"), tl("geco", "cbam_v63"),
             {("Trakia", "Bulgaria"), ("Georgia", "Romania"), ("GEC_GE", "Romania")}),
    "Onland2R": (tl("onland2r"), tl("onland2r", "cbam_v63"), {("Trakia", "Bulgaria")}),
    "AllCorridors": (tl("allcorridors"), tl("allcorridors", "cbam_v63"),
                     {("Trakia", "Bulgaria"), ("Georgia", "Romania"), ("GEC_GE", "Romania")}),
}
EXT_INT = "trade/pExtTransferLimit_robg_v63.csv"
BAN_EXT = ("trade/pExtTransferLimit_robg_v63_cbam.csv", {("Trakia", "Greece")})

# ---------------------------------------------------------------- generators
GEN = "supply/pGenDataInput_v63_s5.csv"
NUKE_DELAY = "supply/pGenDataInput_v63_s5_eunucdelay.csv"
NO_NUKE_YEAR = "2060"
NO_NUKE = {"NoNukeAM": ("supply/pGenDataInput_v63_s5_nonukeam.csv", ["Armenia_Nuclear"], {"Armenia"}),
           "NoNukeEU": ("supply/pGenDataInput_v63_s5_nonukeeu.csv",
                        ["Cernavoda-3", "Cernavoda-4", "Bulgaria_Kozloduy_7", "Bulgaria_Kozloduy_8",
                         "Hungary_Paks_5", "Hungary_Paks_6"], EU_IN)}
NUKE_KEPT = {"Cernavoda-1_refurbished"}  # life extension of an existing unit, not a new plant

# ---------------------------------------------------------------- prices
PRICES = {  # file: md5 of the staged file
    "trade/pTradePrice_robg_t24de_v63.csv": "df9fd98397d90d45f6d46a0854b0b687",
    "trade/pTradePriceExport_robg_t24de_v63.csv": "852f90f17c1af413fb0153d805f0f119",
    "trade/pTradePrice_robg_t24ga_v63.csv": "86a817a8f6ad4f05263488d0dfbe85ca",
    "trade/pTradePriceExport_robg_t24ga_v63.csv": "97e7450893cf7ddafca853586436929f",
    "trade/pTradePrice_robg_t26lev_v63.csv": "43aa80cda99f255fa98de17145bcafe3",
    "trade/pTradePriceExport_robg_t26lev_v63.csv": "6143ecf2b0d6cea796c72beb62342eef",
    "trade/pTradePrice_robg_t26hev_v63.csv": "ee41790e8629ee5ee4df3ac5c7ee4e1b",
    "trade/pTradePriceExport_robg_t26hev_v63.csv": "40a4cf63238d57b2fea51fed280923b0",
}

# ---------------------------------------------------------------- columns and waves
CASES4 = ("Base", "BSSC", "GECO", "Onland2R")
FORCED = CASES4 + ("AllCorridors",)
OLD_INT = ("T24", "Fixed", "GeorgiaPolicy", "WorldGasHigh", "WorldGasLow", "EU24NT", "CaucasusGasNetback",
           "ArmeniaGasV61", "EUDataCentres", "EUNuclearDelay", "EUREPlan", "CaucasusRESigned", "NoCTN", "RussiaOpen")
OLD_EXT = ("EUCBAM", "EU24NT", "EU26LEV", "EU26HEV", "EU24GA", "EU24DE", "EU24NTCBAM")
NEW_INT = ("EU26LEV", "EU26HEV", "EU24GA", "EU24DE", "CBAMBan", "NoNukeAM", "NoNukeEU")
TL_SWAPS = ("T24", "Fixed", "NoCTN")  # the existing sensitivities that swap the border file
FIXED_PARAMS = ("zcmap", "pLossFactorInternal", "pNewTransmission", "pNewTransmissionExt")
WAVE_SIZES = {"W5": 4, "W6": 21, "W7": 35, "W8": 27}


def die(msg):
    sys.exit("STOP: " + msg)


def name(scope, case, sens=None):
    return "%s_%s_%s_v63_5y" % (scope, case, sens) if sens else "%s_%s_v63_5y" % (scope, case)


def waves():
    w5 = [name("Int", "FreeExp"), name("Ext", "FreeExp"), name("Int", "AllCorridors"), name("Ext", "AllCorridors")]
    w6 = [name("Int", "AllCorridors", s) for s in OLD_INT] + [name("Ext", "AllCorridors", s) for s in OLD_EXT]
    w7 = [name("Int", c, s) for s in NEW_INT for c in FORCED]
    w8 = ([name("Int", "FreeExp", s) for s in OLD_INT + NEW_INT if s != "CBAMBan"]
          + [name("Ext", "FreeExp", s) for s in OLD_EXT])
    return {"W5": w5, "W6": w6, "W7": w7, "W8": w8}


# ---------------------------------------------------------------- files: built in this run first, then the disk
MEM, _TABLES = {}, {}


def raw(rel):
    return MEM[rel] if rel in MEM else (DATA / rel).read_bytes()


def lines_of(rel):
    """(lines with their ends, BOM, line end)."""
    b = raw(rel)
    ls = b.decode("utf-8-sig").splitlines(keepends=True)
    eol = "\r\n" if ls[0].endswith("\r\n") else "\n"
    if any(not x.endswith(eol) for x in ls[:-1]):
        die("%s: mixed line ends" % rel)
    return ls, b.startswith(BOM), eol


def rows_of(rel):
    return [r for r in csv.reader(io.StringIO(raw(rel).decode("utf-8-sig"))) if r]


def put(files, rel, data):
    files[rel] = MEM[rel] = data
    _TABLES.pop(rel, None)


def md5(data):
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------- limit tables
def table(rel):
    """A limit file: header, key columns (before the first year), year columns, lines without line ends,
    {key: line index}, BOM, line end, and whether the last line ends with a line end."""
    if rel not in _TABLES:
        ls, bom, eol = lines_of(rel)
        head = V.fields(ls[0])
        yrs = [(j, int(h)) for j, h in enumerate(head) if h.strip().isdigit()]
        if not yrs:
            die("%s: no year column" % rel)
        nkey, idx = yrs[0][0], {}
        for i, x in enumerate(ls[1:], 1):
            f = V.fields(x)
            if len(f) != len(head):
                die("%s line %d: %d fields, header %d" % (rel, i + 1, len(f), len(head)))
            k = tuple(f[:nkey])
            if k in idx:
                die("%s: key %s twice" % (rel, k))
            idx[k] = i
        _TABLES[rel] = dict(rel=rel, head=head, nkey=nkey, years=yrs, lines=[x.rstrip("\r\n") for x in ls],
                            idx=idx, bom=bom, eol=eol, final=ls[-1].endswith("\n"))
    return _TABLES[rel]


def row(t, k):
    return V.fields(t["lines"][t["idx"][k]])


def vals(t, k):
    f = row(t, k)
    return {y: V.num(f[j]) for j, y in t["years"]}


def emit(t, lines):
    return V.encode([t["eol"].join(lines) + (t["eol"] if t["final"] else "")], t["bom"])


def diff(a_rel, b_rel):
    """Cells that b changes against a ({key: {column: (a text, b text)}}, numbers compared) and the keys b adds."""
    a, b = table(a_rel), table(b_rel)
    if a["head"] != b["head"]:
        die("%s, %s: other headers" % (a_rel, b_rel))
    gone = set(a["idx"]) - set(b["idx"])
    if gone:
        die("%s drops rows of %s: %s" % (b_rel, a_rel, sorted(gone)))
    ycols = dict(b["years"])
    changed, added = {}, []
    for k in b["idx"]:
        if k not in a["idx"]:
            added.append(k)
            continue
        fa, fb = row(a, k), row(b, k)
        if any(fa[j] != fb[j] for j in range(len(fa)) if j not in ycols):
            die("%s %s: a field outside the years differs from %s" % (b_rel, k, a_rel))
        cells = {j: (fa[j], fb[j]) for j in ycols if V.num(fa[j]) != V.num(fb[j])}
        if cells:
            changed[k] = cells
    return changed, added


def numeric(d):
    """A diff with numbers in place of texts, to compare two diffs."""
    changed, added = d
    return ({k: {j: (V.num(o), V.num(n)) for j, (o, n) in c.items()} for k, c in changed.items()},
            sorted(added))


def apply(target_rel, d, src_rel):
    """target with the changes d, made by src against its parent: every changed cell must hold the parent value
    in target (else the two cases overlap), and every row src adds must be absent from target."""
    t, s = table(target_rel), table(src_rel)
    if t["head"] != s["head"]:
        die("%s, %s: other headers" % (target_rel, src_rel))
    changed, added = d
    lines = list(t["lines"])
    for k, cells in changed.items():
        if k not in t["idx"]:
            die("%s: row %s changed by %s is missing" % (target_rel, k, src_rel))
        f = row(t, k)
        for j, (old, new) in cells.items():
            if V.num(f[j]) != V.num(old):
                die("%s %s %s: %s, expected %s before the change (overlap)" % (target_rel, k, t["head"][j], f[j], old))
            f[j] = new
        lines[t["idx"][k]] = ",".join(f)
    for k in added:
        if k in t["idx"]:
            die("%s: row %s added by %s already there" % (target_rel, k, src_rel))
        lines.append(s["lines"][s["idx"][k]])
    return emit(t, lines)


def cap_text(value, cell):
    if value:
        return "%g" % value
    return "0.0" if "." in cell else "0"


def cap(src_rel, select, value):
    """src with every cell from BAN_FROM of the rows that select() takes lowered to value (never raised)."""
    t = table(src_rel)
    lines, hit = list(t["lines"]), 0
    for k, i in t["idx"].items():
        if not select(k):
            continue
        f = row(t, k)
        for j, y in t["years"]:
            if y >= BAN_FROM and V.num(f[j]) > value:
                f[j] = cap_text(value, f[j])
                hit += 1
        lines[i] = ",".join(f)
    if not hit:
        die("%s: nothing capped" % src_rel)
    return emit(t, lines)


def into_eu(rel, ext=False):
    """Directions from a zone outside the EU into an EU zone with a positive limit from BAN_FROM."""
    t, out = table(rel), set()
    for k in t["idx"]:
        z, z2 = k[0], k[1]
        if z in EU_IN or z2 not in (EU_EXT if ext else EU_IN) or (ext and k[3] != "Export"):
            continue
        if any(v > 0 for y, v in vals(t, k).items() if y >= BAN_FROM):
            out.add((z, z2))
    return out


def increments(a_rel, b_rel, group):
    """{group key: {year: set of increments of b over a, by row}} for the cells where b differs from a."""
    a, b = table(a_rel), table(b_rel)
    out = {}
    for k in b["idx"]:
        vb, va = vals(b, k), (vals(a, k) if k in a["idx"] else {})
        for y, v in vb.items():
            dv = v - va.get(y, 0.0)
            if dv:
                out.setdefault(group(k), {}).setdefault(y, set()).add(round(dv, 6))
    return out


# ---------------------------------------------------------------- products
def cand_line(c):
    return "%s,%s,%d,%d,%.1f,%d,%d,%d" % (c[0], c[1], c[2], c[3], c[4], c[5], LIFE, STATUS_CAND)


def candidates(ext_scope):
    """FreeExp candidate files: (pNewTransmission bytes, pNewTransmissionExt bytes or None). The closed rows of the
    none file on other pairs stay, so the topology is unchanged; its rows on a candidate pair are replaced."""
    ls, bom, eol = lines_of(NONE)
    head = ls[0].rstrip("\r\n")
    if head != NT_HEAD:
        die("%s: header %s" % (NONE, head))
    internal = [c for c in CAND if not (ext_scope and c[6])]
    pairs = {frozenset(c[:2]) for c in CAND}
    kept = [x.rstrip("\r\n") for x in ls[1:] if frozenset(V.fields(x)[:2]) not in pairs]
    for x in kept:
        if V.fields(x)[3] != "0":
            die("%s: kept row %s is not closed" % (NONE, x))
    tail = eol if ls[-1].endswith("\n") else ""
    new = V.encode([eol.join([head] + [cand_line(c) for c in internal] + kept) + tail], bom)
    if not ext_scope:
        return new, None
    return new, V.encode([eol.join([head] + [cand_line(c) for c in CAND if c[6]]) + tail], bom)


def no_nuke(rows):
    ls, bom, eol = lines_of(GEN)
    head = V.fields(ls[0])
    st, tech = head.index("StYr"), head.index("tech")
    out, seen = list(ls), []
    for i, x in enumerate(ls[1:], 1):
        f = V.fields(x)
        if f[V.G] in rows:
            if f[tech] != "Nuclear" or len(f) != len(head):
                die("%s %s: not a plain nuclear row" % (GEN, f[V.G]))
            f[st] = NO_NUKE_YEAR
            out[i] = ",".join(f) + (eol if x.endswith(eol) else "")
            seen.append(f[V.G])
    if sorted(seen) != sorted(rows):
        die("%s: rows found %s, expected %s" % (GEN, seen, rows))
    return V.encode(out, bom)


def products():
    """Every file this script writes, the 87 columns, and the existing v6.3 columns."""
    MEM.clear()
    _TABLES.clear()
    files = {}
    d0 = diff(*CENTRAL_PAIR)
    for variant, (out, geco, pair) in ALLC.items():
        d = d0
        if pair and pair != CENTRAL_PAIR:
            d = diff(*pair)
            if numeric(d) != numeric(d0):
                die("%s: the Onland2R lines differ from the central ones" % variant)
        put(files, out, apply(geco, d, (pair or CENTRAL_PAIR)[1]))
    put(files, EXT_ALLC[0], apply(EXT_ALLC[1], diff(EXT_ALLC[2], EXT_ALLC[3]), EXT_ALLC[3]))
    for case, (src, out, dirs) in BAN_INT.items():
        if into_eu(src) != dirs:
            die("%s: directions into the EU %s, expected %s" % (src, sorted(into_eu(src)), sorted(dirs)))
        put(files, out, cap(src, lambda k, dirs=dirs: (k[0], k[1]) in dirs, BAN_CAP))
    if into_eu(EXT_INT, ext=True) != BAN_EXT[1]:
        die("%s: external directions into the EU %s" % (EXT_INT, sorted(into_eu(EXT_INT, ext=True))))
    put(files, BAN_EXT[0], cap(EXT_INT, lambda k: (k[0], k[1]) in BAN_EXT[1] and k[3] == "Export", 0.0))
    put(files, FREE_INT, candidates(False)[0])
    a, b = candidates(True)
    put(files, FREE_EXT, a)
    put(files, FREE_EXTX, b)
    for out, rows, _ in NO_NUKE.values():
        put(files, out, no_nuke(rows))
    cols, old = columns()
    put(files, SCEN_OUT, S.scenario_file(cols))
    return files, cols, old


# ---------------------------------------------------------------- scenario columns
def columns():
    _, c63 = S.load("scenarios_v63.csv")
    _, scr = S.load("scenarios_v63_screen.csv")
    if set(c63) & set(scr):
        die("columns in both v6.3 scenario files")
    old = {**c63, **scr}
    ib, eb = old[name("Int", "Base")], old[name("Ext", "Base")]
    for col, p, want in ((ib, "pNewTransmission", NONE), (eb, "pNewTransmission", NONE),
                         (ib, "pNewTransmissionExt", ""), (eb, "pNewTransmissionExt", ""),
                         (ib, "pGenDataInput", GEN), (ib, "pExtTransferLimit", EXT_INT),
                         (ib, "pTransferLimit", tl("base"))):
        if col[p] != want:
            die("Base column %s: %s, expected %s" % (p, col[p], want))

    def swap(scope, sens):
        """Files the Base column of sens swaps against its central, checked on the other cases."""
        base = ib if scope == "Int" else eb
        sw = {p: v for p, v in old[name(scope, "Base", sens)].items() if v != base[p]}
        if not sw or set(sw) & set(FIXED_PARAMS):
            die("%s %s: swaps %s" % (scope, sens, sw))
        for c in CASES4[1:]:
            k = name(scope, c, sens)
            if k not in old:
                continue
            cen = old[name(scope, c)]
            other = {p: v for p, v in old[k].items() if v != cen[p] and p != "pTransferLimit"}
            if other != {p: v for p, v in sw.items() if p != "pTransferLimit"}:
                die("%s %s: %s swaps %s, Base swaps %s" % (scope, sens, c, other, sw))
        return sw

    # centrals
    allc = dict(old[name("Int", "GECO")])
    allc.update(pLossFactorInternal=LOSS_INT, pTransferLimit=ALLC["central"][0])
    v62 = S.load(ALLC_V62_COL[0])[1][ALLC_V62_COL[1]]
    for p in FIXED_PARAMS:
        if allc[p] != v62[p]:
            die("Int AllCorridors %s: %s, the v6.2 column has %s" % (p, allc[p], v62[p]))
    free = dict(ib)
    free.update(zcmap=ZC_INT, pLossFactorInternal=LOSS_INT, pNewTransmission=FREE_INT)
    eallc = dict(old[name("Ext", "Onland2R")])
    eallc.update(zcmap=ZC_EXT, pExtTransferLimit=EXT_ALLC[0])
    efree = dict(eb)
    efree.update(zcmap=ZC_EXT, pLossFactorInternal=LOSS_EXT, pNewTransmission=FREE_EXT, pNewTransmissionExt=FREE_EXTX)
    if old[name("Ext", "GECO")]["zcmap"] != ZC_EXT or old[name("Int", "GECO")]["zcmap"] != ZC_INT:
        die("GECO zone maps differ from %s, %s" % (ZC_INT, ZC_EXT))
    central = {"Int": {"AllCorridors": allc, "FreeExp": free}, "Ext": {"AllCorridors": eallc, "FreeExp": efree}}
    cols = {name(sc, c): central[sc][c] for sc in ("Int", "Ext") for c in ("FreeExp", "AllCorridors")}

    # the AllCorridors border file of each GECO border file
    to_allc = {geco: out for out, geco, _ in ALLC.values()}

    # existing sensitivities on AllCorridors and FreeExp
    for s in OLD_INT:
        sw = swap("Int", s)
        if ("pTransferLimit" in sw) != (s in TL_SWAPS):
            die("Int %s: border swap %s, expected only for %s" % (s, sw, TL_SWAPS))
        for case in ("AllCorridors", "FreeExp"):
            col = dict(central["Int"][case])
            col.update(sw)
            if case == "AllCorridors":
                geco_tl = old[name("Int", "GECO", s)]["pTransferLimit"]
                if geco_tl not in to_allc:
                    die("Int GECO %s: border file %s has no AllCorridors variant" % (s, geco_tl))
                col["pTransferLimit"] = to_allc[geco_tl]
            cols[name("Int", case, s)] = col
    for s in OLD_EXT:
        sw = swap("Ext", s)
        if set(sw) - {"pTradePrice", "pTradePriceExport"}:
            die("Ext %s: swaps beyond the price files %s" % (s, sw))
        for case in ("AllCorridors", "FreeExp"):
            col = dict(central["Ext"][case])
            col.update(sw)
            cols[name("Ext", case, s)] = col

    # new Int sensitivities
    nt = swap("Int", "EU24NT")
    if set(nt) != {"pFuelPrice", "pTradePrice", "pTradePriceExport"}:
        die("Int EU24NT swaps %s" % nt)

    def prices(tag):
        return {"pTradePrice": "trade/pTradePrice_robg_%s_v63.csv" % tag,
                "pTradePriceExport": "trade/pTradePriceExport_robg_%s_v63.csv" % tag}

    new_sw = {"EU26LEV": prices("t26lev"), "EU26HEV": prices("t26hev"),
              "EU24GA": {"pFuelPrice": nt["pFuelPrice"], **prices("t24ga")},
              "EU24DE": {"pFuelPrice": nt["pFuelPrice"], **prices("t24de")},
              "NoNukeAM": {"pGenDataInput": NO_NUKE["NoNukeAM"][0]},
              "NoNukeEU": {"pGenDataInput": NO_NUKE["NoNukeEU"][0]}}
    known = set(PRICES) | {nt["pFuelPrice"]} | {v[0] for v in NO_NUKE.values()}
    for sw in new_sw.values():
        if set(sw.values()) - known:
            die("new swap %s names an unknown file" % sw)
    for case in FORCED + ("FreeExp",):
        cen = central["Int"].get(case) or old[name("Int", case)]
        for s in NEW_INT:
            if s == "CBAMBan":
                if case == "FreeExp":
                    continue
                src, out, _ = BAN_INT[case]
                if cen["pTransferLimit"] != src or cen["pExtTransferLimit"] != EXT_INT:
                    die("Int %s: borders %s, %s, expected %s" % (case, cen["pTransferLimit"],
                                                                 cen["pExtTransferLimit"], src))
                sw = {"pTransferLimit": out, "pExtTransferLimit": BAN_EXT[0]}
            else:
                sw = new_sw[s]
                for p in sw:
                    if cen[p] != ib[p]:
                        die("Int %s %s: %s is %s, not the Base file %s" % (case, s, p, cen[p], ib[p]))
            col = dict(cen)
            col.update(sw)
            cols[name("Int", case, s)] = col

    order = [k for w in waves().values() for k in w]
    if sorted(order) != sorted(cols) or len(set(order)) != len(order):
        die("waves and columns differ: %s" % sorted(set(order) ^ set(cols)))
    clash = [k for k in cols if k in old]
    if clash:
        die("columns already in the v6.3 scenario files: %s" % clash)
    return {k: cols[k] for k in order}, old


# ---------------------------------------------------------------- input rules of the model (epm/input_verification.py)
_CONFIG = {}


def fileof(col, p):
    """The file a column reads for p: its own, else the default of config.csv ('' when none)."""
    if not _CONFIG:
        _CONFIG.update({r[1]: r[2] for r in rows_of("config.csv")[1:] if len(r) > 2})
    return col.get(p) or _CONFIG.get(p, "")


def zones(rel):
    return {r[0] for r in rows_of(rel)[1:]}


def model_years(col):
    return {int(r[0]) for r in rows_of(fileof(col, "y"))[1:]}


def nonzero(rel, years, keep=None):
    """{(z, z2): set of q} over the rows of a limit file with a non zero cell in years (all years if None)."""
    t, out = table(rel), {}
    for k in t["idx"]:
        if keep and not keep(k):
            continue
        if any(v for y, v in vals(t, k).items() if years is None or y in years):
            out.setdefault((k[0], k[1]), set()).add(k[2])
    return out


def loss_pairs(rel, years):
    """Pairs of a loss file (z, z2, years) with a non zero factor in years."""
    rows = rows_of(rel)
    yc = [(j, int(h)) for j, h in enumerate(rows[0]) if h.strip().isdigit()]
    return {frozenset(r[:2]) for r in rows[1:] if any(V.num(r[j]) for j, y in yc if y in years)}


def topology(col):
    """Undirected internal pairs (limits with a record in a model year, both zones mapped, plus every
    pNewTransmission row) and external pairs (external limits with a record, plus pNewTransmissionExt rows)."""
    zs, years = zones(fileof(col, "zcmap")), model_years(col)
    inner = {frozenset(p) for p in nonzero(fileof(col, "pTransferLimit"), years) if set(p) <= zs}
    inner |= {frozenset(r[:2]) for r in rows_of(fileof(col, "pNewTransmission"))[1:]}
    ext = {p for p in nonzero(fileof(col, "pExtTransferLimit"), years) if p[0] in zs}
    nx = fileof(col, "pNewTransmissionExt")
    if nx:
        ext |= {tuple(r[:2]) for r in rows_of(nx)[1:]}
    return inner, ext


def model_rules(col):
    """Problems the input checks of the model would raise, plus zones without any link."""
    bad = []
    zs, ze, years = zones(fileof(col, "zcmap")), zones(fileof(col, "zext")), model_years(col)
    seasons = {r[0] for r in rows_of(fileof(col, "pHours"))[1:]}
    if seasons != SEASONS:
        bad.append("pHours seasons %s" % sorted(seasons))
    tlf = fileof(col, "pTransferLimit")
    for label, yrs in (("model years", years), ("all years", None)):
        rec = nonzero(tlf, yrs)
        bad += ["%s %s: no reverse record (%s)" % (tlf, p, label) for p in rec if (p[1], p[0]) not in rec]
        bad += ["%s %s: seasons %s (%s)" % (tlf, p, sorted(q), label) for p, q in rec.items() if q != seasons]
    nt = [tuple(r[:2]) for r in rows_of(fileof(col, "pNewTransmission"))[1:]]
    bad += ["pNewTransmission %s twice" % (p,) for p in nt if (p[1], p[0]) in nt or nt.count(p) > 1]
    bad += ["pNewTransmission %s: zone not mapped" % (p,) for p in nt if not set(p) <= zs]
    inner, ext = topology(col)
    loss = loss_pairs(fileof(col, "pLossFactorInternal"), years)
    bad += ["%s: no loss factor" % sorted(p) for p in inner if p not in loss]
    nx = fileof(col, "pNewTransmissionExt")
    if nx:
        bad += ["pNewTransmissionExt %s: zone not mapped" % (r[:2],) for r in rows_of(nx)[1:]
                if r[0] not in zs or r[1] not in ze]
    linked = set().union(*inner) | {p[0] for p in ext}
    bad += ["zone %s has no link" % z for z in sorted(zs - linked)]
    return bad


# ---------------------------------------------------------------- build and check
def install_prices(src_dir):
    src = Path(src_dir)
    for rel, want in PRICES.items():
        f = src / Path(rel).name
        if not f.exists():
            die("%s missing" % f)
        data = f.read_bytes()
        if md5(data) != want:
            die("%s: md5 %s, expected %s" % (f, md5(data), want))
        dst = DATA / rel
        if dst.exists():
            if dst.read_bytes() != data:
                die("%s already there with other content" % rel)
            print("  kept %s (already installed, same bytes)" % rel)
            continue
        with open(dst, "xb") as fh:
            fh.write(data)
        print("  installed %s, md5 %s" % (rel, want))


def build(prices):
    print("Building in %s" % DATA)
    files, _, _ = products()
    clash = [k for k in files if (DATA / k).exists()]
    if clash:
        die("files already there, nothing written: %s" % ", ".join(clash))
    install_prices(prices)
    for rel, data in files.items():
        with open(DATA / rel, "xb") as fh:
            fh.write(data)
        print("  written %s, %d lines" % (rel, data.count(b"\n")))


def check():
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    files, cols, old = products()
    print("Checks")
    print(" files")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    for rel, want in PRICES.items():
        say((DATA / rel).exists() and md5((DATA / rel).read_bytes()) == want, "%s installed, md5 %s" % (rel, want))

    print(" AllCorridors")
    out62, geco62, base62, onl62 = ALLC_V62
    d62, d0 = diff(base62, onl62), diff(*CENTRAL_PAIR)
    MEM["<v62 rebuilt>"] = apply(geco62, d62, onl62)
    same = MEM["<v62 rebuilt>"] == raw(out62)
    ch, add = diff(out62, "<v62 rebuilt>")
    say(same or (not ch and not add and len(table(out62)["idx"]) == len(table("<v62 rebuilt>")["idx"])),
        "the rule rebuilds %s %s" % (out62, "byte for byte" if same else "with equal numbers (format differs)"))
    say(numeric(d62) == numeric(d0), "the Onland2R lines are the same in v6.2 and v6.3 (%d rows changed, %d added)"
        % (len(d0[0]), len(d0[1])))
    for out, geco, _ in ALLC.values():
        say(numeric(diff(geco, out)) == numeric(d0), "%s = %s plus the Onland2R lines" % (out, geco))
    for variant in ("central", "noctn"):
        out, geco, (base, onl) = ALLC[variant]
        say(numeric(diff(onl, out)) == numeric(diff(base, geco)),
            "%s: AllCorridors minus Onland2R equals GECO minus Base" % variant)
    say(numeric(diff(EXT_ALLC[1], EXT_ALLC[0])) == numeric(diff(EXT_ALLC[2], EXT_ALLC[3])),
        "%s = Ext GECO plus the Ext Onland2R lines" % EXT_ALLC[0])

    print(" FreeExp candidates against the forced AllCorridors lines")
    eb, efree, eallc = old[name("Ext", "Base")], cols[name("Ext", "FreeExp")], cols[name("Ext", "AllCorridors")]
    pair = lambda k: (k[0], k[1])  # noqa: E731
    both = lambda c: [(c[0], c[1]), (c[1], c[0])]  # noqa: E731
    for scope, inc, cands, dirs, want in (
            ("Int", increments(tl("base"), tl("allcorridors"), pair), CAND, both, {LEG_PAIR}),
            ("Ext", increments(fileof(eb, "pTransferLimit"), fileof(eallc, "pTransferLimit"), pair),
             [c for c in CAND if not c[6]], both, set()),
            ("Ext external", increments(fileof(eb, "pExtTransferLimit"), EXT_ALLC[0], lambda k: (k[0], k[1], k[3])),
             [c for c in CAND if c[6]], lambda c: [(c[0], c[1], "Import"), (c[0], c[1], "Export")], set())):
        for c in cands:
            for g in dirs(c):
                prof = inc.get(g, {})
                flat = sorted(v for s in prof.values() for v in s)
                first = min(prof) if prof else None
                say(prof and flat[0] > 0 and flat[-1] == round(c[3] * c[4], 6) and first == c[2],
                    "%s %s: forced increment up to %s MW from %s, candidate %d x %.0f MW from %d"
                    % (scope, " to ".join(g[:2]) + ("" if len(g) == 2 else " " + g[2]),
                       flat[-1] if flat else 0, first, c[3], c[4], c[2]))
        extra = {frozenset(g[:2]) for g in inc} - {frozenset(c[:2]) for c in cands}
        say(extra == want, "%s: forced lines without a candidate %s (expected %s)"
            % (scope, sorted(map(sorted, extra)), sorted(map(sorted, want))))
    for rel, ext_scope in ((FREE_INT, False), (FREE_EXT, True)):
        rows = rows_of(rel)[1:]
        say(len(rows) == len([c for c in CAND if not (ext_scope and c[6])]) + 2
            and all(r[3] == "0" for r in rows[-2:]), "%s: %d rows, the last two closed" % (rel, len(rows)))
    say(len(rows_of(FREE_EXTX)) == 4 and all(r[1] in zones(fileof(efree, "zext")) for r in rows_of(FREE_EXTX)[1:]),
        "%s: 3 external candidates into zones of %s" % (FREE_EXTX, fileof(efree, "zext")))
    say(all(fileof(c, "modeltype") == "RMIP" for c in cols.values()), "every column solves as RMIP")

    print(" CBAMBan")
    later = {y for y in model_years(old[name("Int", "Base")]) if y >= BAN_FROM}
    for case, (src, out, dirs) in BAN_INT.items():
        s, o = table(src), table(out)
        good = list(s["idx"]) == list(o["idx"])
        for k in s["idx"]:
            if (k[0], k[1]) not in dirs:
                good &= s["lines"][s["idx"][k]] == o["lines"][o["idx"][k]]
                continue
            vs, vo = vals(s, k), vals(o, k)
            good &= all(vo[y] == (vs[y] if y < BAN_FROM else min(vs[y], BAN_CAP)) for y in vs)
        say(good, "%s: only %s change, from %d, capped at %g MW"
            % (out, ", ".join(" to ".join(d) for d in sorted(dirs)), BAN_FROM, BAN_CAP))
        rec = nonzero(out, later)
        say(all(rec.get(d) == SEASONS for d in dirs), "%s: each capped direction keeps a record in every season" % out)
    s, o = table(EXT_INT), table(BAN_EXT[0])
    good = list(s["idx"]) == list(o["idx"])
    for k in s["idx"]:
        if (k[0], k[1]) in BAN_EXT[1] and k[3] == "Export":
            vs, vo = vals(s, k), vals(o, k)
            good &= all(vo[y] == (vs[y] if y < BAN_FROM else 0.0) for y in vs)
        else:
            good &= s["lines"][s["idx"][k]] == o["lines"][o["idx"][k]]
    say(good, "%s: only the Export rows of %s change, 0 from %d"
        % (BAN_EXT[0], ", ".join(" to ".join(d) for d in sorted(BAN_EXT[1])), BAN_FROM))

    print(" NoNuke")
    base_ls, _, _ = lines_of(GEN)
    head = V.fields(base_ls[0])
    st, tech, status, capc = (head.index(c) for c in ("StYr", "tech", "Status", "Capacity"))
    last = max(model_years(old[name("Int", "Base")]))
    delay_ls, _, _ = lines_of(NUKE_DELAY)
    moved = sorted(V.fields(b)[V.G] for a, b in zip(base_ls, delay_ls) if a != b)
    say(len(base_ls) == len(delay_ls) and moved == sorted(NO_NUKE["NoNukeEU"][1]),
        "NoNukeEU moves the rows that EUNuclearDelay moves: %s" % ", ".join(moved))
    for s, (rel, rows, zs) in NO_NUKE.items():
        ls, _, _ = lines_of(rel)
        changed = [(V.fields(a), V.fields(b)) for a, b in zip(base_ls, ls) if a != b]
        say(len(ls) == len(base_ls) and sorted(b[V.G] for _, b in changed) == sorted(rows)
            and all([j for j in range(len(a)) if a[j] != b[j]] == [st] and b[st] == NO_NUKE_YEAR for a, b in changed),
            "%s: only the StYr of %s, set to %s" % (rel, ", ".join(rows), NO_NUKE_YEAR))
        left = [r[V.G] for r in rows_of(rel)[1:] if r[1] in zs and r[tech] == "Nuclear" and r[status] in ("2", "3")
                and V.num(r[capc]) > 0 and int(r[st]) <= last and r[V.G] not in NUKE_KEPT]
        say(not left, "%s: no new nuclear in %s up to %d (kept: %s)%s"
            % (s, ", ".join(sorted(zs)), last, ", ".join(sorted(NUKE_KEPT)), (": LEFT %s" % left) if left else ""))
    for case in FORCED + ("FreeExp",):
        c = cols.get(name("Int", case)) or old[name("Int", case)]
        say(c["pGenDataInput"] == GEN, "Int %s central reads %s" % (case, GEN))

    print(" columns")
    w = waves()
    say({k: len(v) for k, v in w.items()} == WAVE_SIZES and len(cols) == sum(WAVE_SIZES.values()),
        "waves %s, %d columns" % (", ".join("%s %d" % (k, len(v)) for k, v in w.items()), len(cols)))
    if (DATA / SCEN_OUT).exists():
        say(S.load(SCEN_OUT)[1] == cols, "%s reads back as the %d columns" % (SCEN_OUT, len(cols)))
    missing = sorted({v for c in cols.values() for v in c.values()
                      if v.endswith((".csv", ".opt")) and not (DATA / v).exists()})
    say(not missing, "every file named by the columns exists%s" % (": MISSING %s" % missing if missing else ""))
    seen, bad_cols = {}, []
    for k, c in cols.items():
        key = tuple(fileof(c, p) for p in ("zcmap", "zext", "y", "pHours", "pTransferLimit", "pNewTransmission",
                                           "pLossFactorInternal", "pExtTransferLimit", "pNewTransmissionExt"))
        if key not in seen:
            seen[key] = model_rules(c)
        if seen[key]:
            bad_cols.append((k, seen[key][:4]))
    say(not bad_cols, "input rules of the model hold on the %d columns (%d distinct border sets)%s"
        % (len(cols), len(seen), "".join("\n        %s %s" % b for b in bad_cols[:8])))
    pairs_ = [("Int", None), ("Ext", None)] + [("Int", s) for s in OLD_INT + NEW_INT if s != "CBAMBan"] \
        + [("Ext", s) for s in OLD_EXT]
    diverge = [(sc, s) for sc, s in pairs_
               if topology(cols[name(sc, "FreeExp", s)]) != topology(cols[name(sc, "AllCorridors", s)])]
    say(not diverge, "FreeExp and AllCorridors share one topology in the %d pairs of columns%s"
        % (len(pairs_), (": DIFFER %s" % diverge) if diverge else ""))
    for case in FORCED:
        cen = cols.get(name("Int", case)) or old[name("Int", case)]
        say(topology(cols[name("Int", case, "CBAMBan")]) == topology(cen), "Int %s CBAMBan keeps the topology" % case)
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    ap.add_argument("--prices", help="folder with the 8 staged price files (needed to build)")
    a = ap.parse_args()
    if not a.check:
        if not a.prices:
            die("--prices DIR is needed to build")
        build(a.prices)
    sys.exit(0 if check() else 1)
