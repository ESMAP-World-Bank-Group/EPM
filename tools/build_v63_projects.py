"""
v6.3 project runs of 2026-12-04 on the five year grid, the rest of the v6.3 plan after screen 2, ArTur and the FreeExp
lots: the onshore routes one by one, AllProjects (central and its tornado), TCasp (central, its tornado, two Kazakh
price variants) and two options. Writes the 71 columns of scenarios_v63_projects.csv and the files they need.

    python tools/build_v63_projects.py            write the files, then check them
    python tools/build_v63_projects.py --check    check only

Projects, as in v6.1 and v6.2 (sizes and costs of capex_interconnectors_expost_v6.csv):
    ArTur      Armenia to EastAna, both ways, 500 MW in every season from 2032, 0 before (as tools/build_v63_artur.py)
    AraZ       Armenia to AzerbaijanMain, both ways, 500 MW from 2032, 0 before (as Int_AllProjects_5y of v6.1)
    TCasp      AzerbaijanMain to Kazakhstan, Import and Export, 1,000 MW from 2035, 0 before (as Int_TCasp_v62_5y)
    Greece leg of the EWTC: Trakia to Greece, Import and Export, plus 775 MW from 2034 (as Int_EWTC_v62_5y); a cell at
               0 in the parent stays 0, so the export ban of CBAMBan holds
    Routes     the rows of the Onland2R border file that differ from the Base one, by route (v6.2 lot 1 definitions):
               OnlandTR = Bulgaria to Trakia and EastAna to Trakia; OnlandGe adds EastAna to Georgia; OnlandAz adds
               AzerbaijanMain to Nakhchivan and Nakhchivan to EastAna; OnlandAm = OnlandTR plus ArTur

Groups, one zip each in tools/run_v63_projects.sh:
  G1   9 runs  Int_FreeExpAll: Int_FreeExpTR plus ArTur and AraZ as internal candidates (the closed Armenia to EastAna
               row opened) and TCasp and the Greece leg as external candidates (trade/pNewTransmissionExt_robg_freeexp.csv,
               the file of the v5 FreeExp runs), costs of capex_interconnectors_expost_v6.csv
               Int_FreeExpTR_TRCapex50: Int_FreeExpTR with the 16 Turkish internal candidates at half cost
               Int_AllProjects, Ext_AllProjects: the AllCorridors column of the scope plus ArTur, AraZ, TCasp and the
               Greece leg
               Int_OnlandTR, Int_OnlandGe, Int_OnlandAz, Int_OnlandAm: Int_Onland2R with the route border file
               Int_GECONoLeg: Int_GECO without the Albertirsa leg (Hungary to Romania back to the Base limits)
  G2  34 runs  TCasp: Int and Ext central, the 21 Int and 7 Ext sensitivities of the ArTur tornado, Onland2R and GECO
               plus TCasp, Int_TCasp_KazPriceHigh and Int_TCasp_KazPriceLow (Kazakh import and export prices times 1.2
               and 0.8; Kazakhstan has no link in the Base, so Int_Base_v63_5y stays the reference); each is the Base
               column of its sensitivity with the TCasp external limit file
  G3  28 runs  AllProjects on the same 21 Int and 7 Ext sensitivities; each is the AllCorridors column of its
               sensitivity with the AllProjects border and external limit files
T24 reuses trade/pExtTransferLimit_robg_tcasp_v62.csv for TCasp when the rule rebuilds it byte for byte from
trade/pExtTransferLimit_robg_v62.csv (checked). No existing file is changed: every file is created, and the script
stops if one already exists.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402
import build_v63_screen as S  # noqa: E402
import build_v63_screen2 as S2  # noqa: E402
import build_v63_artur as A  # noqa: E402

DATA = V.DATA
SCEN_OUT = "scenarios_v63_projects.csv"
SCEN_IN = ("scenarios_v63.csv", "scenarios_v63_screen.csv", "scenarios_v63_screen2.csv", "scenarios_v63_artur.csv",
           "scenarios_v63_freeexp_cbam.csv", "scenarios_v63_freeexp_lot2.csv", "scenarios_v63_trunk.csv")
tl = S2.tl
die = S2.die
name = S2.name
SEASONS = ("Q1", "Q2", "Q3", "Q4")
CAPEX = "capex_interconnectors_expost_v6.csv"
XL = "trade/pExtTransferLimit_%s.csv"

# ---------------------------------------------------------------- projects
LINES = {"ArTur": (("Armenia", "EastAna"), 2032, "500.0"), "AraZ": (("Armenia", "AzerbaijanMain"), 2032, "500.0")}
TCASP = (("AzerbaijanMain", "Kazakhstan"), 2035, "1000.0")
LEG = (("Trakia", "Greece"), 2034, 775.0)
CAPEX_ROWS = {"ArTur": ("ArTur", "Armenia", "EastAna"), "AraZ": ("ArAz", "Armenia", "AzerbaijanMain"),
              "TCasp": ("TCasp", "AzerbaijanMain", "Kazakhstan"), "Leg": ("EWTC", "Trakia", "Greece")}

# ---------------------------------------------------------------- routes and options
ROUTE_PAIRS = {
    "TR": {frozenset(("Bulgaria", "Trakia")), frozenset(("EastAna", "Trakia"))},
    "Ge": {frozenset(("EastAna", "Georgia"))},
    "Az": {frozenset(("AzerbaijanMain", "Nakhchivan")), frozenset(("EastAna", "Nakhchivan"))},
}
ROUTES = {  # case: (border file, route groups taken from the Onland2R file, v6.2 file of the same route or None)
    "OnlandTR": (tl("onlandtr"), ("TR",), tl("onlandtr", "v62")),
    "OnlandGe": (tl("onlandge"), ("TR", "Ge"), tl("onlandge", "v62")),
    "OnlandAz": (tl("onlandaz"), ("TR", "Az"), tl("onlandaz", "v62")),
    "OnlandAm": (tl("onlandam"), ("TR",), None),  # plus ArTur
}
NOLEG = tl("geco_noleg")
FREE_TR = "trade/pNewTransmission_robg_freeexp_tr_v63.csv"
FREE_HALF = "trade/pNewTransmission_robg_freeexp_tr_trcapex50_v63.csv"
FREE_ALL = "trade/pNewTransmission_robg_freeexp_all_v63.csv"
FREE_ALL_EXT = "trade/pNewTransmissionExt_robg_freeexp.csv"  # existing: TCasp and the Greece leg
HALF, N_TR, COUNTRY_TR = 0.5, 16, "Turkiye"
HEAD = S2.NT_HEAD.split(",")
FROM_, TO_, ENTRY, MAXL, CAPL, COST = (HEAD.index(h) for h in ("From", "To", "EarliestEntry", "MaximumNumOfLines",
                                                                 "CapacityPerLine", "CostPerLine"))

# ---------------------------------------------------------------- AllProjects and TCasp files: their parent
ALLP_TL = {
    tl("allprojects"): tl("allcorridors"),
    tl("allprojects", "cbam_v63"): tl("allcorridors", "cbam_v63"),
    tl("allprojects", "noctn_v63"): tl("allcorridors", "noctn_v63"),
    tl("allprojects_fixed"): tl("allcorridors_fixed"),
    tl("allprojects_t24"): tl("allcorridors_t24"),
    "trade/pTransferLimit_ext_allprojects_v63.csv": "trade/pTransferLimit_ext_onland2r_v62.csv",
}
ALLP_EXT = {
    XL % "robg_allprojects_v63": XL % "robg_v63",
    XL % "robg_allprojects_v63_cbam": XL % "robg_v63_cbam",
    XL % "robg_allprojects_v63_fixed": XL % "robg_v63_fixed",
    XL % "robg_allprojects_russiaopen_v63": XL % "robg_russiaopen_v63",
    XL % "robg_allprojects_t24_v63": XL % "robg_v62",
    XL % "ext_allprojects_v63": XL % "ext_allcorridors_v63",
}
TCASP_EXT = {
    XL % "robg_tcasp_v63": XL % "robg_v63",
    XL % "robg_tcasp_v63_cbam": XL % "robg_v63_cbam",
    XL % "robg_tcasp_v63_fixed": XL % "robg_v63_fixed",
    XL % "robg_tcasp_russiaopen_v63": XL % "robg_russiaopen_v63",
    XL % "ext_tcasp_v63": XL % "ext_v62",
}
TCASP_REUSED = {XL % "robg_tcasp_v62": XL % "robg_v62"}  # existing file, rebuilt by the rule in the check
EWTC_V62 = XL % "robg_ewtc_v62"  # v6.2 Greece leg file, to compare the leg rows

# ---------------------------------------------------------------- Kazakh prices
KAZ = "Kazakhstan"
PRICES = {"pTradePrice": "trade/pTradePrice_robg_v6.csv", "pTradePriceExport": "trade/pTradePriceExport_robg_v6.csv"}
KAZ_CASES = {"KazPriceHigh": 1.2, "KazPriceLow": 0.8}


def price_file(parent, sens):
    return parent.replace("_robg_v6.csv", "_robg_%s_v63.csv" % sens.lower())


# ---------------------------------------------------------------- columns
INT_SENS = A.ARMENIA + A.OTHER_INT
EXT_SENS = A.EXT
TCASP_COMBINED = {"Onland2RTCasp": "Onland2R", "GECOTCasp": "GECO"}
GROUP_SIZES = {"G1": 9, "G2": 34, "G3": 28}


def groups():
    g1 = ([name("Int", "FreeExpAll"), name("Int", "FreeExpTR", "TRCapex50"), name("Int", "AllProjects"),
           name("Ext", "AllProjects")] + [name("Int", c) for c in ROUTES] + [name("Int", "GECONoLeg")])
    g2 = ([name("Int", "TCasp"), name("Ext", "TCasp")] + [name("Int", "TCasp", s) for s in INT_SENS]
          + [name("Ext", "TCasp", s) for s in EXT_SENS] + [name("Int", c) for c in TCASP_COMBINED]
          + [name("Int", "TCasp", s) for s in KAZ_CASES])
    g3 = [name("Int", "AllProjects", s) for s in INT_SENS] + [name("Ext", "AllProjects", s) for s in EXT_SENS]
    return {"G1": g1, "G2": g2, "G3": g3}


def inverse(mapping, parent_file, col_name):
    hit = [k for k, v in mapping.items() if v == parent_file]
    if len(hit) != 1:
        die("%s: file %s of its parent has %d variants" % (col_name, parent_file, len(hit)))
    return hit[0]


def spec(col_name, old):
    """Parent column and the parameters swapped, for a column of this lot."""
    scope, case = col_name.split("_")[:2]
    sens = col_name.split("_")[2] if col_name.count("_") == 4 else None
    if case in ROUTES:
        return name(scope, "Onland2R"), {"pTransferLimit": ROUTES[case][0]}
    if case == "GECONoLeg":
        return name(scope, "GECO"), {"pTransferLimit": NOLEG}
    if case == "FreeExpTR" and sens == "TRCapex50":
        return name(scope, "FreeExpTR"), {"pNewTransmission": FREE_HALF}
    if case == "FreeExpAll":
        return name(scope, "FreeExpTR"), {"pNewTransmission": FREE_ALL, "pNewTransmissionExt": FREE_ALL_EXT}
    if case == "AllProjects":
        parent = name(scope, "AllCorridors", sens)
        if parent not in old:
            die("%s: parent column %s missing" % (col_name, parent))
        p = old[parent]
        return parent, {"pTransferLimit": inverse(ALLP_TL, p["pTransferLimit"], col_name),
                        "pExtTransferLimit": inverse(ALLP_EXT, p["pExtTransferLimit"], col_name)}
    if case == "TCasp" or case in TCASP_COMBINED:
        if case in TCASP_COMBINED:
            parent = name(scope, TCASP_COMBINED[case])
        else:
            parent = name(scope, "Base", None if sens in KAZ_CASES else sens)
        if parent not in old:
            die("%s: parent column %s missing" % (col_name, parent))
        p = old[parent]
        sw = {"pExtTransferLimit": inverse({**TCASP_EXT, **TCASP_REUSED}, p["pExtTransferLimit"], col_name)}
        if sens in KAZ_CASES:
            for prm, f in PRICES.items():
                if p[prm] != f:
                    die("%s: %s of %s is %s, expected %s" % (col_name, prm, parent, p[prm], f))
                sw[prm] = price_file(f, sens)
        return parent, sw
    die("%s: no rule for this column" % col_name)


# ---------------------------------------------------------------- files
def line_rows(rel, project):
    """The 8 rows of an internal line, in the column layout of rel."""
    pair, frm, mw = LINES[project]
    t = S2.table(rel)
    if t["head"][:t["nkey"]] != ["z", "z2", "q"]:
        die("%s: key columns %s" % (rel, t["head"][:t["nkey"]]))
    return [",".join([a, b, q] + ["0.0" if y < frm else mw for _, y in t["years"]])
            for a, b in (pair, pair[::-1]) for q in SEASONS]


def with_lines(parent, projects):
    t = S2.table(parent)
    add = []
    for pr in projects:
        pair = LINES[pr][0]
        there = [k for k in t["idx"] if (k[0], k[1]) in (pair, pair[::-1])]
        if there:
            die("%s already holds %s" % (parent, there))
        add += line_rows(parent, pr)
    return S2.emit(t, t["lines"] + add)


def ext_with(parent, projects):
    """parent with TCasp set (0 before, 1,000 MW from 2035) and, for 'Leg', 775 MW added from 2034 to every
    Trakia to Greece cell that is not 0."""
    t = S2.table(parent)
    if t["head"][:t["nkey"]] != ["z", "zext", "q", ""]:
        die("%s: key columns %s" % (parent, t["head"][:t["nkey"]]))
    lines, hits = list(t["lines"]), {"TCasp": 0, "Leg": 0}
    for k, i in t["idx"].items():
        f = S2.row(t, k)
        if "TCasp" in projects and (k[0], k[1]) == TCASP[0]:
            for j, y in t["years"]:
                if V.num(f[j]):
                    die("%s %s %d: %s, expected 0 before TCasp" % (parent, k, y, f[j]))
                if y >= TCASP[1]:
                    f[j] = TCASP[2]
            hits["TCasp"] += 1
        elif "Leg" in projects and (k[0], k[1]) == LEG[0]:
            for j, y in t["years"]:
                v = V.num(f[j])
                if y >= LEG[1] and v:
                    f[j] = "%g" % (v + LEG[2])
            hits["Leg"] += 1
        else:
            continue
        lines[i] = ",".join(f)
    for pr in projects:
        if hits[pr] != 8:
            die("%s: %d rows for %s, expected 8" % (parent, hits[pr], pr))
    return S2.emit(t, lines)


def route_diff():
    """The Onland2R rows that differ from the Base, split by route group."""
    changed, added = S2.diff(tl("base"), tl("onland2r"))
    pairs = {frozenset(k[:2]) for k in list(changed) + added}
    if pairs != set().union(*ROUTE_PAIRS.values()):
        die("Onland2R differs from the Base on %s" % sorted(map(sorted, pairs)))
    return changed, added


def route_part(d, grp):
    keep = set().union(*(ROUTE_PAIRS[g] for g in grp))
    changed, added = d
    return ({k: c for k, c in changed.items() if frozenset(k[:2]) in keep},
            [k for k in added if frozenset(k[:2]) in keep])


def noleg_file():
    """GECO with the Hungary to Romania cells back to the Base values."""
    changed, added = S2.diff(tl("base"), tl("geco"))
    if any(frozenset(k[:2]) == S2.LEG_PAIR for k in added):
        die("%s adds a Hungary to Romania row" % tl("geco"))
    back = {k: {j: (n, o) for j, (o, n) in c.items()} for k, c in changed.items() if frozenset(k[:2]) == S2.LEG_PAIR}
    if len(back) != 8:
        die("%s: %d Hungary to Romania rows changed against the Base, expected 8" % (tl("geco"), len(back)))
    return S2.apply(tl("geco"), (back, []), tl("base"))


def capex(project):
    key = CAPEX_ROWS[project]
    rows = [r for r in S2.rows_of(CAPEX)[1:] if tuple(r[:3]) == key]
    if len(rows) != 1:
        die("%s: %d rows for %s" % (CAPEX, len(rows), key))
    head = S2.rows_of(CAPEX)[0]
    r = dict(zip(head, rows[0]))
    return float(r["capacity_mw"]), int(r["capex_reference_musd"])


def cand_line(project):
    pair, frm, _ = LINES[project]
    mw, cost = capex(project)
    if "%.1f" % mw != LINES[project][2]:
        die("%s: %s MW in %s, %s in the line rows" % (project, mw, CAPEX, LINES[project][2]))
    return "%s,%s,%d,1,%.1f,%d,%d,%d" % (pair[0], pair[1], frm, mw, cost, S2.LIFE, S2.STATUS_CAND)


def free_all_file():
    """FreeExpTR candidates with the closed Armenia to EastAna row opened as ArTur and AraZ appended."""
    ls, bom, eol = S2.lines_of(FREE_TR)
    if ls[0].rstrip("\r\n") != S2.NT_HEAD:
        die("%s: header %s" % (FREE_TR, ls[0].rstrip("\r\n")))
    body = [x.rstrip("\r\n") for x in ls]
    pairs = [frozenset(V.fields(x)[:2]) for x in body[1:]]
    art, araz = frozenset(LINES["ArTur"][0]), frozenset(LINES["AraZ"][0])
    if pairs.count(art) != 1 or araz in pairs:
        die("%s: ArTur rows %d, AraZ rows %d, expected 1 and 0" % (FREE_TR, pairs.count(art), pairs.count(araz)))
    i = pairs.index(art) + 1
    if V.fields(body[i])[MAXL] != "0":
        die("%s: the Armenia to EastAna row is not closed" % FREE_TR)
    body[i] = cand_line("ArTur")
    body.append(cand_line("AraZ"))
    return V.encode([eol.join(body) + (eol if ls[-1].endswith("\n") else "")], bom)


def turkish_zones(old):
    return {r[0] for r in S2.rows_of(S2.fileof(old[name("Int", "FreeExpTR")], "zcmap"))[1:] if r[1] == COUNTRY_TR}


def half_file(tr):
    """FreeExpTR candidates with the cost of the open rows with both ends in Turkiye halved."""
    ls, bom, _ = S2.lines_of(FREE_TR)
    out, n = list(ls), 0
    for i, x in enumerate(ls[1:], 1):
        f = V.fields(x)
        if set(f[:2]) <= tr and f[MAXL] != "0" and f[MAXL] == "10":
            f[COST] = V.fmt1(V.num(f[COST]) * HALF)
            out[i] = ",".join(f) + x[len(x.rstrip("\r\n")):]
            n += 1
    if n != N_TR:
        die("%s: %d Turkish internal candidates, expected %d" % (FREE_TR, n, N_TR))
    return V.encode(out, bom)


def kaz_prices(parent, factor):
    """parent with every Kazakhstan price times factor."""
    ls, bom, _ = S2.lines_of(parent)
    head = V.fields(ls[0])
    if head[:4] != ["zext", "q", "d", "year"]:
        die("%s: header %s" % (parent, head[:5]))
    out, n = list(ls), 0
    for i, x in enumerate(ls[1:], 1):
        f = V.fields(x)
        if f[0] != KAZ:
            continue
        f[4:] = ["%.10g" % round(V.num(v) * factor, 6) for v in f[4:]]
        out[i] = ",".join(f) + x[len(x.rstrip("\r\n")):]
        n += 1
    if not n:
        die("%s: no Kazakhstan row" % parent)
    return V.encode(out, bom)


def load_old():
    old = {}
    for f in SCEN_IN:
        _, c = S.load(f)
        clash = set(c) & set(old)
        if clash:
            die("columns in two scenario files: %s" % sorted(clash))
        old.update(c)
    return old


def columns(old):
    order = [x[0] for x in S.load("scenarios_v63.csv")[0][1:]]
    cols = {}
    for col_name in (k for g in groups().values() for k in g):
        if col_name in old:
            die("%s already in a v6.3 scenario file" % col_name)
        parent, sw = spec(col_name, old)
        if parent not in old:
            die("%s: parent column %s missing" % (col_name, parent))
        missing = [p for p in sw if p not in order]
        if missing:
            die("%s: parameters %s are not rows of the scenario files" % (col_name, missing))
        col = dict(old[parent])
        col.update(sw)
        cols[col_name] = col
    return cols


def products():
    S2.MEM.clear()
    S2._TABLES.clear()
    old = load_old()
    files = {}
    d = route_diff()
    for case, (out, grp, _) in ROUTES.items():
        if case != "OnlandAm":
            S2.put(files, out, S2.apply(tl("base"), route_part(d, grp), tl("onland2r")))
    S2.put(files, ROUTES["OnlandAm"][0], with_lines(ROUTES["OnlandTR"][0], ("ArTur",)))
    S2.put(files, NOLEG, noleg_file())
    for out, parent in ALLP_TL.items():
        S2.put(files, out, with_lines(parent, ("ArTur", "AraZ")))
    for out, parent in ALLP_EXT.items():
        S2.put(files, out, ext_with(parent, ("TCasp", "Leg")))
    for out, parent in TCASP_EXT.items():
        S2.put(files, out, ext_with(parent, ("TCasp",)))
    for sens, factor in KAZ_CASES.items():
        for parent in PRICES.values():
            S2.put(files, price_file(parent, sens), kaz_prices(parent, factor))
    S2.put(files, FREE_HALF, half_file(turkish_zones(old)))
    S2.put(files, FREE_ALL, free_all_file())
    cols = columns(old)
    S2.put(files, SCEN_OUT, S.scenario_file(cols))
    return files, cols, old


# ---------------------------------------------------------------- build and check
def build():
    print("Building in %s" % DATA)
    files, _, _ = products()
    clash = [k for k in files if (DATA / k).exists()]
    if clash:
        die("files already there, nothing written: %s" % ", ".join(clash))
    for rel, data in files.items():
        with open(DATA / rel, "xb") as fh:
            fh.write(data)
        print("  written %s, %d lines" % (rel, data.count(b"\n")))


def line_keys(projects):
    return sorted((a, b, q) for pr in projects for a, b in (LINES[pr][0], LINES[pr][0][::-1]) for q in SEASONS)


def line_values_ok(t, keys):
    for k in keys:
        pr = next(p for p in LINES if frozenset(k[:2]) == frozenset(LINES[p][0]))
        _, frm, mw = LINES[pr]
        if any(v != (0.0 if y < frm else float(mw)) for y, v in S2.vals(t, k).items()):
            return False
    return True


def ext_ok(parent, out, projects):
    """Only the TCasp rows (0, then 1,000 from 2035) and the Greece leg rows (+775 from 2034 where not 0) differ."""
    changed, added = S2.diff(parent, out)
    if added:
        return False
    tp, to = S2.table(parent), S2.table(out)
    want = set()
    for k in tp["idx"]:
        pair = (k[0], k[1])
        if "TCasp" in projects and pair == TCASP[0]:
            want.add(k)
            if any(v != (float(TCASP[2]) if y >= TCASP[1] else 0.0) for y, v in S2.vals(to, k).items()):
                return False
        elif "Leg" in projects and pair == LEG[0]:
            vp = S2.vals(tp, k)
            if any(v != vp[y] + (LEG[2] if y >= LEG[1] and vp[y] else 0.0) for y, v in S2.vals(to, k).items()):
                return False
            if any(vp[y] for y in vp if y >= LEG[1]):
                want.add(k)
    return set(changed) == want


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
    for out, parent in TCASP_REUSED.items():
        say(ext_with(parent, ("TCasp",)) == S2.raw(out), "the rule rebuilds %s from %s byte for byte" % (out, parent))

    d = S2.numeric(route_diff())
    for case, (out, grp, v62) in ROUTES.items():
        got = S2.numeric(S2.diff(tl("base"), out))
        if case == "OnlandAm":
            changed, added = S2.diff(ROUTES["OnlandTR"][0], out)
            good = not changed and sorted(added) == line_keys(("ArTur",)) \
                and line_values_ok(S2.table(out), added)
            say(good, "%s = %s plus the 8 ArTur rows" % (out, ROUTES["OnlandTR"][0]))
            continue
        keep = set().union(*(ROUTE_PAIRS[g] for g in grp))
        want = ({k: c for k, c in d[0].items() if frozenset(k[:2]) in keep},
                sorted(k for k in d[1] if frozenset(k[:2]) in keep))
        say(got == want, "%s = the v6.3 Base plus the Onland2R rows of %s" % (out, ", ".join(grp)))
        say(got == S2.numeric(S2.diff(tl("base", "v62"), v62)),
            "%s changes the v6.3 Base as %s changes the v6.2 Base" % (out, v62))

    got = S2.numeric(S2.diff(tl("base"), NOLEG))
    gc, ga = S2.diff(tl("base"), tl("geco"))
    want = S2.numeric(({k: c for k, c in gc.items() if frozenset(k[:2]) != S2.LEG_PAIR}, ga))
    pairs = {frozenset(k[:2]) for k in list(got[0]) + got[1]}
    say(got == want and len(gc) - len(want[0]) == 8 and S2.LEG_PAIR not in pairs,
        "%s = GECO with the 8 Hungary to Romania rows at the Base values (differs from the Base on %s)"
        % (NOLEG, ", ".join("-".join(sorted(p)) for p in sorted(pairs, key=sorted))))

    for out, parent in ALLP_TL.items():
        changed, added = S2.diff(parent, out)
        say(not changed and sorted(added) == line_keys(("ArTur", "AraZ")) and line_values_ok(S2.table(out), added),
            "%s = %s plus the 8 ArTur and 8 AraZ rows" % (out, parent))
    for out, parent in ALLP_EXT.items():
        say(ext_ok(parent, out, ("TCasp", "Leg")), "%s = %s with TCasp and the Greece leg" % (out, parent))
    for out, parent in TCASP_EXT.items():
        say(ext_ok(parent, out, ("TCasp",)), "%s = %s with TCasp" % (out, parent))
    tc = S2.table(XL % "robg_tcasp_v62")
    t63 = S2.table(XL % "robg_tcasp_v63")
    keys = [k for k in t63["idx"] if (k[0], k[1]) == TCASP[0]]
    say(all(S2.vals(t63, k) == S2.vals(tc, k) for k in keys), "TCasp rows equal those of Int_TCasp_v62_5y")
    te, ta = S2.table(EWTC_V62), S2.table(XL % "robg_allprojects_v63")
    keys = [k for k in ta["idx"] if (k[0], k[1]) == LEG[0]]
    say(len(keys) == 8 and all(S2.vals(ta, k) == S2.vals(te, k) for k in keys),
        "Greece leg rows of %s equal those of Int_EWTC_v62_5y" % (XL % "robg_allprojects_v63"))

    for sens, factor in KAZ_CASES.items():
        for parent in PRICES.values():
            out = price_file(parent, sens)
            a, b = S2.rows_of(parent), S2.rows_of(out)
            good = len(a) == len(b) and a[0] == b[0]
            n = 0
            for ra, rb in zip(a[1:], b[1:]):
                if ra[0] != KAZ:
                    good &= ra == rb
                    continue
                n += 1
                good &= ra[:4] == rb[:4] and all(abs(V.num(y) - V.num(x) * factor) < 1e-6 for x, y in zip(ra[4:], rb[4:]))
            say(good and n > 0, "%s = %s with the %d Kazakhstan rows times %g" % (out, parent, n, factor))

    tr = turkish_zones(old)
    a, b = S2.rows_of(FREE_TR), S2.rows_of(FREE_HALF)
    diffs = [(ra, rb) for ra, rb in zip(a, b) if ra != rb]
    say(len(a) == len(b) and len(diffs) == N_TR
        and all(set(ra[:2]) <= tr and ra[:COST] == rb[:COST] and ra[COST + 1:] == rb[COST + 1:]
                and V.num(rb[COST]) == V.num(ra[COST]) * HALF for ra, rb in diffs),
        "%s = %s with the %d Turkish internal costs halved (%s)"
        % (FREE_HALF, FREE_TR, N_TR, ", ".join(sorted({"%s to %s" % (ra[COST], rb[COST]) for ra, rb in diffs}))))
    a, b = S2.rows_of(FREE_TR), S2.rows_of(FREE_ALL)
    want = [cand_line("ArTur").split(","), cand_line("AraZ").split(",")]
    art = [i for i, r in enumerate(a) if frozenset(r[:2]) == frozenset(LINES["ArTur"][0])]
    good = len(b) == len(a) + 1 and len(art) == 1 and b[art[0]] == want[0] and b[-1] == want[1]
    good &= all(ra == rb for i, (ra, rb) in enumerate(zip(a, b)) if i not in art)
    say(good, "%s = %s with ArTur opened (%s) and AraZ added (%s)"
        % (FREE_ALL, FREE_TR, ",".join(want[0][2:6]), ",".join(want[1][2:6])))
    x = S2.rows_of(FREE_ALL_EXT)
    good = x[0] == HEAD and len(x) == 3
    for r, pr, (pair, frm) in zip(x[1:], ("TCasp", "Leg"), ((TCASP[0], TCASP[1]), (LEG[0], LEG[1]))):
        mw, cost = capex(pr)
        good &= tuple(r[:2]) == pair and int(r[ENTRY]) == frm and r[MAXL] == "1" and V.num(r[CAPL]) == mw \
            and V.num(r[COST]) == cost
    say(good, "%s holds TCasp and the Greece leg at the size, year and cost of %s" % (FREE_ALL_EXT, CAPEX))

    print(" columns")
    g = groups()
    say({k: len(v) for k, v in g.items()} == GROUP_SIZES and len(cols) == sum(GROUP_SIZES.values())
        and len(set(cols)) == len(cols),
        "groups %s, %d columns" % (", ".join("%s %d" % (k, len(v)) for k, v in g.items()), len(cols)))
    if (DATA / SCEN_OUT).exists():
        say(S.load(SCEN_OUT)[1] == cols, "%s reads back as the %d columns" % (SCEN_OUT, len(cols)))
    bad = []
    for k, c in cols.items():
        parent, sw = spec(k, old)
        dif = {p: c[p] for p in c if c[p] != old[parent].get(p)}
        if dif != sw:
            bad.append(k)
    say(not bad, "each column = its parent with only the files of its rule%s" % ((": DIFFER %s" % bad) if bad else ""))
    missing = sorted({v for c in cols.values() for v in c.values()
                      if v.endswith((".csv", ".opt")) and not (DATA / v).exists()})
    say(not missing, "every file named by the columns exists%s" % (": MISSING %s" % missing if missing else ""))

    seen, bad_cols, topo = {}, [], {}
    for k, c in cols.items():
        key = tuple(S2.fileof(c, p) for p in ("zcmap", "zext", "y", "pHours", "pTransferLimit", "pNewTransmission",
                                              "pLossFactorInternal", "pExtTransferLimit", "pNewTransmissionExt"))
        if key not in seen:
            seen[key] = S2.model_rules(c)
        if seen[key]:
            bad_cols.append((k, seen[key][:4]))
        parent, _ = spec(k, old)
        (ci, ce), (pi, pe) = S2.topology(c), S2.topology(old[parent])
        sig = ("+" + " ".join(sorted("-".join(sorted(p)) for p in ci - pi)) if ci - pi else "",
               "-" + " ".join(sorted("-".join(sorted(p)) for p in pi - ci)) if pi - ci else "",
               "+ext " + " ".join(sorted("-".join(p) for p in ce - pe)) if ce - pe else "",
               "-ext " + " ".join(sorted("-".join(p) for p in pe - ce)) if pe - ce else "")
        topo.setdefault(" ".join(s for s in sig if s) or "same", []).append(k)
    say(not bad_cols, "input rules of the model hold on the %d columns (%d distinct border sets)%s"
        % (len(cols), len(seen), "".join("\n        %s %s" % b for b in bad_cols[:8])))
    print("  topology against the parent column:")
    for s, ks in sorted(topo.items()):
        print("        %-60s %2d columns, e.g. %s" % (s, len(ks), ks[0]))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
