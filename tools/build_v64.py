"""
v6.4 of 2026-12-07: every v6.3 run on the five year grid again, with the Turkish zonal demand of the TRZonal lot.
Writes the 286 columns of scenarios_v64.csv, in the order of the 32 lots of tools/run_v64.sh, and two demand files.

    python tools/build_v64.py            write the files, then check them
    python tools/build_v64.py --check    check only

Each v6.4 column is the v6.3 column of the same scope, case and sensitivity (scenarios_v63.csv, _screen, _screen2,
_artur, _freeexp_cbam, _freeexp_lot2, _projects) with two rows changed and nothing else:
    pDemandProfile    load/pDemandProfile_v6.csv                  -> load/pDemandProfile_v63_trzonal.csv
    pDemandForecast   load/pDemandForecast_v63.csv                -> load/pDemandForecast_v63_trzonal.csv
                      load/pDemandForecast_v6.csv (Ext columns)   -> load/pDemandForecast_v6_trzonal.csv (new)
                      load/pDemandForecast_v63_eudatacentres.csv  -> load/pDemandForecast_v63_eudatacentres_trzonal.csv (new)
A new forecast file is its source with the nine Turkish Peak rows of pDemandForecast_v63_trzonal.csv (zone peaks from
the zonal load factors, energy unchanged). The Turkish rows of the three sources are equal (checked), so every v6.4
column has the same Turkish demand. The two trzonal files come from tools/build_v63_trzonal.py and are only read here.
The six TRZonal columns of scenarios_v63_trunk.csv are not copied: their v6.4 twins (Base, BSSC, GECO, FreeExpTR) are.

Lots, launch order, one zip each in tools/run_v64.sh (within a lot the free expansion runs, the longest, come first):
   1        Int centrals: FreeExp, FreeExpTR, Base, BSSC, GECO, Onland2R, AllCorridors, ArTur, TCasp, AllProjects
   2        Ext centrals: FreeExp, Base, BSSC, GECO, Onland2R, AllCorridors, ArTur, TCasp, AllProjects
   3        routes and combinations: FreeExpAll, OnlandTR, OnlandGe, OnlandAz, OnlandAm, GECONoLeg, GECOArTur,
            Onland2RArTur, GECOTCasp, Onland2RTCasp
   4 to 24  one Int sensitivity each, the nine cases of lot 2 (eight for T24 and Fixed: Onland2R has no such column);
            world gas and CBAM first, then the borders, the EU, the Caucasus
  25 to 31  one Ext sensitivity each, the nine cases
  32        the rest: FreeExp Capex50, Capex75, Capex150, FreeExpTR WorldGasHigh and TRCapex50, TCasp KazPriceHigh and
            KazPriceLow
Each sensitivity lot holds the Base and every project under the same sensitivity, so one zip gives one complete tornado
bar per project. No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402
import build_v63_screen as S  # noqa: E402

DATA = V.DATA
SCEN_IN = ("scenarios_v63.csv", "scenarios_v63_screen.csv", "scenarios_v63_screen2.csv", "scenarios_v63_artur.csv",
           "scenarios_v63_freeexp_cbam.csv", "scenarios_v63_freeexp_lot2.csv", "scenarios_v63_projects.csv")
SCEN_OUT = "scenarios_v64.csv"
TAG_IN, TAG_OUT = "_v63_5y", "_v64_5y"
PROFILE = ("load/pDemandProfile_v6.csv", "load/pDemandProfile_v63_trzonal.csv")
ZONAL = "load/pDemandForecast_v63_trzonal.csv"
FORECAST = {"load/pDemandForecast_v63.csv": ZONAL,
            "load/pDemandForecast_v6.csv": "load/pDemandForecast_v6_trzonal.csv",
            "load/pDemandForecast_v63_eudatacentres.csv": "load/pDemandForecast_v63_eudatacentres_trzonal.csv"}
NEW_FORECAST = {k: v for k, v in FORECAST.items() if v != ZONAL}
ZCMAP = "zcmap_robg_v6.csv"
DEMAND_ROWS = ("pDemandProfile", "pDemandForecast")

# ---------------------------------------------------------------- lots
CASES = ("FreeExp", "Base", "BSSC", "GECO", "Onland2R", "AllCorridors", "ArTur", "TCasp", "AllProjects")
INT_SENS = ("WorldGasHigh", "WorldGasLow", "CBAMBan", "T24", "Fixed", "EU24NT", "EU26LEV", "EU26HEV", "EU24GA",
            "EU24DE", "NoNukeEU", "EUDataCentres", "EUNuclearDelay", "EUREPlan", "NoCTN", "NoNukeAM", "ArmeniaGasV61",
            "CaucasusGasNetback", "CaucasusRESigned", "GeorgiaPolicy", "RussiaOpen")
EXT_SENS = ("EUCBAM", "EU24NT", "EU24NTCBAM", "EU26LEV", "EU26HEV", "EU24GA", "EU24DE")
ROUTES = ("FreeExpAll", "OnlandTR", "OnlandGe", "OnlandAz", "OnlandAm", "GECONoLeg", "GECOArTur", "Onland2RArTur",
          "GECOTCasp", "Onland2RTCasp")
REST = (("FreeExp", "Capex50"), ("FreeExp", "Capex75"), ("FreeExp", "Capex150"), ("FreeExpTR", "WorldGasHigh"),
        ("FreeExpTR", "TRCapex50"), ("TCasp", "KazPriceHigh"), ("TCasp", "KazPriceLow"))
NO_V63 = {"Int_Onland2R_T24_v64_5y", "Int_Onland2R_Fixed_v64_5y"}  # never in v6.3, so not in v6.4


def die(msg):
    sys.exit("STOP: " + msg)


def name(scope, case, sens=None):
    return "_".join([scope, case] + ([sens] if sens else [])) + TAG_OUT


def twin(new):
    return new[:-len(TAG_OUT)] + TAG_IN


def lots():
    """[(label, [v6.4 column names])] in launch order."""
    out = [("int_centrals", [name("Int", c) for c in ("FreeExp", "FreeExpTR") + CASES[1:]]),
           ("ext_centrals", [name("Ext", c) for c in CASES]),
           ("routes_combos", [name("Int", c) for c in ROUTES])]
    out += [("int_" + s.lower(), [name("Int", c, s) for c in CASES]) for s in INT_SENS]
    out += [("ext_" + s.lower(), [name("Ext", c, s) for c in CASES]) for s in EXT_SENS]
    out.append(("rest", [name("Int", c, s) for c, s in REST]))
    return [(lab, [n for n in cols if n not in NO_V63]) for lab, cols in out]


# ---------------------------------------------------------------- demand files
def turkish_zones():
    rows = list(csv.reader(io.StringIO((DATA / ZCMAP).read_text(encoding="utf-8-sig"))))
    zones = {r[0] for r in rows[1:] if r and r[1] == "Turkiye"}
    if len(zones) != 9:
        die("%s: %d Turkish zones, expected 9" % (ZCMAP, len(zones)))
    return zones


def keyed_lines(rel):
    ls, bom, eol = V.read(rel)
    rows = {}
    for x in ls[1:]:
        k = tuple(V.fields(x)[:2])
        if k in rows:
            die("%s: row %s twice" % (rel, k))
        rows[k] = x
    return ls, bom, eol, rows


def forecast_twin(src):
    """src with the nine Turkish Peak rows of the zonal file, every other line byte for byte."""
    tr = turkish_zones()
    ls, bom, eol, _ = keyed_lines(src)
    zl, _, _, zrows = keyed_lines(ZONAL)
    if V.fields(ls[0]) != V.fields(zl[0]):
        die("%s and %s: headers differ" % (src, ZONAL))
    out, n = [ls[0]], 0
    for x in ls[1:]:
        k = tuple(V.fields(x)[:2])
        if k[0] in tr and k[1] == "Peak":
            end = x[len(x.rstrip("\r\n")):]
            out.append(zrows[k].rstrip("\r\n") + end)
            n += 1
        else:
            out.append(x)
    if n != 9:
        die("%s: %d Turkish Peak rows replaced, expected 9" % (src, n))
    return V.encode(out, bom)


def numbers(line):
    return [V.num(v) for v in V.fields(line)[2:]]


def close(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


# ---------------------------------------------------------------- products
def load_old():
    old = {}
    for f in SCEN_IN:
        _, c = S.load(f)
        clash = set(c) & set(old)
        if clash:
            die("columns in two scenario files: %s" % sorted(clash))
        old.update(c)
    return old


def products():
    old = load_old()
    lot_list = lots()
    cols = {}
    for _, names in lot_list:
        for n in names:
            if n in cols:
                die("%s in two lots" % n)
            if twin(n) not in old:
                die("%s: no v6.3 column %s" % (n, twin(n)))
            col = dict(old[twin(n)])
            if col["pDemandProfile"] != PROFILE[0]:
                die("%s: pDemandProfile is %s, expected %s" % (twin(n), col["pDemandProfile"], PROFILE[0]))
            if col["pDemandForecast"] not in FORECAST:
                die("%s: no zonal twin for %s" % (twin(n), col["pDemandForecast"]))
            col["pDemandProfile"] = PROFILE[1]
            col["pDemandForecast"] = FORECAST[col["pDemandForecast"]]
            cols[n] = col
    left = sorted(k for k in old if k.replace(TAG_IN, TAG_OUT) not in cols)
    if left:
        die("v6.3 columns in no lot: %s" % left)
    files = {SCEN_OUT: S.scenario_file(cols)}
    for src, out in NEW_FORECAST.items():
        files[out] = forecast_twin(src)
    return files, cols, old, lot_list


# ---------------------------------------------------------------- build and check
def build():
    print("Building in %s" % DATA)
    files, _, _, _ = products()
    clash = [k for k in files if (DATA / k).exists()]
    if clash:
        die("files already there, nothing written: %s" % ", ".join(clash))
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

    files, cols, old, lot_list = products()
    print("Checks")
    print(" files")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    for rel in (ZONAL, PROFILE[1]):
        say((DATA / rel).exists(), "%s exists (read only)" % rel)

    print(" demand")
    tr = turkish_zones()
    _, _, _, z = keyed_lines(ZONAL)
    _, _, _, base = keyed_lines("load/pDemandForecast_v63.csv")
    moved = sorted(k for k in base if not close(numbers(base[k]), numbers(z[k])))
    say(set(z) == set(base) and moved == sorted((t, "Peak") for t in tr),
        "%s differs from pDemandForecast_v63.csv on the nine Turkish Peak rows only" % ZONAL)
    for src, out in NEW_FORECAST.items():
        _, _, _, s = keyed_lines(src)
        _, _, _, o = keyed_lines(out)
        same_tr = all(close(numbers(s[k]), numbers(base[k])) for k in s if k[0] in tr)
        say(same_tr, "Turkish rows of %s equal those of pDemandForecast_v63.csv" % src)
        trp = [k for k in o if k[0] in tr and k[1] == "Peak"]
        say(len(trp) == 9 and all(o[k].rstrip("\r\n") == z[k].rstrip("\r\n") for k in trp),
            "%s: the nine Turkish Peak rows are those of %s" % (out, ZONAL))
        say(set(o) == set(s) and all(o[k] == s[k] for k in s if k not in trp),
            "%s: every other row equals %s byte for byte" % (out, src))
    years = V.fields(V.read(ZONAL)[0][0])[2:]
    for y in ("2025", "2030", "2040"):
        j = years.index(y)
        e = sum(numbers(z[(t, "Energy")])[j] for t in tr)
        p0 = sum(numbers(base[(t, "Peak")])[j] for t in tr)
        p1 = sum(numbers(z[(t, "Peak")])[j] for t in tr)
        print("        %s  Turkish energy %8.1f TWh, sum of zone peaks %6.0f MW in v6.3, %6.0f MW in v6.4"
              % (y, e / 1000, p0, p1))

    print(" columns")
    names = [n for _, ns in lot_list for n in ns]
    say(len(names) == len(set(names)) == len(old) == 286,
        "%d v6.4 columns, one per v6.3 column of the seven files (%d)" % (len(set(names)), len(old)))
    sizes = [len(ns) for _, ns in lot_list]
    say(len(lot_list) == 32 and sum(sizes) == 286 and max(sizes) <= 10 and min(sizes) >= 7,
        "%d lots of %d to %d columns" % (len(lot_list), min(sizes), max(sizes)))
    _, back = S.load(SCEN_OUT)
    say(list(back) == names and all(back[n] == cols[n] for n in names),
        "%s read back: columns in lot order, cells as built" % SCEN_OUT)
    bad = [n for n in names
           if {p: v for p, v in cols[n].items() if p not in DEMAND_ROWS}
           != {p: v for p, v in old[twin(n)].items() if p not in DEMAND_ROWS}]
    say(not bad, "every v6.4 column equals its v6.3 twin on every row but %s%s"
        % (" and ".join(DEMAND_ROWS), (": " + ", ".join(bad[:5])) if bad else ""))
    pairs = {}
    for n in names:
        key = (old[twin(n)]["pDemandForecast"], cols[n]["pDemandForecast"])
        pairs[key] = pairs.get(key, 0) + 1
    say(all(FORECAST[a] == b for a, b in pairs) and all(cols[n]["pDemandProfile"] == PROFILE[1] for n in names),
        "demand rows swapped as planned")
    for (a, b), k in sorted(pairs.items()):
        print("        %3d columns  %s -> %s" % (k, a, b))
    used = sorted({v for c in cols.values() for v in c.values() if v.endswith((".csv", ".opt"))})
    miss = [v for v in used if not (DATA / v).exists()]
    say(not miss, "the %d files named by the columns exist%s" % (len(used), (": " + ", ".join(miss)) if miss else ""))

    print(" lots")
    for i, (lab, ns) in enumerate(lot_list, 1):
        print("   %2d %-22s %2d  %s" % (i, lab, len(ns), " ".join(n[:-len(TAG_OUT)] for n in ns)))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
