"""
v6.3 runs with the Turkish zonal demand (TRZonal), the trunk alone and the Thrace exit alone, 2026-12-04, on the
five year grid. Writes six columns in scenarios_v63_trunk.csv and the three border files they need.

    python tools/build_v63_trunk.py            write the files, then check them
    python tools/build_v63_trunk.py --check    check only

Zonal demand. load/pDemandProfile_v63_trzonal.csv and load/pDemandForecast_v63_trzonal.csv were written by
tools/build_v63_trzonal.py (it needs a workbook that stays outside git and DVC, so this script only reads the two
files). Each TRZonal column swaps pDemandProfile and pDemandForecast of its parent for these two files.

Trunk alone. EastAna to Trakia, 3,000 MW both ways from 2031, as in the Onland2R case.
  trade/pTransferLimit_robg_trunk_hvdc_v63.csv      pTransferLimit_robg_base_hvdc_v63.csv plus the 8 EastAna<->Trakia
                                                    rows of pTransferLimit_robg_onland2r_hvdc_v63.csv as they are
  trade/pLossFactorInternal_robg_trunk_hvdc_v63.csv pLossFactorInternal_robg_hvdc_v6.csv plus the 2 EastAna<->Trakia
                                                    rows of pLossFactorInternal_robg_onland2r_hvdc_v62.csv (0.035)
Thrace exit alone. 2,000 MW more on Trakia<->Bulgaria from 2031, as in the Onland2R case.
  trade/pTransferLimit_robg_exit_hvdc_v63.csv       pTransferLimit_robg_base_hvdc_v63.csv with its 8 Trakia<->Bulgaria
                                                    rows replaced by those of the Onland2R file (200 to 2,200 MW and
                                                    334 to 2,334 MW). The base loss file already holds this pair.

Columns (parent, then what changes)
  Int_Base_TRZonal_v63_5y         Int_Base_v63_5y      zonal demand
  Int_BSSC_TRZonal_v63_5y         Int_BSSC_v63_5y      zonal demand
  Int_GECO_TRZonal_v63_5y         Int_GECO_v63_5y      zonal demand
  Int_OnlandTrunk_TRZonal_v63_5y  Int_Base_v63_5y      zonal demand, trunk border and loss files
  Int_OnlandExit_TRZonal_v63_5y   Int_Base_v63_5y      zonal demand, exit border file
  Int_FreeExpTR_TRZonal_v63_5y    Int_FreeExpTR_v63_5y zonal demand
The first three are the test wave: compare them with Int_Base, Int_BSSC and Int_GECO of v63_5y_20261202.
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402
import build_v63_screen as S  # noqa: E402
import build_v63_screen2 as S2  # noqa: E402

DATA = V.DATA
SCEN_OUT = "scenarios_v63_trunk.csv"
SCEN_IN = ("scenarios_v63.csv", "scenarios_v63_screen.csv", "scenarios_v63_screen2.csv", "scenarios_v63_artur.csv",
           "scenarios_v63_freeexp_cbam.csv", "scenarios_v63_freeexp_lot2.csv")
PROF = ("load/pDemandProfile_v6.csv", "load/pDemandProfile_v63_trzonal.csv")
DEM = ("load/pDemandForecast_v63.csv", "load/pDemandForecast_v63_trzonal.csv")
TL_BASE = "trade/pTransferLimit_robg_base_hvdc_v63.csv"
TL_ON2R = "trade/pTransferLimit_robg_onland2r_hvdc_v63.csv"
LOSS_BASE = "trade/pLossFactorInternal_robg_hvdc_v6.csv"
LOSS_ON2R = "trade/pLossFactorInternal_robg_onland2r_hvdc_v62.csv"
TL_TRUNK = "trade/pTransferLimit_robg_trunk_hvdc_v63.csv"
LOSS_TRUNK = "trade/pLossFactorInternal_robg_trunk_hvdc_v63.csv"
TL_EXIT = "trade/pTransferLimit_robg_exit_hvdc_v63.csv"
TRUNK = frozenset(("EastAna", "Trakia"))
EXIT = frozenset(("Trakia", "Bulgaria"))
TRUNK_MW, FROM_YEAR = 3000.0, 2031
EXIT_MW = {("Trakia", "Bulgaria"): (200.0, 2200.0), ("Bulgaria", "Trakia"): (334.0, 2334.0)}
TRUNK_LOSS = 0.035
TR = {"Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"}

die = S2.die
name = S2.name
DEMAND = {"pDemandProfile": PROF[1], "pDemandForecast": DEM[1]}
COLS = {  # column: (parent, swaps beyond the zonal demand)
    name("Int", "Base", "TRZonal"): (name("Int", "Base"), {}),
    name("Int", "BSSC", "TRZonal"): (name("Int", "BSSC"), {}),
    name("Int", "GECO", "TRZonal"): (name("Int", "GECO"), {}),
    name("Int", "OnlandTrunk", "TRZonal"): (name("Int", "Base"), {"pTransferLimit": TL_TRUNK,
                                                                  "pLossFactorInternal": LOSS_TRUNK}),
    name("Int", "OnlandExit", "TRZonal"): (name("Int", "Base"), {"pTransferLimit": TL_EXIT}),
    name("Int", "FreeExpTR", "TRZonal"): (name("Int", "FreeExpTR"), {}),
}
WAVE1 = [name("Int", c, "TRZonal") for c in ("Base", "BSSC", "GECO")]
WAVE2 = [name("Int", c, "TRZonal") for c in ("OnlandTrunk", "OnlandExit", "FreeExpTR")]


def pair_lines(rel, pair):
    """{index: line} of the rows of rel whose two zones are the pair."""
    ls, _, _ = S2.lines_of(rel)
    return {i: x for i, x in enumerate(ls) if i and frozenset(V.fields(x)[:2]) == pair}


def same_header(a, b):
    ha, hb = S2.lines_of(a)[0][0].rstrip("\r\n"), S2.lines_of(b)[0][0].rstrip("\r\n")
    if ha != hb:
        die("%s and %s: headers differ" % (a, b))


def with_rows(src, donor, pair, n):
    """src plus the n rows of donor on the pair, as they are, after the last line of src."""
    same_header(src, donor)
    if pair_lines(src, pair):
        die("%s already has rows on %s" % (src, sorted(pair)))
    add = pair_lines(donor, pair)
    if len(add) != n:
        die("%s: %d rows on %s, expected %d" % (donor, len(add), sorted(pair), n))
    ls, bom, eol = S2.lines_of(src)
    body = [x.rstrip("\r\n") for x in ls] + [x.rstrip("\r\n") for x in add.values()]
    return V.encode([eol.join(body) + eol], bom)


def replaced_rows(src, donor, pair, n):
    """src with its n rows on the pair replaced, in place, by the rows of donor on the same pair and season."""
    same_header(src, donor)
    old, new = pair_lines(src, pair), pair_lines(donor, pair)
    if len(old) != n or len(new) != n:
        die("%s or %s: not %d rows on %s" % (src, donor, n, sorted(pair)))
    by_key = {tuple(V.fields(x)[:3]): x for x in new.values()}
    ls, bom, eol = S2.lines_of(src)
    out = list(ls)
    for i, x in old.items():
        k = tuple(V.fields(x)[:3])
        if k not in by_key:
            die("%s: no row %s" % (donor, k))
        out[i] = by_key[k].rstrip("\r\n") + x[len(x.rstrip("\r\n")):]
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
    cols = {}
    for c, (parent, swaps) in COLS.items():
        if c in old:
            die("%s already in a v6.3 scenario file" % c)
        p = old[parent]
        if p["pDemandProfile"] != PROF[0] or p["pDemandForecast"] != DEM[0]:
            die("%s: demand files %s, %s; expected %s, %s" % (parent, p["pDemandProfile"], p["pDemandForecast"],
                                                              PROF[0], DEM[0]))
        if swaps and (p["pTransferLimit"] != TL_BASE or p["pLossFactorInternal"] != LOSS_BASE):
            die("%s: border files %s, %s" % (parent, p["pTransferLimit"], p["pLossFactorInternal"]))
        col = dict(p)
        col.update(DEMAND)
        col.update(swaps)
        cols[c] = col
    return cols


def products():
    S2.MEM.clear()
    S2._TABLES.clear()
    old = load_old()
    files = {}
    S2.put(files, TL_TRUNK, with_rows(TL_BASE, TL_ON2R, TRUNK, 8))
    S2.put(files, LOSS_TRUNK, with_rows(LOSS_BASE, LOSS_ON2R, TRUNK, 2))
    S2.put(files, TL_EXIT, replaced_rows(TL_BASE, TL_ON2R, EXIT, 8))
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


def same_numbers(a, b, rel=1e-12):
    return len(a) == len(b) and all(abs(V.num(x) - V.num(y)) <= rel * max(1.0, abs(V.num(x))) for x, y in zip(a, b))


def year_values(rows, k):
    """{year: value} of row k (z, z2, q) of a limit file."""
    yc = [(j, int(h)) for j, h in enumerate(rows[0]) if h.strip().isdigit()]
    r = next(x for x in rows[1:] if tuple(x[:3]) == k)
    return {y: V.num(r[j]) for j, y in yc}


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

    base, trunk, exit_, on2r = (S2.rows_of(x) for x in (TL_BASE, TL_TRUNK, TL_EXIT, TL_ON2R))
    added = trunk[len(base):]
    good = all(frozenset(r[:2]) == TRUNK for r in added) and all(
        all(v == (TRUNK_MW if y >= FROM_YEAR else 0.0) for y, v in year_values(trunk, tuple(r[:3])).items())
        for r in added)
    say(trunk[:len(base)] == base and len(added) == 8 and all(r in on2r for r in added) and good,
        "%s = %s plus 8 EastAna<->Trakia rows of the Onland2R file, %d MW from %d, 0 before"
        % (TL_TRUNK, TL_BASE, TRUNK_MW, FROM_YEAR))
    lb, lt = S2.rows_of(LOSS_BASE), S2.rows_of(LOSS_TRUNK)
    ladd = lt[len(lb):]
    say(lt[:len(lb)] == lb and len(ladd) == 2 and all(r in S2.rows_of(LOSS_ON2R) for r in ladd)
        and all(frozenset(r[:2]) == TRUNK and {V.num(v) for v in r[2:]} == {TRUNK_LOSS} for r in ladd),
        "%s = %s plus 2 EastAna<->Trakia rows at %g" % (LOSS_TRUNK, LOSS_BASE, TRUNK_LOSS))
    moved = [(a[:3], b[:3]) for a, b in zip(base, exit_) if a != b]
    exit_ok = len(exit_) == len(base) and len(moved) == 8
    for (k, _) in moved:
        before, after = EXIT_MW.get(tuple(k[:2]), (None, None))
        va, vb = year_values(base, tuple(k)), year_values(exit_, tuple(k))
        exit_ok &= frozenset(k[:2]) == EXIT and all(va[y] == before for y in va) and all(
            vb[y] == (after if y >= FROM_YEAR else before) for y in vb)
    say(exit_ok and all(r in base or r in on2r for r in exit_),
        "%s = %s with the 8 Trakia<->Bulgaria rows of the Onland2R file (200 to 2,200, 334 to 2,334 from %d)"
        % (TL_EXIT, TL_BASE, FROM_YEAR))
    say(EXIT in S2.loss_pairs(LOSS_BASE, set(range(2024, 2054))), "%s already has a loss on Trakia<->Bulgaria"
        % LOSS_BASE)

    print(" zonal demand (files of tools/build_v63_trzonal.py, read only; written by pandas, so compared as numbers)")
    pa, pb = S2.rows_of(PROF[0]), S2.rows_of(PROF[1])
    diff_p = {r[0] for r, s in zip(pa[1:], pb[1:]) if not same_numbers(r[3:], s[3:])}
    say(len(pa) == len(pb) and [r[:3] for r in pa] == [r[:3] for r in pb] and diff_p == TR,
        "%s = %s with the nine Turkish zones changed only" % (PROF[1], PROF[0]))
    da, db = S2.rows_of(DEM[0]), S2.rows_of(DEM[1])
    diff_d = [(r[0], r[1]) for r, s in zip(da[1:], db[1:]) if not same_numbers(r[2:], s[2:])]
    say(len(da) == len(db) and [r[:2] for r in da[1:]] == [r[:2] for r in db[1:]] and da[0][1:] == db[0][1:]
        and {z for z, _ in diff_d} == TR and {t for _, t in diff_d} == {"Peak"},
        "%s = %s with the Peak rows of the nine Turkish zones changed only" % (DEM[1], DEM[0]))
    for z in sorted(TR):
        e = next(r for r in db[1:] if r[:2] == [z, "Energy"])
        pk = next(r for r in db[1:] if r[:2] == [z, "Peak"])
        p0 = next(r for r in da[1:] if r[:2] == [z, "Peak"])
        j = db[0].index("2030")
        print("    %-12s load factor 2030 %.3f (was %.3f)" % (
            z, V.num(e[j]) * 1e3 / (8760 * V.num(pk[j])), V.num(e[j]) * 1e3 / (8760 * V.num(p0[j]))))

    print(" columns")
    say(S.load(SCEN_OUT)[1] == cols if (DATA / SCEN_OUT).exists() else False, "%s reads back as the columns" % SCEN_OUT)
    for c, col in cols.items():
        parent, swaps = COLS[c]
        p = old[parent]
        changed = {x for x in col if col[x] != p[x]}
        want = dict(DEMAND, **swaps)
        say(changed == set(want) and all(col[x] == v for x, v in want.items()),
            "%s = %s with %s" % (c, parent, ", ".join(sorted(want))))
        missing = sorted({v for v in col.values() if v.endswith((".csv", ".opt")) and not (DATA / v).exists()})
        bad = S2.model_rules(col)
        say(not missing and not bad, "%s: every file exists, input rules of the model hold%s" % (
            c, "".join("\n        %s" % x for x in (["MISSING %s" % m for m in missing] + bad)[:8])))
        inner, ext = S2.topology(col)
        pin, pext = S2.topology(p)
        extra = {frozenset(TRUNK)} if "pTransferLimit" in swaps and swaps["pTransferLimit"] == TL_TRUNK else set()
        say(inner == pin | extra and ext == pext,
            "%s: topology of %s%s" % (c, parent, " plus EastAna-Trakia" if extra else ""))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
