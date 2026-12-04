"""
v6.3 runs of the corridors under free expansion, second lot of 2026-12-04, on the five year grid: Turkish internal
reinforcement next to the corridor candidates, and a cost scan of the corridor candidates. Writes five columns in
scenarios_v63_freeexp_lot2.csv and the four candidate files they need.

    python tools/build_v63_freeexp_lot2.py            write the files, then check them
    python tools/build_v63_freeexp_lot2.py --check    check only

Turkish internal reinforcement. trade/pNewTransmission_robg_freeexp_tr_v63.csv = the FreeExp candidate file
(trade/pNewTransmission_robg_freeexp_v63.csv, the 7 corridor candidates open, the trunk included) plus the 16
Turkish internal rows of trade/pNewTransmission_freeexp_national.csv as they are: up to 10 lines of 1,000 MW on
each adjacent pair from 2028, 400 or 600 MUSD per line, life 30. These costs are an assumption of the September
inputs (LC_OnlandCorridor) with no source in DATA_SOURCES.md. Every pair already has a limit in the v6.3 border
file, so the topology is that of Int_FreeExp_v63_5y.
    Int_FreeExpTR_v63_5y                Int_FreeExp_v63_5y with that candidate file
    Int_FreeExpTR_WorldGasHigh_v63_5y   Int_FreeExp_WorldGasHigh_v63_5y with that candidate file

Cost scan. CostPerLine of the 7 open candidates of the FreeExp file times 0.5, 0.75 and 1.5, every other field
and the two closed rows unchanged.
    Int_FreeExp_Capex50_v63_5y, Int_FreeExp_Capex75_v63_5y, Int_FreeExp_Capex150_v63_5y
                                        Int_FreeExp_v63_5y with trade/pNewTransmission_robg_freeexp_capex<n>_v63.csv

Each column differs from its parent in pNewTransmission only. Launch on the server with the CBAMBan run of
tools/build_v63_freeexp_cbam.py, as one lot of six: bash tools/run_v63_freeexp_lot.sh (see its header).
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402
import build_v63_screen as S  # noqa: E402
import build_v63_screen2 as S2  # noqa: E402

DATA = V.DATA
SCEN_OUT = "scenarios_v63_freeexp_lot2.csv"
SCEN_IN = ("scenarios_v63.csv", "scenarios_v63_screen.csv", "scenarios_v63_screen2.csv", "scenarios_v63_artur.csv",
           "scenarios_v63_freeexp_cbam.csv")
FREE = S2.FREE_INT
NAT = "trade/pNewTransmission_freeexp_national.csv"
FREE_TR = "trade/pNewTransmission_robg_freeexp_tr_v63.csv"
SCALES = {50: 0.5, 75: 0.75, 150: 1.5}
FREE_CAPEX = {n: "trade/pNewTransmission_robg_freeexp_capex%d_v63.csv" % n for n in SCALES}
COUNTRY_TR = "Turkiye"
N_TR = 16
TR_ROW = {"EarliestEntry": "2028", "MaximumNumOfLines": "10", "CapacityPerLine": "1000.0", "Life": "30",
          "Status": "3"}
TR_COSTS = {"400", "600"}
HEAD = S2.NT_HEAD.split(",")
MAXL, COST = HEAD.index("MaximumNumOfLines"), HEAD.index("CostPerLine")

die = S2.die
name = S2.name
FREE_COL, WGH_COL = name("Int", "FreeExp"), name("Int", "FreeExp", "WorldGasHigh")
COLS = {  # column: (parent, candidate file)
    name("Int", "FreeExpTR"): (FREE_COL, FREE_TR),
    name("Int", "FreeExpTR", "WorldGasHigh"): (WGH_COL, FREE_TR),
}
COLS.update({name("Int", "FreeExp", "Capex%d" % n): (FREE_COL, FREE_CAPEX[n]) for n in SCALES})
NAME_RE = re.compile(r"^(Int|Ext)_([A-Za-z0-9]+)(?:_([A-Za-z0-9]+))?_v63_5y$")


def turkish_zones(col):
    return {r[0] for r in S2.rows_of(S2.fileof(col, "zcmap"))[1:] if r[1] == COUNTRY_TR}


def turkish_rows(tr):
    """The lines of the national file with both ends in Turkiye and lines to build, checked against TR_ROW."""
    ls, _, _ = S2.lines_of(NAT)
    if ls[0].rstrip("\r\n") != S2.NT_HEAD:
        die("%s: header %s" % (NAT, ls[0].rstrip("\r\n")))
    out = []
    for x in ls[1:]:
        f = V.fields(x)
        if set(f[:2]) <= tr and f[MAXL] != "0":
            bad = [h for h, v in TR_ROW.items() if f[HEAD.index(h)] != v]
            if bad or f[COST] not in TR_COSTS:
                die("%s %s: unexpected %s" % (NAT, f[:2], ", ".join(bad + (["CostPerLine"] if f[COST] not in TR_COSTS
                                                                            else []))))
            out.append(",".join(f))
        elif set(f[:2]) & tr and not set(f[:2]) <= tr and f[MAXL] != "0":
            die("%s %s: a cross border row with lines, not expected" % (NAT, f[:2]))
    if len(out) != N_TR:
        die("%s: %d Turkish internal rows with lines, expected %d" % (NAT, len(out), N_TR))
    return out


def tr_file(tr):
    ls, bom, eol = S2.lines_of(FREE)
    if ls[0].rstrip("\r\n") != S2.NT_HEAD:
        die("%s: header %s" % (FREE, ls[0].rstrip("\r\n")))
    body = [x.rstrip("\r\n") for x in ls]
    have = {frozenset(V.fields(x)[:2]) for x in body[1:]}
    add = turkish_rows(tr)
    if any(frozenset(V.fields(x)[:2]) in have for x in add):
        die("%s: a Turkish pair is already a candidate in %s" % (NAT, FREE))
    return V.encode([eol.join(body + add) + eol], bom)


def scaled_file(factor):
    ls, bom, eol = S2.lines_of(FREE)
    out = list(ls)
    for i, x in enumerate(ls[1:], 1):
        f = V.fields(x)
        if f[MAXL] != "0":
            f[COST] = V.fmt1(V.num(f[COST]) * factor)
            out[i] = ",".join(f) + x[len(x.rstrip("\r\n")):]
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
    for c, (parent, cand) in COLS.items():
        if c in old:
            die("%s already in a v6.3 scenario file" % c)
        if old[parent]["pNewTransmission"] != FREE:
            die("%s: candidate file %s, expected %s" % (parent, old[parent]["pNewTransmission"], FREE))
        col = dict(old[parent])
        col["pNewTransmission"] = cand
        cols[c] = col
    return cols


def products():
    S2.MEM.clear()
    S2._TABLES.clear()
    old = load_old()
    files = {}
    S2.put(files, FREE_TR, tr_file(turkish_zones(old[FREE_COL])))
    for n, k in SCALES.items():
        S2.put(files, FREE_CAPEX[n], scaled_file(k))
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


def check():
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    files, cols, old = products()
    free = old[FREE_COL]
    tr = turkish_zones(free)
    print("Checks")
    print(" files")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    a, b, nat = S2.rows_of(FREE), S2.rows_of(FREE_TR), S2.rows_of(NAT)
    added = b[len(a):]
    say(b[:len(a)] == a and len(added) == N_TR, "%s = %s and %d rows after it" % (FREE_TR, FREE, N_TR))
    say(all(r in nat for r in added) and all(set(r[:2]) <= tr for r in added),
        "the %d rows are rows of %s as they are, both ends in Turkiye" % (N_TR, NAT))
    lim = S2.nonzero(S2.fileof(free, "pTransferLimit"), S2.model_years(free))
    say(all(tuple(r[:2]) in lim and tuple(r[1::-1]) in lim for r in added),
        "every Turkish pair has a limit both ways in %s" % S2.fileof(free, "pTransferLimit"))
    print("    costs per 1,000 MW line: %s" % ", ".join("%s-%s %s" % (r[0], r[1], r[COST]) for r in added))
    for n, k in SCALES.items():
        c = S2.rows_of(FREE_CAPEX[n])
        moved = [(r[:2], j) for r, s in zip(a, c) for j in range(len(HEAD)) if r[j] != s[j]]
        opened = [i for i, r in enumerate(a[1:], 1) if r[MAXL] != "0"]
        exact = all(abs(V.num(c[i][COST]) - V.num(a[i][COST]) * k) < 1e-9 for i in opened)
        say(len(c) == len(a) and sorted(moved) == sorted((a[i][:2], COST) for i in opened) and exact
            and len(opened) == 7,
            "%s = %s with CostPerLine x %g on the 7 open rows only" % (FREE_CAPEX[n], FREE, k))

    print(" columns")
    say(S.load(SCEN_OUT)[1] == cols if (DATA / SCEN_OUT).exists() else False, "%s reads back as the columns" % SCEN_OUT)
    for c, col in cols.items():
        parent, cand = COLS[c]
        p = old[parent]
        diff = {x for x in col if col[x] != p[x]}
        m = NAME_RE.match(c)
        say(diff == {"pNewTransmission"} and col["pNewTransmission"] == cand and m,
            "%s = %s with %s (case %s, sensitivity %s)" % (c, parent, cand, m.group(2) if m else "?",
                                                         (m.group(3) or "central") if m else "?"))
        missing = sorted({v for v in col.values() if v.endswith((".csv", ".opt")) and not (DATA / v).exists()})
        bad = S2.model_rules(col)
        say(not missing and not bad, "%s: every file exists, input rules of the model hold%s" % (
            c, "".join("\n        %s" % x for x in (["MISSING %s" % m for m in missing] + bad)[:8])))
        say(S2.topology(col) == S2.topology(p), "%s: same topology as %s" % (c, parent))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
