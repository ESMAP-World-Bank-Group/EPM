"""
TYNDP 2024 NT test without the Romanian Generic OCGT + CCS candidate, v6.2 five year grid: one new input file and one scenario file.

    python tools/build_ccsfix_eu24nt_v62.py              write the files, then check them against their parents
    python tools/build_ccsfix_eu24nt_v62.py --check      check only

The row `Generic OCGT + CCS` of Romania in supply/pGenDataInput_v62_s5.csv has a heat rate of 6.8, lower than the
7.0 of `Generic CCGT + CCS`, with a lower capex, FOM and VOM: an open cycle with capture cannot beat a combined cycle
with capture. Its fuel GasCCS carries no carbon cost. Under the TYNDP 2024 NT prices the Int Baseline builds 3.0 GW of
it and exports its output to the EU, so it competes with the cables. Under the central prices it is never built.

  supply/pGenDataInput_v62_s5_noocgtccs.csv   supply/pGenDataInput_v62_s5.csv without that one row (CCGT + CCS kept)

Columns of scenarios_v62_ccsfix.csv, each one Int EU24NT column of scenarios_v62_screen2.csv with pGenDataInput swapped:
  Int_Base_EU24NTfix_v62_5y, Int_BSSC_EU24NTfix_v62_5y, Int_GECO_EU24NTfix_v62_5y
No existing file is changed.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "epm" / "input" / "data_blacksea"
GEN_FREE = "supply/pGenDataInput_v62_s5.csv"
GEN_FIX = "supply/pGenDataInput_v62_s5_noocgtccs.csv"
DROP = ("Generic OCGT + CCS", "Romania", "OCGT", "GasCCS")
SCEN_PARENT = "scenarios_v62_screen2.csv"
SCEN_OUT = "scenarios_v62_ccsfix.csv"
COLUMNS = [("Int_%s_EU24NTfix_v62_5y" % c, "Int_%s_EU24NT_v62_5y" % c) for c in ("Base", "BSSC", "GECO")]


def lines(rel):
    return (DATA / rel).read_bytes().decode("utf-8").splitlines(keepends=True)


def eol(ls):
    return "\r\n" if ls[0].endswith("\r\n") else "\n"


def key(line):
    return tuple(line.rstrip("\r\n").split(",")[:4])


def write(rel, ls):
    path = DATA / rel
    if path.exists():
        sys.exit("refused: %s exists, delete it first if it must be rebuilt" % rel)
    path.write_bytes("".join(ls).encode("utf-8"))
    print("  written %s, %d lines" % (rel, len(ls)))


def read_scen(rel):
    r = list(csv.reader(io.StringIO((DATA / rel).read_text(encoding="utf-8-sig"))))
    return [x[0] for x in r[1:]], {r[0][j]: {x[0]: x[j] for x in r[1:]} for j in range(1, len(r[0]))}


def gen_fix():
    ls = lines(GEN_FREE)
    hit = [i for i, x in enumerate(ls) if key(x) == DROP]
    if len(hit) != 1:
        sys.exit("%s: expected one %s row, found %d" % (GEN_FREE, DROP[0], len(hit)))
    return ls[:hit[0]] + ls[hit[0] + 1:]


def scenarios():
    order, t = read_scen(SCEN_PARENT)
    cols = []
    for name, parent in COLUMNS:
        col = dict(t[parent])
        if col.get("pGenDataInput") != GEN_FREE:
            sys.exit("%s: pGenDataInput is %s, expected %s" % (parent, col.get("pGenDataInput"), GEN_FREE))
        col["pGenDataInput"] = GEN_FIX
        cols.append(col)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol(lines(SCEN_PARENT)))
    w.writerow(["paramNames"] + [c[0] for c in COLUMNS])
    for p in order:
        w.writerow([p] + [c[p] for c in cols])
    return buf.getvalue().splitlines(keepends=True)


def build():
    print("Building in %s" % DATA)
    write(GEN_FIX, gen_fix())
    write(SCEN_OUT, scenarios())


def check():
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= cond
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    print("Checks")
    free, fix = lines(GEN_FREE), lines(GEN_FIX)
    gone = [x for x in free if x not in fix]
    say(len(fix) == len(free) - 1 and [x for x in free if key(x) != DROP] == fix,
        "%s: %s minus one row, every other line identical and in order" % (GEN_FIX, GEN_FREE))
    say(len(gone) == 1 and key(gone[0]) == DROP, "removed row: %s" % (gone[0].rstrip() if gone else "none"))
    say(any(key(x) == ("Generic CCGT + CCS", "Romania", "CCGT", "GasCCS") for x in fix), "Romanian CCGT + CCS kept")
    raw_fix, raw_free = (DATA / GEN_FIX).read_bytes(), (DATA / GEN_FREE).read_bytes()
    say(raw_fix.count(b"\r\n") == raw_fix.count(b"\n")
        if raw_free.count(b"\r\n") == raw_free.count(b"\n") else raw_fix.count(b"\r\n") == 0,
        "%s: same line ends as its parent" % GEN_FIX)
    _, sc = read_scen(SCEN_OUT)
    _, t = read_scen(SCEN_PARENT)
    for name, parent in COLUMNS:
        d = {k: v for k, v in sc[name].items() if v != t[parent].get(k)}
        say(d == {"pGenDataInput": GEN_FIX} and all((DATA / v).exists() for v in sc[name].values() if v),
            "%s: parent %s, changes %s, every file present" % (name, parent, ", ".join(sorted(d))))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
