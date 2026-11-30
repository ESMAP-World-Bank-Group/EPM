"""
GEC fed by forced renewable hubs only, v6.2 five year grid: one new input file and one scenario file.

    python tools/build_gec_green_hubs_v62.py              write the files, then check them against their parents
    python tools/build_gec_green_hubs_v62.py --check      check only

The green columns of tools/build_gec_green_v62.py leave the hub plants as candidates under their ceilings.
These two columns force the hubs as designed in GECOHubs (Status 2, staged 2032, 2036 and 2040): GEC_AZ
8.5 GW (PV 3.4, onshore wind 3.0, offshore wind 2.1) and GEC_GE 2.8 GW (PV 1.0, onshore wind 1.8), with
the grid to hub direction closed, so the cable carries hub output only.

  supply/pGenDataInput_v62_s5_ext_gechubs.csv   Ext generation, the five hub candidate rows replaced by the
                                                fourteen forced rows of supply/pGenDataInput_v62_s5_gechubs.csv

Columns of scenarios_v62_green_hubs.csv, each one parent column with one file swapped:
  Int_GECOHubsGreen_v62_5y          Int_GECOGreen_v62_5y, pGenDataInput of Int_GECOHubs_v62_5y
  Ext_GECOHubsGreen_EUCBAM_v62_5y   Ext_GECOGreen_EUCBAM_v62_5y, pGenDataInput above
The forced plan is one of the choices open to the free green column (same ceilings, same costs), so the
system cost of a forced column cannot fall below its free twin: the run shows the project as designed.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "epm" / "input" / "data_blacksea"
HUB_ZONES = {"GEC_AZ", "GEC_GE"}
GEN_INT_FREE = "supply/pGenDataInput_v62_s5.csv"
GEN_INT_HUBS = "supply/pGenDataInput_v62_s5_gechubs.csv"
GEN_EXT_FREE = "supply/pGenDataInput_v62_s5_ext.csv"
GEN_EXT_HUBS = "supply/pGenDataInput_v62_s5_ext_gechubs.csv"
SCEN_OUT = "scenarios_v62_green_hubs.csv"
COLUMNS = [
    ("Int_GECOHubsGreen_v62_5y", "scenarios_v62_green.csv", "Int_GECOGreen_v62_5y", {"pGenDataInput": GEN_INT_HUBS}),
    ("Ext_GECOHubsGreen_EUCBAM_v62_5y", "scenarios_v62_green.csv", "Ext_GECOGreen_EUCBAM_v62_5y",
     {"pGenDataInput": GEN_EXT_HUBS}),
]
TWIN = ("Int_GECOHubsGreen_v62_5y", "scenarios_v62_lot1.csv", "Int_GECOHubs_v62_5y", "pTransferLimit")


def lines(rel):
    return (DATA / rel).read_bytes().decode("utf-8").splitlines(keepends=True)


def eol(ls):
    return "\r\n" if ls[0].endswith("\r\n") else "\n"


def body(line):
    return line.rstrip("\r\n")


def is_hub(line):
    f = body(line).split(",")
    return len(f) > 1 and f[1] in HUB_ZONES


def write(rel, ls):
    path = DATA / rel
    if path.exists():
        sys.exit("refused: %s exists, delete it first if it must be rebuilt" % rel)
    path.write_bytes("".join(ls).encode("utf-8"))
    print("  written %s, %d lines" % (rel, len(ls)))


def ext_hubs():
    ext = lines(GEN_EXT_FREE)
    forced = [body(x) + eol(ext) for x in lines(GEN_INT_HUBS)[1:] if is_hub(x)]
    idx = [i for i, x in enumerate(ext) if i and is_hub(x)]
    if idx != list(range(idx[0], idx[-1] + 1)):
        sys.exit("%s: hub rows are not contiguous" % GEN_EXT_FREE)
    return ext[:idx[0]] + forced + ext[idx[-1] + 1:]


def read_scen(rel):
    r = list(csv.reader(io.StringIO((DATA / rel).read_text(encoding="utf-8-sig"))))
    return [x[0] for x in r[1:]], {r[0][j]: {x[0]: x[j] for x in r[1:]} for j in range(1, len(r[0]))}


def scenarios():
    order, _ = read_scen("scenarios_v62.csv")
    cols = []
    for name, rel, parent, swap in COLUMNS:
        o, t = read_scen(rel)
        if o != order:
            sys.exit("%s: parameter rows differ from scenarios_v62.csv" % rel)
        col = dict(t[parent])
        for k, v in swap.items():
            if not col.get(k):
                sys.exit("%s: %s has no %s" % (name, parent, k))
            col[k] = v
        cols.append(col)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol(lines("scenarios_v62.csv")))
    w.writerow(["paramNames"] + [c[0] for c in COLUMNS])
    for p in order:
        w.writerow([p] + [c[p] for c in cols])
    return buf.getvalue().splitlines(keepends=True)


def build():
    print("Building in %s" % DATA)
    write(GEN_EXT_HUBS, ext_hubs())
    write(SCEN_OUT, scenarios())


def rows(rel):
    return [next(csv.reader([body(x).lstrip("﻿")])) for x in lines(rel)]


def check():
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= cond
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    print("Checks")
    fi, hi, fe, he = rows(GEN_INT_FREE), rows(GEN_INT_HUBS), rows(GEN_EXT_FREE), rows(GEN_EXT_HUBS)
    hub = lambda t: [r for r in t[1:] if len(r) > 1 and r[1] in HUB_ZONES]
    rest = lambda t: [r for r in t if not (len(r) > 1 and r[1] in HUB_ZONES)]
    say(rest(fi) == rest(hi), "%s against %s: only hub rows differ" % (GEN_INT_HUBS, GEN_INT_FREE))
    say(hub(fe) == hub(fi), "%s: hub candidate rows equal to the Int ones" % GEN_EXT_FREE)
    say(rest(he) == rest(fe), "%s: every non hub row of %s kept, same order" % (GEN_EXT_HUBS, GEN_EXT_FREE))
    say(hub(he) == hub(hi), "%s: hub rows equal to the %d forced rows of %s" % (GEN_EXT_HUBS, len(hub(hi)), GEN_INT_HUBS))
    raw = (DATA / GEN_EXT_HUBS).read_bytes()
    say(raw.count(b"\r\n") == raw.count(b"\n") and raw[:3] == (DATA / GEN_EXT_FREE).read_bytes()[:3],
        "%s: same line ends and start bytes as its parent" % GEN_EXT_HUBS)
    tot = {}
    for r in hub(he):
        tot.setdefault((r[1], r[2]), 0.0)
        tot[(r[1], r[2])] += float(r[7])
    print("        forced MW %s, Status %s" % ({"%s %s" % k: round(v) for k, v in sorted(tot.items())},
                                               sorted({r[4] for r in hub(he)})))
    _, sc = read_scen(SCEN_OUT)
    for name, rel, parent, swap in COLUMNS:
        _, t = read_scen(rel)
        d = {k: v for k, v in sc[name].items() if v != t[parent].get(k)}
        say(d == swap and all((DATA / v).exists() for v in sc[name].values() if v),
            "%s: parent %s, changes %s, every file present" % (name, parent, ", ".join(sorted(d))))
    name, rel, parent, key = TWIN
    _, t = read_scen(rel)
    d = sorted(k for k, v in sc[name].items() if v != t[parent].get(k))
    say(d == [key], "%s against %s: only %s differs (%s)" % (name, parent, key, ", ".join(d)))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
