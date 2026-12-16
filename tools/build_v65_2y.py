"""
v6.5 key runs on the two-year grid (2026-12-15): the four Int key cases of v6.5, Base, BSSC, GECO and Onland2R, on
y_2y.csv (2025, 2026, 2028, ..., 2040), as the v6.2 two-year lot did for v6.2. Writes one generator file and one
scenario file of four columns, and gives the launch list of tools/run_v65_2y.sh.

    python tools/build_v65_2y.py            write the two files, then check them
    python tools/build_v65_2y.py --check    check only
    python tools/build_v65_2y.py --lots     print the scenarios to run, one line (for run_v65_2y.sh)

What a two-year column changes against its five-year column (the rule of the v6.2 lot, scenarios_v62.csv):
    cplexfile          cplex/cplex_s5.opt                  -> empty (default option file)
    y                  y_s5.csv                            -> y_2y.csv
    pGenDataInput      supply/pGenDataInput_v63_s5.csv     -> supply/pGenDataInput_v63_2y.csv (new)
    pStorageDataInput  supply/pStorageDataInput_v6_s5.csv  -> supply/pStorageDataInput_v6_2y.csv (exists)
Every other file of the column is the one of Int_<case>_v65_5y (Armenian hourly demand of v6.5 included).

supply/pGenDataInput_v63_2y.csv is the two-year twin of supply/pGenDataInput_v63_s5.csv. On the v6.2 pair the two
grids differ only in StYr (170 rows: committed start years rounded to the grid, and 20 candidates). It is built two
ways and the script stops unless both give the same bytes:
  A. pGenDataInput_v63_s5.csv with the StYr of the v6.2 two-year file on every row where the v6.2 pair differs,
     except the four rows whose StYr v6.3 set itself (three Romanian solar rows made existing from 2025, and
     Generic Solar Fixed opened in 2026);
  B. the v6.3 edits of tools/build_v63.py (build_gen) replayed on pGenDataInput_v62_2y.csv, with the StYr the
     v6.3 edits expect read from that parent.
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as b  # noqa: E402

DATA = b.DATA
CASES = ["Base", "BSSC", "GECO", "Onland2R"]
GEN_S5, GEN_OUT = "supply/pGenDataInput_v63_s5.csv", "supply/pGenDataInput_v63_2y.csv"
P_S5, P_2Y = "supply/pGenDataInput_v62_s5.csv", "supply/pGenDataInput_v62_2y.csv"
SCEN_IN, SCEN_OUT = "scenarios_v65.csv", "scenarios_v65_2y.csv"
SWAPS = {  # parameter: (five-year value, two-year value)
    "cplexfile": ("cplex/cplex_s5.opt", ""),
    "y": ("y_s5.csv", "y_2y.csv"),
    "pGenDataInput": (GEN_S5, GEN_OUT),
    "pStorageDataInput": ("supply/pStorageDataInput_v6_s5.csv", "supply/pStorageDataInput_v6_2y.csv"),
}
STYR_SET_BY_V63 = [n for n, ch in b.RO_SET if b.STYR in ch]


def die(msg):
    sys.exit("STOP: " + msg)


def rows_by_name(rel):
    ls = b.read(rel)[0]
    return {b.fields(x)[b.G]: b.fields(x) for x in ls[1:]}


def grid_styr():
    """name -> two-year StYr, for the rows whose StYr differs between the v6.2 five-year and two-year files."""
    s5, y2 = b.read(P_S5)[0], b.read(P_2Y)[0]
    if s5[0] != y2[0] or len(s5) != len(y2):
        die("the v6.2 pair differs in header or length")
    out = {}
    for x, y in zip(s5[1:], y2[1:]):
        a, c = b.fields(x), b.fields(y)
        if a[b.G] != c[b.G]:
            die("the v6.2 pair has another row order at %s" % a[b.G])
        d = [j for j in range(len(a)) if a[j] != c[j]]
        if d and d != [b.STYR]:
            die("%s: the v6.2 pair differs beyond StYr (columns %s)" % (a[b.G], d))
        if d:
            out[a[b.G]] = (a[b.STYR], c[b.STYR])
    return out


def build_a():
    ls, bom, eol = b.read(GEN_S5)
    m = grid_styr()
    out, done = [ls[0]], set()
    for x in ls[1:]:
        r = b.fields(x)
        n = r[b.G]
        if n in m and n not in STYR_SET_BY_V63:
            s5, y2 = m[n]
            if r[b.STYR] != s5:
                die("%s: StYr %s in %s, %s in the v6.2 five-year file" % (n, r[b.STYR], GEN_S5, s5))
            r[b.STYR] = y2
            x = ",".join(r) + (eol if x.endswith(eol) else "")
            done.add(n)
        out.append(x)
    left = set(m) - done - set(STYR_SET_BY_V63) - set(b.RO_DROP) - set(b.HUB_OLD)
    if left:
        die("grid rows not found in %s: %s" % (GEN_S5, sorted(left)))
    return b.encode(out, bom), len(done)


def build_b():
    parent = rows_by_name(P_2Y)
    saved = b.RO_SET
    try:
        b.RO_SET = [(n, {j: ((parent[n][j], new) if j == b.STYR else (old, new)) for j, (old, new) in ch.items()})
                    for n, ch in saved]
        data, _ = b.build_gen(GEN_OUT, P_2Y, True)
    finally:
        b.RO_SET = saved
    return data


def build_scenarios():
    text = (DATA / SCEN_IN).read_bytes()
    bom = text.startswith(b"\xef\xbb\xbf")
    eol = "\r\n" if b"\r\n" in text else "\n"
    r = list(csv.reader(io.StringIO(text.decode("utf-8-sig"))))
    head = r[0]
    out = [[head[0]] + ["Int_%s_v65_2y" % c for c in CASES]]
    for row in r[1:]:
        p = row[0]
        vals = []
        for c in CASES:
            v = row[head.index("Int_%s_v65_5y" % c)]
            if p in SWAPS:
                if v != SWAPS[p][0]:
                    die("Int_%s_v65_5y: %s is %r, expected %r" % (c, p, v, SWAPS[p][0]))
                v = SWAPS[p][1]
            vals.append(v)
        out.append([p] + vals)
    buf = io.StringIO()
    csv.writer(buf, lineterminator=eol).writerows(out)
    return (b"\xef\xbb\xbf" if bom else b"") + buf.getvalue().encode("utf-8")


def products():
    a, n = build_a()
    bb = build_b()
    if a != bb:
        la, lb = a.decode("utf-8-sig").splitlines(), bb.decode("utf-8-sig").splitlines()
        diff = [(i, x, y) for i, (x, y) in enumerate(zip(la, lb)) if x != y][:5]
        die("the two builds differ (%d and %d lines), first: %s" % (len(la), len(lb), diff))
    return {GEN_OUT: a, SCEN_OUT: build_scenarios()}, n


def check():
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    files, n = products()
    print("Checks")
    say(True, "%s: builds A and B give the same bytes, %d StYr set to the two-year grid" % (GEN_OUT, n))
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    s5, y2 = b.read(GEN_S5)[0], b.read(GEN_OUT)[0]
    say(s5[0] == y2[0] and len(s5) == len(y2), "%s: same header and %d lines as %s" % (GEN_OUT, len(y2), GEN_S5))
    moved = [(b.fields(x)[b.G], [j for j in range(len(b.fields(x))) if b.fields(x)[j] != b.fields(y)[j]])
             for x, y in zip(s5[1:], y2[1:]) if x != y]
    say(all(d == [b.STYR] for _, d in moved), "%s: %d rows differ from %s, in StYr only" % (GEN_OUT, len(moved), GEN_S5))
    rv = rows_by_name(GEN_OUT)
    ro_pv = sum(b.num(r[b.CAP]) for r in rv.values() if r[b.Z] == "Romania" and r[b.TECH] == "PV" and r[b.STATUS] == "1"
                and int(r[b.STYR]) <= 2025 and (not r[b.RETR].strip() or int(r[b.RETR]) > 2025))
    say(abs(ro_pv - b.RO_PV_FLOOR) < 0.05, "%s: Romanian solar existing in 2025 = %.1f MW" % (GEN_OUT, ro_pv))
    for n_ in ("Cernavoda-3", "Cernavoda-4", "Blackstone", "Generic Solar Fixed"):
        r = rv[n_]
        print("        %-20s Status %s StYr %s Capacity %s" % (n_, r[b.STATUS], r[b.STYR], r[b.CAP]))
    r = list(csv.reader(io.StringIO((DATA / SCEN_OUT).read_text(encoding="utf-8-sig"))))
    src = list(csv.reader(io.StringIO((DATA / SCEN_IN).read_text(encoding="utf-8-sig"))))
    say([x[0] for x in r] == [x[0] for x in src], "%s: same parameter rows as %s" % (SCEN_OUT, SCEN_IN))
    for j, c in enumerate(CASES, 1):
        five = {x[0]: x[src[0].index("Int_%s_v65_5y" % c)] for x in src[1:]}
        two = {x[0]: x[j] for x in r[1:]}
        d = {k: (five[k], v) for k, v in two.items() if v != five[k]}
        missing = [v for v in two.values() if v and not (DATA / v).exists() and not (DATA / "cplex" / v).exists()]
        say(d == dict(SWAPS) and not missing, "%-18s from Int_%s_v65_5y: %s%s" % (r[0][j], c, ", ".join(
            "%s>%s" % (k, v[1].split("/")[-1] or "(default)") for k, v in sorted(d.items())),
            "  MISSING %s" % missing if missing else ""))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lots", action="store_true")
    a = ap.parse_args()
    if a.lots:
        print(" ".join("Int_%s_v65_2y" % c for c in CASES))
        return 0
    if not a.check:
        files, n = products()
        clash = [k for k in files if (DATA / k).exists()]
        if clash:
            die("files already there, nothing written: %s" % ", ".join(clash))
        for rel, data in files.items():
            with open(DATA / rel, "xb") as fh:
                fh.write(data)
            print("  written %s, %d lines" % (rel, data.count(b"\n")))
    return 0 if check() else 1


if __name__ == "__main__":
    sys.exit(main())
