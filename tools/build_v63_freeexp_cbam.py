"""
v6.3 run of the corridors under free expansion with the CBAM proxy, Int_FreeExp_CBAMBan_v63_5y, on the five year
grid: it adds the CBAM case to the share of FreeExp runs in which each candidate reaches half of its limit by 2040.
Writes one column in scenarios_v63_freeexp_cbam.csv and the candidate file it needs.

    python tools/build_v63_freeexp_cbam.py            write the files, then check them
    python tools/build_v63_freeexp_cbam.py --check    check only

CBAMBan (tools/build_v63_screen2.py) caps every flow from the region into the EU at 0.001 MW from 2030. In FreeExp a
built candidate adds the same capacity in both directions (eTransferCapacityLimit, eSymmetricTransferBuild), so a
candidate that crosses into the EU would carry exports past the cap. The three such candidates are closed here:
    Georgia to Romania (BSSC), GEC_GE to Romania (GEC), Trakia to Bulgaria (exit)
Their rows stay in the candidate file with MaximumNumOfLines 0, so the topology is that of Int_FreeExp_v63_5y. The
four other candidates stay open as in FreeExp. This is a strict ban with input files only, no GAMS change: the three
closed lines cannot carry imports into the region either, so they are at 0 by construction in this run. The forced
CBAMBan runs (Int BSSC, GECO, AllCorridors) hold these lines with their import direction open.

The column = Int_FreeExp_v63_5y with
    pTransferLimit, pExtTransferLimit   the files of Int_Base_CBAMBan_v63_5y (the two swaps of CBAMBan on Base, which
                                        is also the border set of FreeExp)
    pNewTransmission                    trade/pNewTransmission_robg_freeexp_cbam_v63.csv
and nothing else.

Launch on the server; it can run next to other waves (one scenario zip,
epm/output/v63y5_Int_FreeExp_CBAMBan_v63_5y_<date>.zip):
    python tools/run_parallel.py --scenarios scenarios_v63_freeexp_cbam.csv --prefix v63y5 --date 20261204 \\
        --jobs 1 --allow_running -S Int_FreeExp_CBAMBan_v63_5y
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
SCEN_OUT = "scenarios_v63_freeexp_cbam.csv"
SCEN_IN = ("scenarios_v63.csv", "scenarios_v63_screen.csv", "scenarios_v63_screen2.csv", "scenarios_v63_artur.csv")
FREE = S2.FREE_INT
FREE_CBAM = "trade/pNewTransmission_robg_freeexp_cbam_v63.csv"
CLOSED = {("Georgia", "Romania"), ("GEC_GE", "Romania"), ("Trakia", "Bulgaria")}
MAXL = S2.NT_HEAD.split(",").index("MaximumNumOfLines")

die = S2.die
name = S2.name
COL = name("Int", "FreeExp", "CBAMBan")
FREE_COL, BASE_COL, BAN_COL = name("Int", "FreeExp"), name("Int", "Base"), name("Int", "Base", "CBAMBan")
BAN_PARAMS = {"pTransferLimit", "pExtTransferLimit"}


def crosses(pair):
    """True when one end of the pair is an EU zone of the model and the other is not."""
    return len(set(pair) & S2.EU_IN) == 1


def closed_file():
    """The FreeExp candidate file with MaximumNumOfLines at 0 on the candidates that cross into the EU."""
    ls, bom, eol = S2.lines_of(FREE)
    if ls[0].rstrip("\r\n") != S2.NT_HEAD:
        die("%s: header %s" % (FREE, ls[0].rstrip("\r\n")))
    out, hit = list(ls), set()
    for i, x in enumerate(ls[1:], 1):
        f = V.fields(x)
        if (f[0], f[1]) in CLOSED:
            if f[MAXL] == "0":
                die("%s %s: already closed" % (FREE, f[:2]))
            f[MAXL] = "0"
            out[i] = ",".join(f) + x[len(x.rstrip("\r\n")):]
            hit.add((f[0], f[1]))
    if hit != CLOSED:
        die("%s: rows found %s, expected %s" % (FREE, sorted(hit), sorted(CLOSED)))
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


def column(old):
    if COL in old:
        die("%s already in a v6.3 scenario file" % COL)
    free, base, ban = old[FREE_COL], old[BASE_COL], old[BAN_COL]
    if {p for p in base if base[p] != ban[p]} != BAN_PARAMS:
        die("%s differs from %s on %s, expected %s" % (BAN_COL, BASE_COL, sorted(p for p in base if base[p] != ban[p]),
                                                        sorted(BAN_PARAMS)))
    if any(free[p] != base[p] for p in BAN_PARAMS):
        die("%s does not keep the borders of %s" % (FREE_COL, BASE_COL))
    if free["pNewTransmission"] != FREE:
        die("%s: candidate file %s, expected %s" % (FREE_COL, free["pNewTransmission"], FREE))
    col = dict(free)
    col.update({p: ban[p] for p in BAN_PARAMS})
    col["pNewTransmission"] = FREE_CBAM
    return col


def products():
    S2.MEM.clear()
    S2._TABLES.clear()
    files = {}
    S2.put(files, FREE_CBAM, closed_file())
    old = load_old()
    cols = {COL: column(old)}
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
    col, free, ban = cols[COL], old[FREE_COL], old[BAN_COL]
    print("Checks")
    print(" files")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    a, b = S2.rows_of(FREE), S2.rows_of(FREE_CBAM)
    same = len(a) == len(b) and all(x[:2] == y[:2] for x, y in zip(a, b))
    moved = [(tuple(x[:2]), j) for x, y in zip(a, b) for j in range(max(len(x), len(y)))
             if j >= len(x) or j >= len(y) or x[j] != y[j]]
    say(same and sorted(moved) == sorted((p, MAXL) for p in CLOSED),
        "%s = %s with MaximumNumOfLines 0 on %s, every other field equal"
        % (FREE_CBAM, FREE, ", ".join("%s-%s" % p for p in sorted(CLOSED))))
    rows = {tuple(r[:2]): r for r in b[1:]}
    opened = sorted(p for p, r in rows.items() if r[MAXL] != "0")
    say(not [p for p in opened if crosses(p)] and all(crosses(p) for p in CLOSED),
        "no open candidate crosses into the EU; open: %s" % ", ".join("%s-%s" % p for p in opened))
    say(len(opened) == 4 and set(opened) == {tuple(c[:2]) for c in S2.CAND} - CLOSED,
        "the 4 other FreeExp candidates stay open as in %s" % FREE)

    print(" column")
    say(S.load(SCEN_OUT)[1] == cols if (DATA / SCEN_OUT).exists() else False,
        "%s reads back as the column" % SCEN_OUT)
    d_free = {p for p in col if col[p] != free[p]}
    say(d_free == BAN_PARAMS | {"pNewTransmission"} and all(col[p] == ban[p] for p in BAN_PARAMS),
        "%s = %s with the two CBAMBan files of %s and the closed candidate file" % (COL, FREE_COL, BAN_COL))
    d_ban = {p for p in col if col[p] != ban[p]}
    say(d_ban == {p for p in free if free[p] != old[BASE_COL][p]},
        "%s = %s with the FreeExp files (%s)" % (COL, BAN_COL, ", ".join(sorted(d_ban))))
    missing = sorted({v for v in col.values() if v.endswith((".csv", ".opt")) and not (DATA / v).exists()})
    say(not missing, "every file named by the column exists%s" % (": MISSING %s" % missing if missing else ""))
    bad = S2.model_rules(col)
    say(not bad, "input rules of the model hold%s" % "".join("\n        %s" % x for x in bad[:8]))
    say(S2.topology(col) == S2.topology(free), "same topology as %s" % FREE_COL)

    print(" ban")
    years = S2.model_years(col)
    t = S2.table(S2.fileof(col, "pTransferLimit"))
    into = sorted({(k[0], k[1]) for k in t["idx"] if k[0] not in S2.EU_IN and k[1] in S2.EU_IN})
    over = [(k[:2], y, v) for k in t["idx"] if k[0] not in S2.EU_IN and k[1] in S2.EU_IN
            for y, v in S2.vals(t, k).items() if y >= S2.BAN_FROM and v > S2.BAN_CAP]
    say(not over, "every flow into the EU in %s at %g MW at most from %d (%s)"
        % (S2.fileof(col, "pTransferLimit"), S2.BAN_CAP, S2.BAN_FROM, ", ".join("%s-%s" % p for p in into)))
    te = S2.table(S2.fileof(col, "pExtTransferLimit"))
    ext_over = [(k, y) for k in te["idx"] if k[0] not in S2.EU_IN and k[1] in S2.EU_EXT and k[3] == "Export"
                for y, v in S2.vals(te, k).items() if y >= S2.BAN_FROM and v > 0]
    say(not ext_over, "no export into an external EU zone from outside the EU from %d" % S2.BAN_FROM)
    say(not S2.fileof(col, "pNewTransmissionExt"), "no external candidate in the column")
    say(S2.BAN_FROM <= min(int(r[2]) for r in rows.values() if r[MAXL] != "0") and S2.BAN_FROM in years,
        "the ban starts before the first open candidate and %d is a model year" % S2.BAN_FROM)
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
