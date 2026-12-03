"""
v6.3 sensitivity screen on the five year grid: the 19 sensitivities of the v6.2 screen on the four cases (Base,
BSSC, GECO, Onland2R), 76 columns, of which 18 are already in scenarios_v63.csv. Writes the 58 others in
scenarios_v63_screen.csv and the 9 input files they need.

    python tools/build_v63_screen.py              write the files, then check them
    python tools/build_v63_screen.py --check      check only

Rule: a v6.3 sensitivity column is its v6.3 central column (scenarios_v63.csv) with the files the v6.2 sensitivity
swaps against its v6.2 central. A swapped file that v6.3 also rebuilt (generators, demand, borders) becomes a v6.3
file made by transplant: the v6.3 central file with the rows the v6.2 sensitivity changes, taken from the v6.2
sensitivity file; the script stops when v6.3 also changed one of those rows (a conflict).

Transplanted files (v6.2 sensitivity file -> v6.3 file, on the v6.3 central file of the same family)
  supply/pGenDataInput_v62_s5_{cauresigned,eunucdelay,eureplan}.csv -> supply/pGenDataInput_v63_s5_<same>.csv
      on supply/pGenDataInput_v63_s5.csv. Hub rows switched off in the v6.2 file switch off all their v6.3
      tranches (CaucasusRESigned). Rows added by the sensitivity (EUREPlan plan rows) come at the end.
  load/pDemandForecast_v6_eudatacentres.csv -> load/pDemandForecast_v63_eudatacentres.csv: the v6.3 demand plus
      the data centre increment, year by year (Romania and Bulgaria rows; Bulgaria was rebased in v6.3).
  trade/pTransferLimit_robg_<case>_hvdc_noctn_v62.csv -> trade/pTransferLimit_robg_<case>_hvdc_noctn_v63.csv
      on the v6.3 central border file of the case (GECO keeps the leg to Hungary).
  trade/pExtTransferLimit_robg_russiaopen_v62.csv -> trade/pExtTransferLimit_robg_russiaopen_v63.csv
      on trade/pExtTransferLimit_robg_v63.csv.
Price and fuel files are taken as they are. GeorgiaPolicy uses supply/pGenDataInput_v63_s5_gepolicy.csv (v6.3).

Self check: the same rule rebuilds the 18 columns of scenarios_v63.csv identically.
Waves in tools/run_v63.sh: W3 = Base and Onland2R (32 runs), W4 = BSSC and GECO (26 runs).
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402

DATA = V.DATA
CASES = ("Base", "BSSC", "GECO", "Onland2R")
SENS = [  # sensitivity, scope, v6.2 scenario file
    ("WorldGasLow", "Int", 1), ("WorldGasHigh", "Int", 1), ("CaucasusGasNetback", "Int", 1), ("ArmeniaGasV61", "Int", 1),
    ("EUDataCentres", "Int", 1), ("EUNuclearDelay", "Int", 1), ("EUREPlan", "Int", 1), ("EU24NT", "Int", 2),
    ("CaucasusRESigned", "Int", 1), ("GeorgiaPolicy", "Int", 2), ("NoCTN", "Int", 1), ("RussiaOpen", "Int", 1),
    ("EU26LEV", "Ext", 2), ("EU26HEV", "Ext", 2), ("EU24GA", "Ext", 2), ("EU24DE", "Ext", 2), ("EU24NT", "Ext", 2),
    ("EU24NTCBAM", "Ext", 2), ("EUCBAM", "Ext", 1),
]
SCEN_OUT = "scenarios_v63_screen.csv"
GEN_C62, GEN_C63 = "supply/pGenDataInput_v62_s5.csv", "supply/pGenDataInput_v63_s5.csv"
GEN_T = [("supply/pGenDataInput_v62_s5_%s.csv" % s, "supply/pGenDataInput_v63_s5_%s.csv" % s)
         for s in ("cauresigned", "eunucdelay", "eureplan")]
DEM_T = ("load/pDemandForecast_v6_eudatacentres.csv", "load/pDemandForecast_v63_eudatacentres.csv")
TL_T = [(V.TL % (c, "v62"), V.TL % (c, "noctn_v62"), V.TL % (c, "v63"), V.TL % (c, "noctn_v63"))
        for c in ("base", "bssc", "geco", "onland2r")]
EXT_T = (V.EXT_V62, "trade/pExtTransferLimit_robg_russiaopen_v62.csv", "trade/pExtTransferLimit_robg_v63.csv",
         "trade/pExtTransferLimit_robg_russiaopen_v63.csv")
# v6.2 sensitivity file -> v6.3 file, for every file v6.3 rebuilt
SWAP = {**{a: b for a, b in GEN_T}, DEM_T[0]: DEM_T[1], **{s: n for _, s, _, n in TL_T}, EXT_T[1]: EXT_T[3],
        "supply/pGenDataInput_v62_s5_gepolicy.csv": "supply/pGenDataInput_v63_s5_gepolicy.csv"}


def die(msg):
    sys.exit("STOP: " + msg)


def keyed(rel, key):
    ls, bom, eol = V.read(rel)
    rows = {}
    for i, x in enumerate(ls[1:], 1):
        k = key(V.fields(x))
        if k in rows:
            die("%s: key %s twice" % (rel, k))
        rows[k] = i
    return ls, rows, bom, eol


def transplant(c62, s62, c63, key, hubs=False):
    """The v6.3 central file c63 with the rows that s62 changes against c62."""
    l62, k62, _, _ = keyed(c62, key)
    ls, ks, _, _ = keyed(s62, key)
    l63, k63, bom, eol = keyed(c63, key)
    if V.fields(l62[0]) != V.fields(ls[0]) or V.fields(l62[0]) != V.fields(l63[0]):
        die("%s, %s, %s: other headers" % (c62, s62, c63))
    if set(k62) - set(ks):
        die("%s drops rows of %s: %s" % (s62, c62, sorted(set(k62) - set(ks))))
    out = list(l63)
    changed, added = [], []
    for k, i in ks.items():
        new = V.fields(ls[i])
        if k not in k62:
            if k in k63:
                die("%s: added row %s already in %s" % (s62, k, c63))
            added.append(ls[i])
            continue
        old = V.fields(l62[k62[k]])
        if new == old:
            continue
        cols = [j for j in range(len(new)) if new[j] != old[j]]
        if hubs and k[0] in V.HUB_OLD:
            if cols != [V.STATUS]:
                die("%s hub %s: changes beyond Status %s" % (s62, k[0], cols))
            tr = [kk for kk in k63 if kk[0].startswith(k[0] + "_")]
            if not tr:
                die("%s: no v6.3 tranche of %s" % (c63, k[0]))
            for kk in tr:
                r = V.fields(out[k63[kk]])
                if r[V.STATUS] != old[V.STATUS]:
                    die("%s %s: Status %s, expected %s" % (c63, kk[0], r[V.STATUS], old[V.STATUS]))
                r[V.STATUS] = new[V.STATUS]
                out[k63[kk]] = ",".join(r) + eol
                changed.append((kk, [V.STATUS]))
            continue
        if k not in k63:
            die("%s: row %s changed by the sensitivity is gone in v6.3" % (c63, k))
        r = V.fields(out[k63[k]])
        for j in cols:
            if r[j] != old[j]:
                die("%s %s column %d: v6.3 %s, v6.2 %s, sensitivity %s (conflict)" % (c63, k, j, r[j], old[j], new[j]))
            r[j] = new[j]
        out[k63[k]] = ",".join(r) + eol
        changed.append((k, cols))
    if added and not out[-1].endswith(eol):
        out[-1] += eol
    out += [x if x.endswith(eol) else x + eol for x in added]
    if not ls[-1].endswith(eol) and out[-1].endswith(eol) and not l63[-1].endswith(eol):
        out[-1] = out[-1][:-len(eol)]
    if not changed and not added:
        die("%s: no change against %s" % (s62, c62))
    return V.encode(out, bom), changed, [V.fields(x)[0] for x in added]


def demand():
    """v6.3 demand plus the data centre increment, year by year."""
    l6, k6, _, _ = keyed(V.DEM_SRC, lambda r: tuple(r[:2]))
    ld, kd, _, _ = keyed(DEM_T[0], lambda r: tuple(r[:2]))
    l63, k63, bom, eol = keyed(V.DEM_OUT, lambda r: tuple(r[:2]))
    hdr = V.fields(l6[0])
    if hdr != V.fields(ld[0]) or hdr != V.fields(l63[0]):
        die("demand files: other headers")
    yc = [j for j, h in enumerate(hdr) if h.isdigit()]
    out, moved = list(l63), []
    for k, i in kd.items():
        a, d = V.fields(l6[k6[k]]), V.fields(ld[i])
        if a == d:
            continue
        if [a[j] for j in range(len(a)) if j not in yc] != [d[j] for j in range(len(d)) if j not in yc]:
            die("%s %s: changes beyond the years" % (DEM_T[0], k))
        r = V.fields(out[k63[k]])
        for j in yc:
            r[j] = "%.1f" % (float(r[j]) + float(d[j]) - float(a[j]))
        out[k63[k]] = ",".join(r) + eol
        moved.append(k)
    return V.encode(out, bom), moved


def products():
    files, notes = {}, {}
    gen_key = lambda r: (r[V.G],)  # noqa: E731
    for s62, s63 in GEN_T:
        files[s63], ch, add = transplant(GEN_C62, s62, GEN_C63, gen_key, hubs=True)
        notes[s63] = "%d rows changed%s" % (len(ch), ", added %s" % ", ".join(add) if add else "")
    files[DEM_T[1]], moved = demand()
    notes[DEM_T[1]] = "increment on %s" % moved
    for c62, s62, c63, s63 in TL_T:
        files[s63], ch, _ = transplant(c62, s62, c63, lambda r: tuple(r[:3]))
        notes[s63] = "changed %s" % sorted({k[:2] for k, _ in ch})
    files[EXT_T[3]], ch, _ = transplant(EXT_T[0], EXT_T[1], EXT_T[2], lambda r: (r[0], r[1], r[2], r[3]))
    notes[EXT_T[3]] = "changed %s" % sorted({k[:2] for k, _ in ch})
    cols, new = scenario_columns()
    files[SCEN_OUT] = scenario_file(new)
    return files, notes, cols, new


def load(rel):
    r = list(csv.reader(io.StringIO((DATA / rel).read_text(encoding="utf-8-sig"))))
    return r, {r[0][j]: {x[0]: x[j] for x in r[1:]} for j in range(1, len(r[0]))}


def scenario_columns():
    """All 76 columns by the rule, as {name: {parameter: value}}, and the 58 not in scenarios_v63.csv."""
    _, c62 = load("scenarios_v62.csv")
    _, c63 = load("scenarios_v63.csv")
    scr = {f: load("scenarios_v62_screen%d.csv" % f)[1] for f in (1, 2)}
    cols = {}
    for s, scope, f in SENS:
        for c in CASES:
            base62, base63 = c62["%s_%s_v62_5y" % (scope, c)], c63["%s_%s_v63_5y" % (scope, c)]
            sens = scr[f]["%s_%s_%s_v62_5y" % (scope, c, s)]
            col = dict(base63)
            for p, v in sens.items():
                if v == base62[p]:
                    continue
                if base63[p] != base62[p] and v not in SWAP:
                    die("%s %s %s: v6.3 rebuilt %s but %s has no v6.3 file" % (scope, c, s, p, v))
                col[p] = SWAP.get(v, v)
            cols["%s_%s_%s_v63_5y" % (scope, c, s)] = col
    new = {k: v for k, v in cols.items() if k not in c63}
    return cols, new


def scenario_file(new):
    raw, _ = load("scenarios_v63.csv")
    order = [x[0] for x in raw[1:]]
    _, bom, eol = V.read("scenarios_v63.csv")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(["paramNames"] + list(new))
    for p in order:
        w.writerow([p] + [c[p] for c in new.values()])
    return V.encode(buf.getvalue().splitlines(keepends=True), bom)


def waves(names):
    w3 = [n for n in names if n.split("_")[1] in ("Base", "Onland2R")]
    return w3, [n for n in names if n not in w3]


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

    files, notes, cols, new = products()
    print("Checks")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data,
            "%s on disk equals a fresh build%s" % (rel, "; " + notes[rel] if rel in notes else ""))
    _, c63 = load("scenarios_v63.csv")
    old = [k for k in cols if k in c63]
    say(len(old) == 18 and all(cols[k] == c63[k] for k in old), "the rule rebuilds the %d columns of scenarios_v63.csv" % len(old))
    say(len(new) == 58 and len(cols) == 76, "%d columns in all, %d new" % (len(cols), len(new)))
    missing = sorted({v for c in new.values() for v in c.values() if v and not (DATA / v).exists()})
    say(not missing, "every file named by the new columns exists%s" % (": MISSING %s" % missing if missing else ""))
    w3, w4 = waves(list(new))
    say(len(w3) == 32 and len(w4) == 26, "waves W3 %d (Base, Onland2R), W4 %d (BSSC, GECO)" % (len(w3), len(w4)))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
