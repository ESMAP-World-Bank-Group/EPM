"""
v6.3 runs of the Armenia to Türkiye line (ArTur) on the five year grid, for its tornado: ArTur on the central and on
every sensitivity that has a v6.3 Base run (21 Int, 7 Ext), plus ArTur added to Onland2R and to GECO (Int). Writes
the 32 columns of scenarios_v63_artur.csv and the 7 border files they need.

    python tools/build_v63_artur.py            write the files, then check them
    python tools/build_v63_artur.py --check    check only

The line, as in Int_ArTur_v62_5y: Armenia to EastAna and EastAna to Armenia, 500 MW in every season from 2032, 0 before.
Each ArTur border file is its parent border file plus these 8 rows, appended. Parents:
    trade/pTransferLimit_robg_base_hvdc_v63.csv          central and every Int sensitivity without a border swap
    trade/pTransferLimit_robg_base_hvdc_cbam_v63.csv     CBAMBan (the line is outside the EU, not capped)
    trade/pTransferLimit_robg_base_fixed_hvdc_v63.csv    Fixed
    trade/pTransferLimit_robg_base_hvdc_noctn_v63.csv    NoCTN
    trade/pTransferLimit_robg_onland2r_hvdc_v63.csv      Onland2R plus ArTur
    trade/pTransferLimit_robg_geco_hvdc_v63.csv          GECO plus ArTur
    trade/pTransferLimit_ext_v62.csv                     Ext, central and every sensitivity (Armenia and EastAna
                                                         are internal zones in Ext too)
T24 reuses trade/pTransferLimit_robg_artur_hvdc_v62.csv, which the same rule rebuilds byte for byte from the v6.2
Base file (checked). Every loss file of these columns already holds Armenia to EastAna (checked by the input rules).
The closed candidate row Armenia to EastAna of trade/pNewTransmission_none_v6.csv (0 lines) stays, as in v6.2, so the
pair is already in the topology of every parent: the check compares the limit records instead.

Columns: each is the Base column of the same sensitivity (or the Onland2R, GECO central) with the ArTur border
file in place of its parent, nothing else. The gain of the line is Base minus ArTur within one sensitivity.

Waves in tools/run_v63.sh, prefix v63a5:
  W9   13 runs  the 2 centrals, the 9 sensitivities closest to Armenia (NoCTN NoNukeAM ArmeniaGasV61
                CaucasusGasNetback CaucasusRESigned GeorgiaPolicy RussiaOpen WorldGasHigh WorldGasLow),
                then Onland2R plus ArTur and GECO plus ArTur
  W10  19 runs  the 12 other Int sensitivities, then the 7 Ext sensitivities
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
SCEN_OUT = "scenarios_v63_artur.csv"
SCEN_IN = ("scenarios_v63.csv", "scenarios_v63_screen.csv", "scenarios_v63_screen2.csv")
tl = S2.tl

PAIR = ("Armenia", "EastAna")
FROM, MW = 2032, "500.0"
SEASONS = ("Q1", "Q2", "Q3", "Q4")

ARTUR = {  # ArTur border file: its parent
    tl("artur"): tl("base"),
    tl("artur", "cbam_v63"): tl("base", "cbam_v63"),
    tl("artur_fixed"): tl("base_fixed"),
    tl("artur", "noctn_v63"): tl("base", "noctn_v63"),
    tl("onland2r_artur"): tl("onland2r"),
    tl("geco_artur"): tl("geco"),
    "trade/pTransferLimit_ext_artur_v63.csv": "trade/pTransferLimit_ext_v62.csv",
}
REUSED = {tl("artur", "v62"): tl("base", "v62")}  # existing file, rebuilt by the rule in the check

ARMENIA = ("NoCTN", "NoNukeAM", "ArmeniaGasV61", "CaucasusGasNetback", "CaucasusRESigned", "GeorgiaPolicy",
           "RussiaOpen", "WorldGasHigh", "WorldGasLow")
OTHER_INT = ("T24", "Fixed", "EU24NT", "EU26LEV", "EU26HEV", "EU24GA", "EU24DE", "CBAMBan", "NoNukeEU",
             "EUDataCentres", "EUNuclearDelay", "EUREPlan")
EXT = ("EUCBAM", "EU24NT", "EU26LEV", "EU26HEV", "EU24GA", "EU24DE", "EU24NTCBAM")
COMBINED = {"Onland2RArTur": "Onland2R", "GECOArTur": "GECO"}  # Int case: its parent case
WAVE_SIZES = {"W9": 13, "W10": 19}

die = S2.die
name = S2.name


def waves():
    w9 = ([name("Int", "ArTur"), name("Ext", "ArTur")] + [name("Int", "ArTur", s) for s in ARMENIA]
          + [name("Int", c) for c in COMBINED])
    w10 = [name("Int", "ArTur", s) for s in OTHER_INT] + [name("Ext", "ArTur", s) for s in EXT]
    return {"W9": w9, "W10": w10}


def parent_of(col_name):
    """Scope, parent column name, for an ArTur column."""
    scope, case = col_name.split("_")[:2]
    if case in COMBINED:
        return scope, name(scope, COMBINED[case])
    sens = col_name.split("_")[2] if col_name.count("_") == 4 else None
    return scope, name(scope, "Base", sens)


# ---------------------------------------------------------------- files
def line_rows(rel):
    """The 8 rows of the line, in the column layout of rel."""
    t = S2.table(rel)
    if t["head"][:t["nkey"]] != ["z", "z2", "q"]:
        die("%s: key columns %s" % (rel, t["head"][:t["nkey"]]))
    return [",".join([a, b, q] + ["0.0" if y < FROM else MW for _, y in t["years"]])
            for a, b in (PAIR, PAIR[::-1]) for q in SEASONS]


def with_line(parent):
    t = S2.table(parent)
    there = [k for k in t["idx"] if (k[0], k[1]) in (PAIR, PAIR[::-1])]
    if there:
        die("%s already holds %s" % (parent, there))
    return S2.emit(t, t["lines"] + line_rows(parent))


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
    to_artur = {p: a for a, p in {**ARTUR, **REUSED}.items()}
    cols = {}
    for col_name in (k for w in waves().values() for k in w):
        _, parent = parent_of(col_name)
        if parent not in old:
            die("%s: parent column %s missing" % (col_name, parent))
        if col_name in old:
            die("%s already in a v6.3 scenario file" % col_name)
        col = dict(old[parent])
        if col["pTransferLimit"] not in to_artur:
            die("%s: border file %s of %s has no ArTur variant" % (col_name, col["pTransferLimit"], parent))
        col["pTransferLimit"] = to_artur[col["pTransferLimit"]]
        cols[col_name] = col
    return cols


def products():
    S2.MEM.clear()
    S2._TABLES.clear()
    files = {}
    for out, parent in ARTUR.items():
        S2.put(files, out, with_line(parent))
    old = load_old()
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
    print("Checks")
    print(" files")
    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    for out, parent in REUSED.items():
        say(with_line(parent) == S2.raw(out), "the rule rebuilds %s from %s byte for byte" % (out, parent))
    want = sorted((a, b, q) for a, b in (PAIR, PAIR[::-1]) for q in SEASONS)
    for out, parent in {**ARTUR, **REUSED}.items():
        changed, added = S2.diff(parent, out)
        t = S2.table(out)
        good = not changed and sorted(added) == want
        good &= all(v == (0.0 if y < FROM else float(MW)) for k in added for y, v in S2.vals(t, k).items())
        say(good, "%s = %s plus the 8 rows, %s MW from %d" % (out, parent, MW, FROM))

    print(" columns")
    w = waves()
    say({k: len(v) for k, v in w.items()} == WAVE_SIZES and len(cols) == sum(WAVE_SIZES.values()),
        "waves %s, %d columns" % (", ".join("%s %d" % (k, len(v)) for k, v in w.items()), len(cols)))
    if (DATA / SCEN_OUT).exists():
        say(S.load(SCEN_OUT)[1] == cols, "%s reads back as the %d columns" % (SCEN_OUT, len(cols)))
    bad = []
    for k, c in cols.items():
        _, parent = parent_of(k)
        d = {p for p in c if c[p] != old[parent][p]}
        if d != {"pTransferLimit"} or {**ARTUR, **REUSED}[c["pTransferLimit"]] != old[parent]["pTransferLimit"]:
            bad.append(k)
    say(not bad, "each column = its parent with the ArTur border file of the parent's border file%s"
        % ((": DIFFER %s" % bad) if bad else ""))
    missing = sorted({v for c in cols.values() for v in c.values()
                      if v.endswith((".csv", ".opt")) and not (DATA / v).exists()})
    say(not missing, "every file named by the columns exists%s" % (": MISSING %s" % missing if missing else ""))
    seen, bad_cols, topo_bad = {}, [], []
    for k, c in cols.items():
        key = tuple(S2.fileof(c, p) for p in ("zcmap", "zext", "y", "pHours", "pTransferLimit", "pNewTransmission",
                                              "pLossFactorInternal", "pExtTransferLimit", "pNewTransmissionExt"))
        if key not in seen:
            seen[key] = S2.model_rules(c)
        if seen[key]:
            bad_cols.append((k, seen[key][:4]))
        par = old[parent_of(k)[1]]
        rec, p_rec = (S2.nonzero(S2.fileof(x, "pTransferLimit"), S2.model_years(x)) for x in (c, par))
        if rec != {**p_rec, PAIR: set(SEASONS), PAIR[::-1]: set(SEASONS)} or PAIR in p_rec or PAIR[::-1] in p_rec \
                or S2.topology(c) != S2.topology(par):
            topo_bad.append(k)
    say(not bad_cols, "input rules of the model hold on the %d columns (%d distinct border sets)%s"
        % (len(cols), len(seen), "".join("\n        %s %s" % b for b in bad_cols[:8])))
    say(not topo_bad, "each column = the limit records of its parent plus Armenia to EastAna, same topology%s"
        % ((": DIFFER %s" % topo_bad) if topo_bad else ""))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
