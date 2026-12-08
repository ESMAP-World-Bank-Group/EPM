"""
v6.4 complement of 2026-12-08: nine Int runs that fill the gaps the v6.4 decks still show. Writes the 9 columns of
scenarios_v64_extra.csv and the 6 input files they need. Every column is a v6.4 column of scenarios_v64.csv with a few
files swapped, so it carries the Turkish zonal demand like every v6.4 run.

    python tools/build_v64_extra.py            write the files, then check them
    python tools/build_v64_extra.py --check    check only

Columns (parent column of scenarios_v64.csv, then the files swapped)
  Int_Onland2R_T24_v64_5y, Int_Onland2R_Fixed_v64_5y   the overland corridor under the two border variants, for the
      border row of its tornado. Parents Int_Base_T24 and Int_Base_Fixed, with the Onland2R loss file and a border
      file that is the border file of the variant plus the cells that the Onland2R file changes against the Base file
      (the rule of the AllCorridors variants in tools/build_v63_screen2.py). For T24 the rule gives back the existing
      v6.2 Onland2R file byte for byte, so that file is used, as Int_BSSC_T24 uses the v6.2 BSSC file.
  Int_AraZ_v64_5y   Armenia to AzerbaijanMain alone, both ways, 500 MW from 2032 (the AraZ rows of AllProjects).
  Int_ThraceGreece_v64_5y   the Greece leg of the EWTC alone: Trakia to Greece plus 775 MW from 2034 on every cell
      that is not 0 (the leg rows of AllProjects).
  Int_BSSCOnland2R_v64_5y   the BSSC and the overland corridor without the GEC. Parent Int_BSSC, with the Onland2R
      cells added to its border file and to its loss file.
  Int_FreeExpCables_v64_5y and its WorldGasHigh, EU24NT, EU26HEV twins   cable count test: the FreeExp column of the
      same sensitivity with the BSSC (Georgia to Romania) and the GEC (GEC_GE to Romania) open to 4 cables each, in
      place of 1 and 3. Size, cost and first year per cable unchanged. The hub link GEC_AZ to GEC_GE stays at
      3,783 MW (three GEC cables), so a fourth GEC cable can only carry Georgian and GEC_GE power.
No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402
import build_v63_screen2 as S2  # noqa: E402
import build_v63_projects as P  # noqa: E402

DATA = V.DATA
SCEN_IN = "scenarios_v64.csv"
SCEN_OUT = "scenarios_v64_extra.csv"
TAG = "_v64_5y"
tl = S2.tl

LOSS_BASE = "trade/pLossFactorInternal_robg_hvdc_v6.csv"
LOSS_BSSC = "trade/pLossFactorInternal_robg_bssc_hvdc_v6.csv"
LOSS_ONL = "trade/pLossFactorInternal_robg_onland2r_hvdc_v62.csv"
EXT_BASE = "trade/pExtTransferLimit_robg_v63.csv"
FREE = "trade/pNewTransmission_robg_freeexp_v63.csv"

ONL_T24 = tl("onland2r", "v62")  # existing file, rebuilt byte for byte by the rule (checked)
OUT = {
    "onl_fixed": tl("onland2r_fixed", "v64"),
    "araz": tl("araz", "v64"),
    "leg": "trade/pExtTransferLimit_robg_thracegreece_v64.csv",
    "bssc_onl": tl("bssc_onland2r", "v64"),
    "bssc_onl_loss": "trade/pLossFactorInternal_robg_bssc_onland2r_hvdc_v64.csv",
    "cables": "trade/pNewTransmission_robg_freeexp_cables4_v64.csv",
}
CABLES = {("Georgia", "Romania"): ("1", "4"), ("GEC_GE", "Romania"): ("3", "4")}
FREE_SENS = ("WorldGasHigh", "EU24NT", "EU26HEV")
ORDER = (["Int_FreeExpCables" + TAG] + ["Int_FreeExpCables_%s%s" % (s, TAG) for s in FREE_SENS]
         + ["Int_Onland2R_T24" + TAG, "Int_Onland2R_Fixed" + TAG, "Int_AraZ" + TAG, "Int_ThraceGreece" + TAG,
            "Int_BSSCOnland2R" + TAG])


def die(msg):
    sys.exit("STOP: " + msg)


def load_scen():
    raw = (DATA / SCEN_IN).read_bytes()
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    head = rows[0]
    cols = {head[j]: {r[0]: r[j] for r in rows[1:]} for j in range(1, len(head))}
    eol = "\r\n" if b"\r\n" in raw.split(b"\n", 1)[0] + b"\n" else "\n"
    return [r[0] for r in rows[1:]], cols, raw.startswith(b"\xef\xbb\xbf"), eol


def cables_file():
    """The FreeExp candidate file with the two cables opened to 4, nothing else changed."""
    ls, bom, eol = V.read(FREE)
    head = V.fields(ls[0])
    if ",".join(head) != S2.NT_HEAD:
        die("%s: header %s" % (FREE, head))
    mx = head.index("MaximumNumOfLines")
    out, hit = list(ls), []
    for i, x in enumerate(ls[1:], 1):
        f = V.fields(x)
        k = (f[0], f[1])
        if k in CABLES:
            old, new = CABLES[k]
            if f[mx] != old:
                die("%s %s: MaximumNumOfLines %s, expected %s" % (FREE, k, f[mx], old))
            f[mx] = new
            out[i] = ",".join(f) + (eol if x.endswith(eol) else "")
            hit.append(k)
    if sorted(hit) != sorted(CABLES):
        die("%s: cable rows found %s" % (FREE, hit))
    return V.encode(out, bom)


def products():
    """Every file this script writes, and the 9 columns as {name: (parent, {parameter: file})}."""
    S2.MEM.clear()
    S2._TABLES.clear()
    files = {}
    d_onl = S2.diff(tl("base"), tl("onland2r"))
    S2.put(files, OUT["onl_fixed"], S2.apply(tl("base_fixed"), d_onl, tl("onland2r")))
    S2.put(files, OUT["araz"], P.with_lines(tl("base"), ["AraZ"]))
    S2.put(files, OUT["leg"], P.ext_with(EXT_BASE, ["Leg"]))
    S2.put(files, OUT["bssc_onl"], S2.apply(tl("bssc"), d_onl, tl("onland2r")))
    S2.put(files, OUT["bssc_onl_loss"], S2.apply(LOSS_BSSC, S2.diff(LOSS_BASE, LOSS_ONL), LOSS_ONL))
    S2.put(files, OUT["cables"], cables_file())
    spec = {
        "Int_Onland2R_T24" + TAG: ("Int_Base_T24" + TAG, {"pLossFactorInternal": LOSS_ONL, "pTransferLimit": ONL_T24}),
        "Int_Onland2R_Fixed" + TAG: ("Int_Base_Fixed" + TAG, {"pLossFactorInternal": LOSS_ONL,
                                                              "pTransferLimit": OUT["onl_fixed"]}),
        "Int_AraZ" + TAG: ("Int_Base" + TAG, {"pTransferLimit": OUT["araz"]}),
        "Int_ThraceGreece" + TAG: ("Int_Base" + TAG, {"pExtTransferLimit": OUT["leg"]}),
        "Int_BSSCOnland2R" + TAG: ("Int_BSSC" + TAG, {"pTransferLimit": OUT["bssc_onl"],
                                                      "pLossFactorInternal": OUT["bssc_onl_loss"]}),
        "Int_FreeExpCables" + TAG: ("Int_FreeExp" + TAG, {"pNewTransmission": OUT["cables"]}),
    }
    for s in FREE_SENS:
        spec["Int_FreeExpCables_%s%s" % (s, TAG)] = ("Int_FreeExp_%s%s" % (s, TAG), {"pNewTransmission": OUT["cables"]})
    order, cols, bom, eol = load_scen()
    new = {}
    for n in ORDER:
        parent, swaps = spec[n]
        if parent not in cols:
            die("%s: parent %s not in %s" % (n, parent, SCEN_IN))
        col = dict(cols[parent])
        for p, f in swaps.items():
            if p not in col:
                die("%s: no parameter %s" % (n, p))
            col[p] = f
        new[n] = col
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(["paramNames"] + list(new))
    for p in order:
        w.writerow([p] + [new[n][p] for n in new])
    files[SCEN_OUT] = (b"\xef\xbb\xbf" if bom else b"") + buf.getvalue().encode("utf-8")
    return files, spec, cols, new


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
    files, spec, old, new = products()
    bad = []

    def say(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            bad.append(msg)

    for rel, data in files.items():
        p = DATA / rel
        say(p.exists() and p.read_bytes() == data, "%s on disk equals a fresh build" % rel)
    # border and loss files: each adds exactly the intended cells to its parent
    d_onl = S2.numeric(S2.diff(tl("base"), tl("onland2r")))
    for out, parent in ((OUT["onl_fixed"], tl("base_fixed")), (OUT["bssc_onl"], tl("bssc"))):
        say(S2.numeric(S2.diff(parent, out)) == d_onl, "%s = %s plus the Onland2R cells" % (out, parent))
    say(S2.apply(tl("base", "v62"), S2.diff(tl("base"), tl("onland2r")), tl("onland2r")) == (DATA / ONL_T24).read_bytes(),
        "the rule rebuilds %s byte for byte from the T24 Base border file, so Onland2R_T24 reuses it" % ONL_T24)
    d_b = S2.numeric(S2.diff(tl("base"), tl("bssc")))
    d_all = S2.numeric(S2.diff(tl("base"), OUT["bssc_onl"]))
    merged = ({**d_b[0], **d_onl[0]}, sorted(d_b[1] + d_onl[1]))
    say(not set(d_b[0]) & set(d_onl[0]) and d_all == merged,
        "%s = Base plus the BSSC cells plus the Onland2R cells, no overlap" % OUT["bssc_onl"])
    l_b = S2.numeric(S2.diff(LOSS_BASE, LOSS_BSSC))
    l_o = S2.numeric(S2.diff(LOSS_BASE, LOSS_ONL))
    l_all = S2.numeric(S2.diff(LOSS_BASE, OUT["bssc_onl_loss"]))
    say(l_all == ({**l_b[0], **l_o[0]}, sorted(l_b[1] + l_o[1])),
        "%s = Base losses plus the BSSC and Onland2R loss rows" % OUT["bssc_onl_loss"])
    # AraZ and the Greece leg: the same rows as in the AllProjects files
    ap, ar = S2.table(tl("allprojects")), S2.table(OUT["araz"])
    araz_keys = [k for k in ar["idx"] if (k[0], k[1]) in (P.LINES["AraZ"][0], P.LINES["AraZ"][0][::-1])]
    say(len(araz_keys) == 8 and all(S2.vals(ar, k) == S2.vals(ap, k) for k in araz_keys),
        "%s: 8 AraZ rows, equal to those of %s" % (OUT["araz"], tl("allprojects")))
    say(S2.numeric(S2.diff(tl("base"), OUT["araz"]))[0] == {}, "%s changes no Base row, it only adds AraZ" % OUT["araz"])
    lg, apx, b = S2.table(OUT["leg"]), S2.table(P.XL % "robg_allprojects_v63"), S2.table(EXT_BASE)
    leg_keys = [k for k in lg["idx"] if (k[0], k[1]) == P.LEG[0]]
    say(len(leg_keys) == 8 and all(S2.vals(lg, k) == S2.vals(apx, k) for k in leg_keys),
        "%s: 8 leg rows, equal to those of the AllProjects external file" % OUT["leg"])
    say(set(S2.diff(EXT_BASE, OUT["leg"])[0]) == set(leg_keys) - {k for k in leg_keys if S2.vals(b, k) == S2.vals(lg, k)},
        "%s changes the leg rows only" % OUT["leg"])
    # cables
    c_old, c_new = list(csv.reader(io.StringIO((DATA / FREE).read_text(encoding="utf-8-sig")))), \
        list(csv.reader(io.StringIO(files[OUT["cables"]].decode("utf-8-sig"))))
    changed = [(a[:2], a[3], n[3]) for a, n in zip(c_old, c_new) if a != n]
    say(len(c_old) == len(c_new) and sorted(changed) == sorted(([k[0], k[1]], v[0], v[1]) for k, v in CABLES.items()),
        "%s: only MaximumNumOfLines of the BSSC (1 to 4) and the GEC (3 to 4) changed" % OUT["cables"])
    # columns
    say(list(new) == ORDER and len(new) == 9, "9 columns in launch order")
    for n, (parent, swaps) in spec.items():
        diffs = {p for p in new[n] if new[n][p] != old[parent][p]}
        say(diffs == set(swaps), "%s = %s except %s" % (n, parent, sorted(swaps)))
        for p in ("pDemandProfile", "pDemandForecast"):
            say("trzonal" in new[n][p], "%s %s is the zonal demand (%s)" % (n, p, new[n][p]))
        missing = [f for f in new[n].values() if f.strip() and not (DATA / f.strip()).exists()]
        say(not missing, "%s: every file exists%s" % (n, "" if not missing else " (missing %s)" % missing))
    rows = list(csv.reader(io.StringIO((DATA / SCEN_OUT).read_text(encoding="utf-8-sig")))) if (DATA / SCEN_OUT).exists() else []
    say(bool(rows) and rows[0][1:] == ORDER and all(r[1:] == [new[n][r[0]] for n in ORDER] for r in rows[1:]),
        "%s reads back as built" % SCEN_OUT)
    print("All checks passed" if not bad else "%d checks FAILED" % len(bad))
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()
