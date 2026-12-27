# -*- coding: utf-8 -*-
"""Free expansion on the proposed Turkish internal limits (TRLimD: session B's table v2 with DIRECT imposed from 2032
as in every central run). MB's go of 27 December 2026: the FreeExpTR run on these limits, then her choice of the
free expansion set to add ("variantes + sensibilités TR"), ten columns in all:

  Int_FreeExpTR_TRLimD_v66f                 <- Int_FreeExpTR_v66f                 corridor and Turkish internal lines
  Int_FreeExp_TRLimD_v66f                   <- Int_FreeExp_v66f                   corridor lines only
  Int_FreeExpAll_TRLimD_v66f                <- Int_FreeExpAll_v66f                corridor and external lines
  Int_FreeExpCables_TRLimD_v66f             <- Int_FreeExpCables_v66f             the four cables
  Int_FreeExpTROnly_TRLimD_v66f             <- Int_FreeExpTROnly_v66f             Turkish internal lines only
  Int_FreeExpTR_TRLimDDaysP2_v66f           <- Int_FreeExpTR_DaysP2_v66f          representative days p2
  Int_FreeExpTR_TRLimDDaysD1_v66f           <- Int_FreeExpTR_DaysD1_v66f          representative days d1
  Int_FreeExpTR_TRLimDDR4_v66f              <- Int_FreeExpTR_DR4_v66f             WACC and discount rate 4 %
  Int_FreeExpTR_TRLimDTRCapex50_v66f        <- Int_FreeExpTR_TRCapex50_v66f       Turkish internal lines at 50 % capex
  Int_FreeExpTR_TRLimDWorldGasHigh_v66f     <- Int_FreeExpTR_WorldGasHigh_v66f    world gas price high

Each column is its parent column with one row changed: pTransferLimit goes from the central Base file
(trade/pTransferLimit_robg_base_hvdc_v66.csv) to the proposed limits file of Base
(trade/pTransferLimit_robg_base_trlimd_hvdc_v66.csv, written by tools/build_v66f_trlimd.py). The candidate files stay
those of the parents: their DIRECT row is the committed row of the central (Status 2, 0 MW), so DIRECT stays imposed
through the limits file and is never a candidate. Int_Base_TRLimD_v66f, the Base of these runs, must itself be the
central Base with only pTransferLimit changed (checked). The names put the proposed limits first, as in TRLimD2050.

New file only, scenarios_v66f_fetrlimd.csv, rows in the order of scenarios_v66f.csv; a row a parent file lacks stays
empty. An existing file is never overwritten; the same content is left as is.

    python -I -X utf8 tools/build_v66f_fetrlimd.py [--data <data folder>]
"""
import csv
import io
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "epm" / "input" / "data_blacksea"
if "--data" in sys.argv:
    DATA = Path(sys.argv[sys.argv.index("--data") + 1])
OUT = "scenarios_v66f_fetrlimd.csv"
TL_CENTRAL = "trade/pTransferLimit_robg_base_hvdc_v66.csv"
TL_TRLIMD = "trade/pTransferLimit_robg_base_trlimd_hvdc_v66.csv"
COLS = [  # new name, parent file, parent column
    ("Int_FreeExpTR_TRLimD_v66f", "scenarios_v66f.csv", "Int_FreeExpTR_v66f"),
    ("Int_FreeExp_TRLimD_v66f", "scenarios_v66f.csv", "Int_FreeExp_v66f"),
    ("Int_FreeExpAll_TRLimD_v66f", "scenarios_v66f.csv", "Int_FreeExpAll_v66f"),
    ("Int_FreeExpCables_TRLimD_v66f", "scenarios_v66f.csv", "Int_FreeExpCables_v66f"),
    ("Int_FreeExpTROnly_TRLimD_v66f", "scenarios_v66f.csv", "Int_FreeExpTROnly_v66f"),
    ("Int_FreeExpTR_TRLimDDaysP2_v66f", "scenarios_v66f.csv", "Int_FreeExpTR_DaysP2_v66f"),
    ("Int_FreeExpTR_TRLimDDaysD1_v66f", "scenarios_v66f.csv", "Int_FreeExpTR_DaysD1_v66f"),
    ("Int_FreeExpTR_TRLimDDR4_v66f", "scenarios_v66f.csv", "Int_FreeExpTR_DR4_v66f"),
    ("Int_FreeExpTR_TRLimDTRCapex50_v66f", "scenarios_v66f.csv", "Int_FreeExpTR_TRCapex50_v66f"),
    ("Int_FreeExpTR_TRLimDWorldGasHigh_v66f", "scenarios_v66f_b.csv", "Int_FreeExpTR_WorldGasHigh_v66f"),
]
DIRECT = {("CenterAna", "Trakia"), ("Trakia", "CenterAna")}


def stop(msg):
    raise SystemExit("build_v66f_fetrlimd: %s; nothing written" % msg)


def scenario(fname):
    with open(DATA / fname, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    cols = {head[j]: {r[0]: (r[j] if j < len(r) else "") for r in rows[1:]} for j in range(1, len(head))}
    return head[0], cols, [r[0] for r in rows[1:]]


def rows_of(name):
    with open(DATA / name, encoding="utf-8-sig", newline="") as fh:
        return list(csv.reader(fh))


def main():
    files = {f for _, f, _ in COLS} | {"scenarios_v66f.csv", "scenarios_v66f_trlimd.csv", "scenarios_v66f_c.csv"}
    sc = {f: scenario(f) for f in files}
    head0, central, order = sc["scenarios_v66f.csv"]
    extra = [r for f in sorted(files) for r in sc[f][2] if r not in order]
    order = order + list(dict.fromkeys(extra))
    names = [n for n, _, _ in COLS]
    for f in sorted(files):
        taken = sorted(set(names) & set(sc[f][1]))
        if taken:
            stop("columns %s exist already in %s" % (taken, f))

    # the Base of these runs: central Base with only pTransferLimit changed, to the proposed limits file
    base_c, base_d = central["Int_Base_v66f"], sc["scenarios_v66f_trlimd.csv"][1]["Int_Base_TRLimD_v66f"]
    d = [r for r in order if base_c.get(r, "") != base_d.get(r, "")]
    if d != ["pTransferLimit"] or base_c["pTransferLimit"] != TL_CENTRAL or base_d["pTransferLimit"] != TL_TRLIMD:
        stop("Int_Base_TRLimD_v66f differs from Int_Base_v66f on %s" % d)
    print("Int_Base_TRLimD_v66f = Int_Base_v66f with pTransferLimit %s -> %s" % (TL_CENTRAL, TL_TRLIMD))

    # the two limit files differ only on the eight proposed pairs (DIRECT included in both)
    a, b = rows_of(TL_CENTRAL), rows_of(TL_TRLIMD)
    if a[0] != b[0] or [r[:3] for r in a] != [r[:3] for r in b]:
        stop("the two transfer limit files have other headers or row keys")
    pairs = sorted({tuple(sorted((r[0], r[1]))) for r, s in zip(a[1:], b[1:]) if r != s})
    if len(pairs) != 8 or DIRECT & set(pairs):
        stop("the limit files differ on %d pairs (%s)" % (len(pairs), pairs))
    for f, t in ((TL_CENTRAL, a), (TL_TRLIMD, b)):
        d32 = {r[t[0].index("2032")] for r in t[1:] if (r[0], r[1]) in DIRECT}
        if d32 != {"4000.0"} and d32 != {"4000"}:
            stop("DIRECT in 2032 is %s in %s" % (d32, f))
    print("%s differs from %s on 8 pairs (both ways): %s; DIRECT 4,000 MW each way from 2032 in both"
          % (TL_TRLIMD, TL_CENTRAL, ", ".join("%s-%s" % p for p in pairs)))

    out = {}
    for name, fname, parent in COLS:
        p = sc[fname][1].get(parent)
        if p is None:
            stop("%s not found in %s" % (parent, fname))
        if p.get("pTransferLimit") != TL_CENTRAL:
            stop("%s reads %s, not the central Base limits" % (parent, p.get("pTransferLimit")))
        nt = p.get("pNewTransmission", "")
        cand = [r for r in rows_of(nt)[1:] if (r[0], r[1]) in DIRECT]
        if any(r[4] not in ("0", "0.0") or r[7] != "2" for r in cand):
            stop("%s: %s has DIRECT as a candidate (%s)" % (parent, nt, cand))
        c = {r: p.get(r, "") for r in order}
        c["pTransferLimit"] = TL_TRLIMD
        diff = [r for r in order if c[r] != p.get(r, "")]
        if diff != ["pTransferLimit"]:
            stop("%s differs from %s on %s" % (name, parent, diff))
        missing = sorted(v for v in c.values() if v.endswith((".csv", ".opt")) and not (DATA / v).exists())
        if missing:
            stop("%s names files that are not in the data folder: %s" % (name, missing))
        vs_base = [r for r in order if c[r] != base_d.get(r, "")]
        print("%-40s = %s with pTransferLimit changed; against Int_Base_TRLimD_v66f it differs on %s"
              % (name, parent, ", ".join(vs_base)))
        out[name] = c

    # second parent of the main run: FreeExpTR on TRLim (DIRECT a candidate) differs only by DIRECT
    t = sc["scenarios_v66f_c.csv"][1]["Int_FreeExpTR_TRLim_v66f"]
    m = out["Int_FreeExpTR_TRLimD_v66f"]
    d = [r for r in order if m[r] != t.get(r, "")]
    if d != ["pNewTransmission", "pTransferLimit"]:
        stop("Int_FreeExpTR_TRLimD_v66f differs from Int_FreeExpTR_TRLim_v66f on %s" % d)
    n1, n2 = rows_of(m["pNewTransmission"]), rows_of(t["pNewTransmission"])
    nd = [(x, y) for x, y in zip(n1, n2) if x != y]
    if len(n1) != len(n2) or len(nd) != 1 or (nd[0][0][0], nd[0][0][1]) not in DIRECT:
        stop("the candidate files of FreeExpTR and FreeExpTR_TRLim differ on more than the DIRECT row")
    l1, l2 = rows_of(m["pTransferLimit"]), rows_of(t["pTransferLimit"])
    if [r for r in l1 if (r[0], r[1]) not in DIRECT] != l2:
        stop("the TRLimD limits file is not the TRLim file plus the DIRECT rows")
    print("Int_FreeExpTR_TRLimD_v66f = Int_FreeExpTR_TRLim_v66f with DIRECT imposed instead of a candidate "
          "(candidate files differ on the DIRECT row only; limits file = TRLim file plus the 8 DIRECT rows)")

    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow([head0] + names)
    for r in order:
        w.writerow([r] + [out[n][r] for n in names])
    data = s.getvalue().encode("utf-8")
    p = DATA / OUT
    if p.exists():
        if p.read_bytes() == data:
            print("same content, left as is: %s" % p)
            return
        stop("%s exists with another content" % p)
    p.write_bytes(data)
    # read back
    h, cols, rws = scenario(OUT)
    if list(cols) != names or rws != order or any(cols[n] != out[n] for n in names):
        raise SystemExit("build_v66f_fetrlimd: read back of %s failed; delete the file" % p)
    print("wrote %s: %d columns, %d rows, %d bytes" % (p, len(names), len(order), len(data)))


if __name__ == "__main__":
    main()
