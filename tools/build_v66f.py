"""v6.6 final configuration (MB, 25 December 2026): c0 representative days and every transmission line over 35 years
instead of 30. Stage 1, the test lot: Base, BSSC, FreeExp and FreeExpTR under their final names (Int_<case>_v66f),
so the big rerun (stage 2, built later) can skip them.

Writes new files only in epm/input/data_blacksea (an existing file is left as is when its content is the same, and
the script stops when it differs):
- trade/pNewTransmission_none_v66_l35.csv, trade/pNewTransmission_robg_freeexp_v66_l35.csv,
  trade/pNewTransmission_robg_freeexp_tr_v66_l35.csv: the three candidate line files read by the v6.6 columns with
  Life 35 on every row (all rows read 30 today; no other field changes). No v6.6 column reads pNewTransmissionExt.
- scenarios_v66f_test.csv: Int_Base_v66f, Int_BSSC_v66f, Int_FreeExp_v66f, Int_FreeExpTR_v66f = the c0 columns of
  the four cases with their candidate line file at 35 years.

The line life enters the objective only through the annuity of the pNewTransmission lines (base.gms, internal lines
on each line's own Life). Base and imposed corridor cases build no candidate line: their solution stays the same and
their NPV falls by the same constant (the annuity of the two committed lines booked at zero capacity). Only the free
expansion cases change in the optimisation. The net value of an imposed corridor is then computed after the run
with the annuity at 35 years (CRF(6 %, 35) = 0.068974 against 0.072649, factor 0.9494).

The c0 column of a case = its v6.6 column (scenarios_v66.csv) with the rows where Int_Base_v66c0 differs from
Int_Base_v66 (scenarios_v66d.csv). Checks before writing: this rule gives back the c0 columns of BSSC, GECO and
Onland2R cell for cell and the FreeExp c0 column of scenarios_v66res.csv; no c0 row is a case row of FreeExp or
FreeExpTR; every test column reads pSettings_v66.csv (committed plants in the first model year at or after their
start year, fCommitNextModelYear 1).

    python tools/build_v66f.py [--check]      --check: run the checks, write nothing
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "epm" / "input" / "data_blacksea"
L35 = {"trade/pNewTransmission_none_v66.csv": "trade/pNewTransmission_none_v66_l35.csv",
       "trade/pNewTransmission_robg_freeexp_v66.csv": "trade/pNewTransmission_robg_freeexp_v66_l35.csv",
       "trade/pNewTransmission_robg_freeexp_tr_v66.csv": "trade/pNewTransmission_robg_freeexp_tr_v66_l35.csv"}
TEST = ["Int_Base_v66f", "Int_BSSC_v66f", "Int_FreeExp_v66f", "Int_FreeExpTR_v66f"]


def stop(msg):
    sys.exit("build_v66f: %s; nothing written" % msg)


def read_scen(name):
    return pd.read_csv(DATA / name, index_col=0, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def life35(src):
    """Text of a candidate line file with Life 35 on every row; every row must read 30 and nothing else changes."""
    raw = (DATA / src).read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(eol)
    head = lines[0].split(",")
    if "Life" not in head:
        stop("%s has no Life column" % src)
    k = head.index("Life")
    out, n = [lines[0]], 0
    for ln in lines[1:]:
        if ln == "":
            out.append(ln)
            continue
        f = ln.split(",")
        if len(f) != len(head):
            stop("%s: a row with %d fields, header has %d" % (src, len(f), len(head)))
        if f[k] != "30":
            stop("%s: Life %s on %s to %s, expected 30" % (src, f[k], f[0], f[1]))
        f[k] = "35"
        out.append(",".join(f))
        n += 1
    return eol.join(out), n


def build():
    v = read_scen("scenarios_v66.csv")
    d = read_scen("scenarios_v66d.csv")
    res = read_scen("scenarios_v66res.csv")
    rows = list(d.index)
    base_v66 = v["Int_Base_v66"].reindex(rows, fill_value="")
    base_c0 = d["Int_Base_v66c0"]
    c0_rows = {k: base_c0[k] for k in rows if base_c0[k] != base_v66[k]}

    def to_c0(col):
        s = v[col].reindex(rows, fill_value="").copy()
        for k, val in c0_rows.items():
            s[k] = val
        return s

    for case in ("BSSC", "GECO", "Onland2R"):
        bad = [k for k in rows if to_c0("Int_%s_v66" % case)[k] != d["Int_%s_v66c0" % case][k]]
        if bad:
            stop("the c0 rule does not give back Int_%s_v66c0 on %s" % (case, bad))
    bad = [k for k in rows if to_c0("Int_FreeExp_v66")[k] != res["Int_FreeExp_v66c0"].reindex(rows, fill_value="")[k]]
    if bad:
        stop("the c0 rule does not give back Int_FreeExp_v66c0 of scenarios_v66res.csv on %s" % bad)
    for case in ("FreeExp", "FreeExpTR"):
        own = {k for k in rows if v["Int_%s_v66" % case].reindex(rows, fill_value="")[k] != base_v66[k]}
        if own & set(c0_rows):
            stop("case rows of %s also changed by the c0 rule: %s" % (case, sorted(own & set(c0_rows))))
    print("c0 rule checked: gives back the c0 columns of BSSC, GECO, Onland2R and FreeExp")

    c0 = {"Int_Base_v66f": base_c0.copy(), "Int_BSSC_v66f": d["Int_BSSC_v66c0"].copy(),
          "Int_FreeExp_v66f": to_c0("Int_FreeExp_v66"), "Int_FreeExpTR_v66f": to_c0("Int_FreeExpTR_v66")}
    cols = {}
    for name in TEST:
        s = c0[name]
        if s.get("pSettings") != "pSettings_v66.csv":
            stop("%s reads %s, expected pSettings_v66.csv" % (name, s.get("pSettings")))
        if s.get("pNewTransmission") not in L35:
            stop("%s reads %s, not one of the three candidate files" % (name, s.get("pNewTransmission")))
        s["pNewTransmission"] = L35[s["pNewTransmission"]]
        cols[name] = s
    scen = pd.DataFrame(cols, index=rows)
    scen.index.name = d.index.name
    files = {}
    for src, dst in L35.items():
        text, n = life35(src)
        files[dst] = text.encode("utf-8")
        print("%s: %d rows, Life 30 -> 35" % (dst, n))
    files["scenarios_v66f_test.csv"] = scen.to_csv(lineterminator="\n").encode("utf-8")
    return files, scen


def main():
    files, scen = build()
    for name, data in files.items():
        p = DATA / name
        if p.exists() and p.read_bytes() != data:
            stop("%s exists with another content" % name)
    if "--check" in sys.argv:
        print("checks passed, %d files would be written, columns %s" % (len(files), ", ".join(scen.columns)))
        return
    for name, data in files.items():
        p = DATA / name
        if p.exists():
            print("same content, left as is: %s" % name)
            continue
        p.write_bytes(data)
        print("wrote %s (%d bytes)" % (name, len(data)))


if __name__ == "__main__":
    main()
