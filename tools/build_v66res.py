"""v6.6 reserve test on the c0 representative days (MB, 25 December 2026): interconnections counted at 75 % in the
country planning reserve instead of 50 % (V1), and the same with the penalty for unmet planning reserve at 90,000
$/MW-yr instead of 60,000 (V2). No change of costs. Cases Base, BSSC, GECO, Onland2R, AllCorridors, FreeExp and ArTur.

Writes new files only in epm/input/data_blacksea (an existing file is left as is when its content is the same, and
the script stops when it differs):
- pSettings_v66_res75.csv: pSettings_v66.csv with sIntercoReserveShare and sExtIntercoReserveShare at 0.75 (0.5);
- pSettings_v66_res75v90.csv: the same with ReserveVoLL at 90000 (60000);
- trade/pTransferLimit_robg_artur_hvdc_v66.csv: pTransferLimit_robg_base_hvdc_v66.csv plus the Armenia to East
  Anatolia line of the v6.5 ArTur case, 500 MW both ways from 2032 (the eight rows of
  pTransferLimit_robg_artur_hvdc_v63.csv that its base file does not have; the transfer limit file is the only
  difference between Int_ArTur_v65_5y and Int_Base_v65_5y in scenarios_v65.csv);
- scenarios_v66res.csv: 17 columns, all on the c0 days:
    Int_AllCorridors_v66c0, Int_FreeExp_v66c0, Int_ArTur_v66c0   central c0 references missing from the rep day lot
                                                                  (Base, BSSC, GECO and Onland2R c0 are in it)
    Int_<case>_Res75_v66c0                                        V1, the seven cases
    Int_<case>_Res75V90_v66c0                                     V2, the seven cases

The c0 columns of AllCorridors and FreeExp are their v6.6 columns (scenarios_v66.csv) with the rows where
Int_Base_v66c0 differs from Int_Base_v66 (days, profiles, availability, border prices). Checks before writing: this
rule gives back the c0 columns of scenarios_v66d.csv for BSSC, GECO and Onland2R cell for cell; none of these rows is
a case row of AllCorridors or FreeExp; every column the variants start from reads pSettings_v66.csv; the c0 Base
reads pTransferLimit_robg_base_hvdc_v66.csv.

Launcher: tools/run_v66res.sh (six lots, one zip per lot).

    python tools/build_v66res.py [--check]      --check: run the checks, write nothing
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "epm" / "input" / "data_blacksea"
CASES = ["Base", "BSSC", "GECO", "Onland2R", "AllCorridors", "FreeExp", "ArTur"]
SET75, SET90 = "pSettings_v66_res75.csv", "pSettings_v66_res75v90.csv"
TL_BASE, TL_ARTUR = "trade/pTransferLimit_robg_base_hvdc_v66.csv", "trade/pTransferLimit_robg_artur_hvdc_v66.csv"
ARTUR_LINE = {("Armenia", "EastAna"), ("EastAna", "Armenia")}
# lot order of tools/run_v66res.sh: the column order of the file
ORDER = ["Int_Base_Res75_v66c0", "Int_Base_Res75V90_v66c0", "Int_ArTur_v66c0",
         "Int_BSSC_Res75_v66c0", "Int_BSSC_Res75V90_v66c0", "Int_GECO_Res75_v66c0",
         "Int_GECO_Res75V90_v66c0", "Int_Onland2R_Res75_v66c0", "Int_Onland2R_Res75V90_v66c0",
         "Int_AllCorridors_v66c0", "Int_AllCorridors_Res75_v66c0", "Int_AllCorridors_Res75V90_v66c0",
         "Int_FreeExp_v66c0", "Int_FreeExp_Res75_v66c0", "Int_FreeExp_Res75V90_v66c0",
         "Int_ArTur_Res75_v66c0", "Int_ArTur_Res75V90_v66c0"]


def stop(msg):
    sys.exit("build_v66res: %s; nothing written" % msg)


def read_scen(name):
    return pd.read_csv(DATA / name, index_col=0, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def settings_text(raw, changes):
    """pSettings text with the value of each key replaced; each key on exactly one line with the expected value."""
    eol = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(eol)
    for key, (old, new) in changes.items():
        hit = [i for i, ln in enumerate(lines) if ln.split(",")[-2:-1] == [key]]
        if len(hit) != 1:
            stop("%s found on %d lines of pSettings_v66.csv" % (key, len(hit)))
        i = hit[0]
        head, _, val = lines[i].rpartition(",")
        if val.strip() != old:
            stop("%s is %s in pSettings_v66.csv, expected %s" % (key, val.strip(), old))
        lines[i] = head + "," + new
    return eol.join(lines)


def build():
    v = read_scen("scenarios_v66.csv")
    d = read_scen("scenarios_v66d.csv")
    rows = list(d.index)
    if set(v.index) - set(rows):
        stop("rows of scenarios_v66.csv missing from scenarios_v66d.csv: %s" % sorted(set(v.index) - set(rows)))
    base_v66 = v["Int_Base_v66"].reindex(rows, fill_value="")
    base_c0 = d["Int_Base_v66c0"]
    c0_rows = {k: base_c0[k] for k in rows if base_c0[k] != base_v66[k]}
    print("c0 rule, rows where Int_Base_v66c0 differs from Int_Base_v66: %s" % ", ".join(sorted(c0_rows)))

    def to_c0(col):
        s = v[col].reindex(rows, fill_value="").copy()
        for k, val in c0_rows.items():
            s[k] = val
        return s

    for case in ("BSSC", "GECO", "Onland2R"):
        got, want = to_c0("Int_%s_v66" % case), d["Int_%s_v66c0" % case]
        bad = [k for k in rows if got[k] != want[k]]
        if bad:
            stop("the c0 rule does not give back Int_%s_v66c0 on %s" % (case, bad))
    print("c0 rule gives back the c0 columns of BSSC, GECO and Onland2R cell for cell")
    for case in ("AllCorridors", "FreeExp"):
        own = {k for k in rows if v["Int_%s_v66" % case].reindex(rows, fill_value="")[k] != base_v66[k]}
        if own & set(c0_rows):
            stop("case rows of %s also changed by the c0 rule: %s" % (case, sorted(own & set(c0_rows))))
        print("case rows of %s: %s" % (case, ", ".join(sorted(own))))

    if base_c0.get("pTransferLimit") != TL_BASE:
        stop("Int_Base_v66c0 reads %s, expected %s" % (base_c0.get("pTransferLimit"), TL_BASE))
    artur = base_c0.copy()
    artur["pTransferLimit"] = TL_ARTUR
    central = {"Base": base_c0, "BSSC": d["Int_BSSC_v66c0"], "GECO": d["Int_GECO_v66c0"],
               "Onland2R": d["Int_Onland2R_v66c0"], "AllCorridors": to_c0("Int_AllCorridors_v66"),
               "FreeExp": to_c0("Int_FreeExp_v66"), "ArTur": artur}
    cols = {"Int_AllCorridors_v66c0": central["AllCorridors"], "Int_FreeExp_v66c0": central["FreeExp"],
            "Int_ArTur_v66c0": central["ArTur"]}
    for case in CASES:
        if central[case].get("pSettings") != "pSettings_v66.csv":
            stop("the c0 column of %s reads %s, expected pSettings_v66.csv" % (case, central[case].get("pSettings")))
        for tag, f in (("Res75", SET75), ("Res75V90", SET90)):
            s = central[case].copy()
            s["pSettings"] = f
            cols["Int_%s_%s_v66c0" % (case, tag)] = s
    if sorted(cols) != sorted(ORDER):
        stop("columns and lot order differ")
    scen = pd.DataFrame({c: cols[c] for c in ORDER}, index=rows)
    scen.index.name = d.index.name

    # files
    raw_set = (DATA / "pSettings_v66.csv").read_bytes().decode("utf-8-sig")
    bom = (DATA / "pSettings_v66.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    share = {"sIntercoReserveShare": ("0.5", "0.75"), "sExtIntercoReserveShare": ("0.5", "0.75")}
    t75 = settings_text(raw_set, share)
    t90 = settings_text(raw_set, dict(share, ReserveVoLL=("60000", "90000")))
    raw_tl = (DATA / TL_BASE).read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw_tl else "\n"
    tl = raw_tl.split(eol)
    if any(tuple(ln.split(",")[:2]) in ARTUR_LINE for ln in tl[1:]):
        stop("%s already holds an Armenia to East Anatolia row" % TL_BASE)
    src = (DATA / "trade" / "pTransferLimit_robg_artur_hvdc_v63.csv").read_bytes().decode("utf-8").splitlines()
    if src[0] != tl[0]:
        stop("headers of pTransferLimit_robg_artur_hvdc_v63.csv and %s differ" % TL_BASE)
    add = [ln for ln in src[1:] if tuple(ln.split(",")[:2]) in ARTUR_LINE]
    if len(add) != 8:
        stop("%d Armenia to East Anatolia rows in pTransferLimit_robg_artur_hvdc_v63.csv, expected 8" % len(add))
    body = [ln for ln in tl if ln != ""]
    t_tl = eol.join(body + add) + (eol if raw_tl.endswith(eol) else "")
    t_scen = scen.to_csv(lineterminator="\n")
    return {SET75: ((b"\xef\xbb\xbf" if bom else b"") + t75.encode("utf-8")),
            SET90: ((b"\xef\xbb\xbf" if bom else b"") + t90.encode("utf-8")),
            TL_ARTUR: t_tl.encode("utf-8"), "scenarios_v66res.csv": t_scen.encode("utf-8")}, scen


def main():
    files, scen = build()
    for name, data in files.items():
        p = DATA / name
        if p.exists() and p.read_bytes() != data:
            stop("%s exists with another content" % name)
    if "--check" in sys.argv:
        print("checks passed, %d files would be written, %d columns" % (len(files), len(scen.columns)))
        return
    for name, data in files.items():
        p = DATA / name
        if p.exists():
            print("same content, left as is: %s" % name)
            continue
        p.write_bytes(data)
        print("wrote %s (%d bytes)" % (name, len(data)))
    print("scenarios_v66res.csv: %d columns, %d rows" % (len(scen.columns), len(scen.index)))


if __name__ == "__main__":
    main()
