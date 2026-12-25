"""v6.6 final configuration, stage 2, first part: the 24 central cases of v6.5 and the robustness runs of the eight
main cases (other day sets p2 and d1, 4 % discount rate), all on the c0 days with every line over 35 years
(MB, 25 December 2026). The sensitivities come in a second part.

Writes into a staging folder by default (nothing in the data folder, nothing for DVC or git); --install copies the
same files into epm/input/data_blacksea (new files only: an existing file must hold the same bytes).

Rules
- Base = Int_Base_v66f of scenarios_v66f_test.csv (c0 column with the 35 year candidate file).
- A central case = the Base plus the rows its v6.5 central column changes against Int_Base_v65_5y, as the v6.6
  builder did for BSSC, GECO, Onland2R and AllCorridors: transfer limit, loss and zone map files are kept as they are
  (the v6.6 base transfer file differs from the v6.3 one only by the GEC hub link rows, zones that exist only in the
  cases that bring their own hub rows). Candidate line files are replaced by v6.6 versions at 35 years: the
  free expansion files of v6.6, and for FreeExpAll and FreeExpCables the change of their v6.5 file against
  pNewTransmission_robg_freeexp_v63.csv carried onto pNewTransmission_robg_freeexp_v66.csv (cost changes as a ratio,
  other fields as values, new rows as they are), then Life 35; the external candidates of FreeExpAll at Life 35.
- New cases: FreeExpTROnly (free expansion of the Turkish grid alone: the 16 internal reinforcements and the east to
  west trunk, no cross-border candidate, trunk losses in) and NoDIRECT (the Base without the CenterAna to Trakia
  HVDC: its transfer rows and its committed cost row taken out) and EastTrunk (the east to west trunk alone at 3 GW
  from 2031, as in Onland2R, with the v6.3 trunk files; MB chose 3 GW over the 4 GW of the TEİAŞ plan).
- Days p2 and d1: the case column with the rows of the day set (rows where Int_Base_v66<set> differs from
  Int_Base_v66ref in scenarios_v66d.csv) in place of the c0 rows.
- Discount 4 %: pSettings_v66_dr4.csv = pSettings_v66.csv with DR and WACC at 0.04.

Checks before writing: the rule gives back, cell for cell, the four test columns and the c0 columns of GECO, Onland2R
and AllCorridors with the 35 year file; the day set rule gives back the p2 and d1 columns of BSSC, GECO and Onland2R
of scenarios_v66d.csv with the 35 year file; every column reads a file that exists in the data folder or the staging.

    python tools/build_v66f_main.py [--stage <dir>] [--install]
"""
import argparse
import csv
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "epm" / "input" / "data_blacksea"
STAGE = ROOT.parent / "Data" / "v66f_build" / "staging"
MAIN8 = ["Base", "BSSC", "GECO", "Onland2R", "ArTur", "FreeExp", "AllCorridors", "FreeExpTR"]
L35 = {"trade/pNewTransmission_none_v66.csv": "trade/pNewTransmission_none_v66_l35.csv",
       "trade/pNewTransmission_robg_freeexp_v63.csv": "trade/pNewTransmission_robg_freeexp_v66_l35.csv",
       "trade/pNewTransmission_robg_freeexp_tr_v63.csv": "trade/pNewTransmission_robg_freeexp_tr_v66_l35.csv",
       "trade/pNewTransmission_robg_freeexp_all_v63.csv": "trade/pNewTransmission_robg_freeexp_all_v66_l35.csv",
       "trade/pNewTransmission_robg_freeexp_cables4_v64.csv": "trade/pNewTransmission_robg_freeexp_cables4_v66_l35.csv"}
EXT35 = {"trade/pNewTransmissionExt_robg_freeexp.csv": "trade/pNewTransmissionExt_robg_freeexp_l35.csv"}
# new cases (MB, 25 December 2026): free expansion of the Turkish grid alone, and the Base without DIRECT
TRZ = {"Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"}
F_TRONLY = "trade/pNewTransmission_tronly_v66_l35.csv"
F_NODIRECT_TL = "trade/pTransferLimit_robg_base_nodirect_hvdc_v66.csv"
F_NODIRECT_NT = "trade/pNewTransmission_none_nodirect_v66_l35.csv"
DIRECT = {("CenterAna", "Trakia"), ("Trakia", "CenterAna")}
HUB_LINKS = {("AzerbaijanMain", "GEC_AZ"), ("GEC_AZ", "GEC_GE"), ("GEC_GE", "Georgia")}


def stop(msg):
    sys.exit("build_v66f_main: %s; nothing written" % msg)


def read_scen(name):
    return pd.read_csv(DATA / name, index_col=0, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def rows_of(path):
    raw = (DATA / path).read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    lines = [ln for ln in raw.split(eol) if ln != ""]
    return lines[0], [ln.split(",") for ln in lines[1:]], eol, raw.endswith(eol)


def fmt(ref_cell, value):
    """A number in the style of the reference cell (one decimal if the reference has a point, else an integer)."""
    if "." in ref_cell:
        return ("%.1f" % value) if abs(value - round(value, 1)) < 1e-9 else repr(value)
    if abs(value - round(value)) > 1e-9:  # a cost cut to 75 % may not be a whole number
        return "%.1f" % value
    return str(int(round(value)))


def carry(variant, ref_old, ref_new):
    """Candidate file: the change of `variant` against `ref_old` carried onto `ref_new`, then Life 35."""
    h_v, r_v, _, _ = rows_of(variant)
    h_o, r_o, _, _ = rows_of(ref_old)
    h_n, r_n, eol, tail = rows_of(ref_new)
    if not h_v == h_o == h_n:
        stop("candidate file headers differ: %s, %s, %s" % (variant, ref_old, ref_new))
    head = h_n.split(",")
    k_cost, k_life = head.index("CostPerLine"), head.index("Life")
    old = {tuple(r[:2]): r for r in r_o}
    new = {tuple(r[:2]): r for r in r_n}
    out = [list(r) for r in r_n]
    pos = {tuple(r[:2]): i for i, r in enumerate(out)}
    for r in r_v:
        key = tuple(r[:2])
        if key not in old:  # a row the variant adds: as it is
            if key in new:
                stop("%s adds %s, which %s already has" % (variant, key, ref_new))
            out.append(list(r))
            pos[key] = len(out) - 1
            continue
        if key not in new:
            stop("%s changes %s, which %s no longer has" % (variant, key, ref_new))
        o, row = old[key], out[pos[key]]
        for k in range(2, len(head)):
            if r[k] == o[k]:
                continue
            if k == k_cost:
                ratio = float(r[k]) / float(o[k])
                row[k] = fmt(row[k], round(float(row[k]) * ratio, 1))
            else:
                row[k] = r[k]
    # the GEC hub links are candidates in v6.6, while the v6.5 GEC candidate carried the whole route (cost 4,400 =
    # sea 3,450 + hub links 900 + 25 + 25): a change of the GEC cost or number of cables applies to them too
    k_max = head.index("MaximumNumOfLines")
    gec = ("GEC_GE", "Romania")
    if gec in old and gec in new:
        o_g = old[gec]
        v_g = next((r for r in r_v if tuple(r[:2]) == gec), None)
        if v_g is not None:
            for r in out:
                if tuple(r[:2]) in HUB_LINKS:
                    if v_g[k_cost] != o_g[k_cost]:
                        ratio = float(v_g[k_cost]) / float(o_g[k_cost])
                        r[k_cost] = fmt(r[k_cost], round(float(r[k_cost]) * ratio, 1))
                    if v_g[k_max] != o_g[k_max] and float(v_g[k_max]) > float(r[k_max]):
                        r[k_max] = v_g[k_max]
    for row in out:
        if row[k_life] not in ("30", "30.0", "35"):
            stop("%s: Life %s on %s" % (variant, row[k_life], row[:2]))
        row[k_life] = "35"
    return eol.join([h_n] + [",".join(r) for r in out]) + (eol if tail else "")


def life35_only(path):
    h, rs, eol, tail = rows_of(path)
    k = h.split(",").index("Life")
    for r in rs:
        if r[k] != "30":
            stop("%s: Life %s on %s, expected 30" % (path, r[k], r[:2]))
        r[k] = "35"
    return eol.join([h] + [",".join(r) for r in rs]) + (eol if tail else "")


def tr_only():
    """Candidates of FreeExpTROnly: the rows of pNewTransmission_none_v66.csv (committed lines booked at zero
    capacity, closed candidates) plus every open candidate of the FreeExpTR file with both ends in Türkiye's nine
    zones (the 16 internal reinforcements and the east to west trunk); Life 35."""
    h, base_rows, eol, tail = rows_of("trade/pNewTransmission_none_v66.csv")
    h2, tr_rows, _, _ = rows_of("trade/pNewTransmission_robg_freeexp_tr_v66.csv")
    if h != h2:
        stop("headers of the none and FreeExpTR candidate files differ")
    head = h.split(",")
    k_st, k_max, k_life = head.index("Status"), head.index("MaximumNumOfLines"), head.index("Life")
    keys = {tuple(r[:2]) for r in base_rows}
    add = [r for r in tr_rows if r[0] in TRZ and r[1] in TRZ and r[k_st] == "3" and float(r[k_max]) > 0
           and tuple(r[:2]) not in keys]
    if len(add) != 17:
        stop("%d open Turkish candidates in the FreeExpTR file, expected 17 (16 corridors and the trunk)" % len(add))
    out = [list(r) for r in base_rows] + [list(r) for r in add]
    for r in out:
        if r[k_life] != "30":
            stop("Life %s on %s" % (r[k_life], r[:2]))
        r[k_life] = "35"
    return eol.join([h] + [",".join(r) for r in out]) + (eol if tail else "")


def without_direct(path, key_cols):
    """A file without its DIRECT rows (CenterAna to Trakia, both ways); Life 35 if it is a candidate file."""
    h, rs, eol, tail = rows_of(path)
    head = h.split(",")
    keep = [r for r in rs if (r[key_cols[0]], r[key_cols[1]]) not in DIRECT]
    if len(rs) - len(keep) == 0:
        stop("no DIRECT row in %s" % path)
    if "Life" in head:
        k = head.index("Life")
        for r in keep:
            if r[k] != "30":
                stop("Life %s on %s" % (r[k], r[:2]))
            r[k] = "35"
    return eol.join([h] + [",".join(r) for r in keep]) + (eol if tail else ""), len(rs) - len(keep)


def settings_dr4():
    raw = (DATA / "pSettings_v66.csv").read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(eol)
    for key in ("DR", "WACC"):
        hit = [i for i, ln in enumerate(lines) if ln.split(",")[-2:-1] == [key]]
        if len(hit) != 1:
            stop("%s on %d lines of pSettings_v66.csv" % (key, len(hit)))
        head, _, val = lines[hit[0]].rpartition(",")
        if val.strip() != "0.06":
            stop("%s is %s in pSettings_v66.csv, expected 0.06" % (key, val))
        lines[hit[0]] = head + ",0.04"
    return (b"\xef\xbb\xbf" if bom else b"") + eol.join(lines).encode("utf-8")


def build():
    v5 = read_scen("scenarios_v65.csv")
    v6 = read_scen("scenarios_v66.csv")
    d = read_scen("scenarios_v66d.csv")
    res = read_scen("scenarios_v66res.csv")
    test = read_scen("scenarios_v66f_test.csv")
    rows = list(test.index) + ["pNewTransmissionExt"]  # read by FreeExpAll only (external candidates)
    assert "pNewTransmissionExt" not in test.index
    test = test.reindex(rows, fill_value="")
    d = d.reindex(rows, fill_value="")
    res = res.reindex(rows, fill_value="")
    base = test["Int_Base_v66f"]
    b65 = v5["Int_Base_v65_5y"].reindex(rows, fill_value="")
    centrals = sorted({c.split("_")[1] for c in v5.columns
                       if c.startswith("Int_") and c.endswith("_v65_5y") and c.count("_") == 3})
    assert len(centrals) == 24, centrals

    def central(case):
        col = base.copy()
        c65 = v5["Int_%s_v65_5y" % case].reindex(rows, fill_value="")
        for k in rows:
            if c65[k] == b65[k]:
                continue
            if k == "pNewTransmission":
                if c65[k] not in L35:
                    stop("%s reads %s, no 35 year version planned" % (case, c65[k]))
                col[k] = L35[c65[k]]
            elif k == "pNewTransmissionExt":
                if c65[k] not in EXT35:
                    stop("%s reads %s, no 35 year version planned" % (case, c65[k]))
                col[k] = EXT35[c65[k]]
            elif k in ("pTransferLimit", "pLossFactorInternal", "zcmap", "pExtTransferLimit"):
                col[k] = c65[k]
            else:
                stop("%s changes %s against the v6.5 Base, no rule for it" % (case, k))
        return col

    cols = {"Int_%s_v66f" % c: central(c) for c in centrals}
    # new cases: Turkish grid alone in free expansion (trunk losses in), and the Base without DIRECT
    col = base.copy()
    col["pNewTransmission"] = F_TRONLY
    col["pLossFactorInternal"] = "trade/pLossFactorInternal_robg_trunk_hvdc_v63.csv"
    cols["Int_FreeExpTROnly_v66f"] = col
    col = base.copy()
    if col["pTransferLimit"] != "trade/pTransferLimit_robg_base_hvdc_v66.csv":
        stop("the Base reads %s" % col["pTransferLimit"])
    col["pTransferLimit"], col["pNewTransmission"] = F_NODIRECT_TL, F_NODIRECT_NT
    cols["Int_NoDIRECT_v66f"] = col
    # east trunk alone at 3 GW (MB, 25 December 2026: as in Onland2R, so the branches' increment reads directly):
    # the v6.3 trunk files, like the other v6.3 case files (no hub zones in this case)
    col = base.copy()
    col["pTransferLimit"] = "trade/pTransferLimit_robg_trunk_hvdc_v63.csv"
    col["pLossFactorInternal"] = "trade/pLossFactorInternal_robg_trunk_hvdc_v63.csv"
    cols["Int_EastTrunk_v66f"] = col
    new_cases = ["EastTrunk", "NoDIRECT", "FreeExpTROnly"]

    # checks: the four test columns and the c0 columns already run, with the 35 year file
    def l35(col):
        col = col.reindex(rows, fill_value="").copy()
        col["pNewTransmission"] = {"trade/pNewTransmission_none_v66.csv": "trade/pNewTransmission_none_v66_l35.csv",
                                   "trade/pNewTransmission_robg_freeexp_v66.csv":
                                       "trade/pNewTransmission_robg_freeexp_v66_l35.csv"}[col["pNewTransmission"]]
        return col

    expect = {c: test[c] for c in test.columns}
    expect.update({"Int_GECO_v66f": l35(d["Int_GECO_v66c0"]), "Int_Onland2R_v66f": l35(d["Int_Onland2R_v66c0"]),
                   "Int_AllCorridors_v66f": l35(res["Int_AllCorridors_v66c0"])})
    for name, want in expect.items():
        bad = [k for k in rows if cols[name][k] != want[k]]
        if bad:
            stop("%s differs from the column already run on %s" % (name, bad))
    print("central rule checked on %s" % ", ".join(sorted(expect)))

    # day sets p2 and d1 on the eight main cases
    ref = d["Int_Base_v66ref"]
    c0_rows = [k for k in rows if d["Int_Base_v66c0"][k] != ref[k]]
    for s in ("p2", "d1"):
        set_rows = {k: d["Int_Base_v66%s" % s][k] for k in rows if d["Int_Base_v66%s" % s][k] != ref[k]}
        if set(set_rows) != set(c0_rows):
            stop("day set %s changes rows %s, c0 changes %s" % (s, sorted(set_rows), sorted(c0_rows)))
        for case in MAIN8:
            col = cols["Int_%s_v66f" % case].copy()
            for k, val in set_rows.items():
                col[k] = val
            cols["Int_%s_Days%s_v66f" % (case, s.upper())] = col
        for case in ("BSSC", "GECO", "Onland2R"):
            want = l35(d["Int_%s_v66%s" % (case, s)])
            bad = [k for k in rows if cols["Int_%s_Days%s_v66f" % (case, s.upper())][k] != want[k]]
            if bad:
                stop("day set %s rule does not give back Int_%s_v66%s on %s" % (s, case, s, bad))
    print("day set rule checked on the p2 and d1 columns of BSSC, GECO and Onland2R")

    # discount rate 4 %
    for case in MAIN8:
        col = cols["Int_%s_v66f" % case].copy()
        if col["pSettings"] != "pSettings_v66.csv":
            stop("Int_%s_v66f reads %s" % (case, col["pSettings"]))
        col["pSettings"] = "pSettings_v66_dr4.csv"
        cols["Int_%s_DR4_v66f" % case] = col

    files = {"pSettings_v66_dr4.csv": settings_dr4(),
             "trade/pNewTransmission_robg_freeexp_all_v66_l35.csv":
                 carry("trade/pNewTransmission_robg_freeexp_all_v63.csv", "trade/pNewTransmission_robg_freeexp_v63.csv",
                       "trade/pNewTransmission_robg_freeexp_v66.csv").encode("utf-8"),
             "trade/pNewTransmission_robg_freeexp_cables4_v66_l35.csv":
                 carry("trade/pNewTransmission_robg_freeexp_cables4_v64.csv",
                       "trade/pNewTransmission_robg_freeexp_v63.csv",
                       "trade/pNewTransmission_robg_freeexp_v66.csv").encode("utf-8"),
             "trade/pNewTransmissionExt_robg_freeexp_l35.csv":
                 life35_only("trade/pNewTransmissionExt_robg_freeexp.csv").encode("utf-8"),
             F_TRONLY: tr_only().encode("utf-8")}
    text, n = without_direct("trade/pTransferLimit_robg_base_hvdc_v66.csv", (0, 1))
    files[F_NODIRECT_TL] = text.encode("utf-8")
    print("%s: %d DIRECT rows taken out" % (F_NODIRECT_TL, n))
    text, n = without_direct("trade/pNewTransmission_none_v66.csv", (0, 1))
    files[F_NODIRECT_NT] = text.encode("utf-8")
    print("%s: %d DIRECT row taken out (its cost no longer booked)" % (F_NODIRECT_NT, n))
    sens_cols, sens_files = sensitivities(v5, rows, cols, base)
    for name in sens_files:
        if name in files:
            stop("file %s written twice" % name)
    files.update(sens_files)
    cols.update(sens_cols)
    order = (["Int_%s_v66f" % c for c in ["Base", "BSSC", "FreeExp", "FreeExpTR"]] +
             ["Int_%s_v66f" % c for c in centrals if c not in ("Base", "BSSC", "FreeExp", "FreeExpTR")] +
             ["Int_%s_v66f" % c for c in new_cases] +
             ["Int_%s_Days%s_v66f" % (c, s) for s in ("P2", "D1") for c in MAIN8] +
             ["Int_%s_DR4_v66f" % c for c in MAIN8] +
             list(sens_cols))
    assert sorted(order) == sorted(cols), set(order) ^ set(cols)
    scen = pd.DataFrame({c: cols[c] for c in order}, index=rows)
    scen.index.name = test.index.name
    files["scenarios_v66f.csv"] = scen.to_csv(lineterminator="\n").encode("utf-8")

    # every file named by a column exists in the data folder or among the files written here
    missing = sorted({v for c in scen.columns for v in scen[c] if v.endswith(".csv")
                      and not (DATA / v).exists() and v not in files})
    if missing:
        stop("files named by the columns but missing: %s" % missing)
    return files, scen


# ---------------------------------------------------------------------------------------------- sensitivities, part a
# The v6.5 sensitivities that carry over without new price series, on their v6.5 cases, and the new sensitivities
# with a plain input rule (MB's list of 25 December 2026). Left for part b: the EU and world gas price sensitivities
# (border prices on the c0 days from session A), EUREPlan and GeorgiaPolicy, every country at its plan, the TEİAŞ
# plan, the Turkish carbon market, the dry year and the Dobrogea split.
SENS_PORT = ["EUDataCentres", "RussiaOpen", "NoCTN", "T24", "Fixed", "CBAMBan", "ArmeniaGasV61", "CaucasusGasNetback",
             "NoNukeAM", "NoNukeEU", "EUNuclearDelay", "CaucasusRESigned", "Capex50", "Capex75", "Capex150",
             "TRCapex50", "KazPriceHigh", "KazPriceLow"]
SENS_NEW = {"TRDemandHigh": ["Base", "BSSC", "GECO", "Onland2R", "ArTur", "FreeExp"],
            "TRDemandLow": ["Base", "BSSC", "GECO", "Onland2R", "ArTur", "FreeExp"],
            "TRPlanPace": ["Base", "Onland2R"], "Sinop": ["Base", "Onland2R"],
            "GasPlantsMarket": ["Base", "Onland2R"], "CauSolarHigh": ["Base", "GECO"]}
NT66 = {"trade/pNewTransmission_robg_freeexp_v63.csv": "trade/pNewTransmission_robg_freeexp_v66.csv",
        "trade/pNewTransmission_robg_freeexp_tr_v63.csv": "trade/pNewTransmission_robg_freeexp_tr_v66.csv"}
GEN65, GEN66 = "supply/pGenDataInput_v63_s5.csv", "supply/pGenDataInput_v66.csv"
FUEL65, FUEL66 = "supply/pFuelPrice_robg_v62.csv", "supply/pFuelPrice_robg_v66.csv"
HOURS = ["t%02d" % i for i in range(1, 25)]


def table(path):
    raw = (DATA / path).read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    eol = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if r]
    return rows[0], rows[1:], eol, bom


def write_table(head, rows, eol, bom):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(head)
    w.writerows(rows)
    return (b"\xef\xbb\xbf" if bom else b"") + buf.getvalue().encode("utf-8")


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def gen_variant(edits, add=()):
    """pGenDataInput_v66.csv with cells changed {(g, column): text} and rows added (lists)."""
    head, rows, eol, bom = table(GEN66)
    k = {c: i for i, c in enumerate(head)}
    by_g = {r[0]: r for r in rows}
    for (g, col), val in edits.items():
        if g not in by_g:
            stop("generator %s not in %s" % (g, GEN66))
        by_g[g][k[col]] = val
    return write_table(head, rows + [list(r) for r in add], eol, bom)


def gen_carry(sens, path):
    """Cells of a v6.5 fleet sensitivity file that differ from the v6.5 fleet file, carried onto the v6.6 file. StYr of
    EUNuclearDelay as a difference (four years later than the central); any other cell as its value, refused where
    v6.6 changed the same cell, except a start year of 2050 or later (never built)."""
    h5, r5, _, _ = table(GEN65)
    hs, rs, _, _ = table(path)
    h6, r6, _, _ = table(GEN66)
    if not h5 == hs == h6:
        stop("fleet file headers differ for %s" % sens)
    b5, s6 = {r[0]: r for r in r5}, {r[0]: r for r in r6}
    edits = {}
    for r in rs:
        if r[0] not in b5:
            stop("%s adds generator %s" % (sens, r[0]))
        for i, col in enumerate(h5[1:], 1):
            a, b = r[i], b5[r[0]][i]
            if (num(a), a if num(a) is None else None) == (num(b), b if num(b) is None else None):
                continue
            if r[0] not in s6:
                stop("%s changes %s, not in v6.6" % (sens, r[0]))
            c6 = s6[r[0]][i]
            if sens == "EUNuclearDelay" and col == "StYr":
                edits[(r[0], col)] = str(int(float(c6)) + int(float(a)) - int(float(b)))
                continue
            if num(c6) != num(b) and not (col == "StYr" and num(a) is not None and num(a) >= 2050):
                stop("%s: %s %s changed by v6.6 (%s to %s) and by the sensitivity (%s)" % (sens, r[0], col, b, c6, a))
            edits[(r[0], col)] = a
    return gen_variant(edits), edits


def fuel_carry(sens, path):
    """Fuel price cells a v6.5 sensitivity changes against the v6.5 file, set on the v6.6 file; refused where v6.6
    changed the same cell."""
    h5, r5, _, _ = table(FUEL65)
    hs, rs, _, _ = table(path)
    h6, r6, eol, bom = table(FUEL66)
    if not h5 == hs == h6:
        stop("fuel file headers differ for %s" % sens)
    b5 = {tuple(r[:2]): r for r in r5}
    s6 = {tuple(r[:2]): r for r in r6}
    n = 0
    for r in rs:
        key = tuple(r[:2])
        for i in range(2, len(h5)):
            if num(r[i]) == num(b5[key][i]):
                continue
            if num(s6[key][i]) != num(b5[key][i]):
                stop("%s: %s %s changed by v6.6 and by the sensitivity" % (sens, key, h5[i]))
            s6[key][i] = r[i]
            n += 1
    return write_table(h6, r6, eol, bom), n


def kaz(path, factor):
    """A c0 border price file with the Kazakh prices times factor (the v6.5 files: exactly 1.2 and 0.8)."""
    head, rows, eol, bom = table(path)
    k = [head.index(h) for h in HOURS]
    z = head.index("zext")
    n = 0
    for r in rows:
        if r[z] == "Kazakhstan":
            for i in k:
                r[i] = repr(round(float(r[i]) * factor, 6))
            n += 1
    if not n:
        stop("no Kazakh row in %s" % path)
    return write_table(head, rows, eol, bom)


def demand(path, f):
    """Turkish demand: national growth since 2025 times f, one ratio per year on the energy and peak of the nine
    zones (table of 24 December: 1.12 gives about 680 TWh in 2040, 0.66 about 551)."""
    head, rows, eol, bom = table(path)
    yrs = [h for h in head if h.isdigit()]
    zi, ti = head.index("z"), head.index("type")
    nat = {y: sum(float(r[head.index(y)]) for r in rows if r[zi] in TRZ and r[ti] == "Energy") for y in yrs}
    ratio = {y: ((nat["2025"] + (nat[y] - nat["2025"]) * f) / nat[y] if int(y) >= 2025 else 1.0) for y in yrs}
    for r in rows:
        if r[zi] in TRZ:
            for y in yrs:
                r[head.index(y)] = "%.6f" % (float(r[head.index(y)]) * ratio[y])
    return write_table(head, rows, eol, bom), nat["2040"] * ratio["2040"] / 1e3


def sensitivities(v5, rows, cols, base):
    out, files, log = {}, {}, []
    b65 = v5["Int_Base_v65_5y"].reindex(rows, fill_value="")
    if base["pGenDataInput"] != GEN66 or base["pFuelPrice"] != FUEL66:
        stop("the Base reads %s and %s" % (base["pGenDataInput"], base["pFuelPrice"]))
    for s in SENS_PORT:
        cases = [c.split("_")[1] for c in v5.columns if c.endswith("_%s_v65_5y" % s) and c.startswith("Int_")]
        for case in cases:
            col = cols["Int_%s_v66f" % case].copy()
            c65 = v5["Int_%s_%s_v65_5y" % (case, s)].reindex(rows, fill_value="")
            cc65 = v5["Int_%s_v65_5y" % case].reindex(rows, fill_value="")
            for k in rows:
                if c65[k] == cc65[k]:
                    continue
                v = c65[k]
                if k in ("pDemandForecast", "pExtTransferLimit"):
                    if base[k] != b65[k]:
                        stop("%s: v6.6 changed the base of %s" % (s, k))
                    col[k] = v
                elif k == "pTransferLimit":
                    col[k] = v
                elif k == "pNewTransmission":
                    if cc65[k] not in NT66:
                        stop("%s %s: no v6.6 reference for %s" % (s, case, cc65[k]))
                    name = v.replace("_v63.csv", "_v66_l35.csv").replace("_v64.csv", "_v66_l35.csv")
                    if name not in files:
                        files[name] = carry(v, cc65[k], NT66[cc65[k]]).encode("utf-8")
                    col[k] = name
                elif k == "pFuelPrice":
                    name = "supply/pFuelPrice_robg_%s_v66.csv" % s.lower()
                    if name not in files:
                        files[name], n = fuel_carry(s, v)
                        log.append("%s: %d fuel price cells" % (name, n))
                    col[k] = name
                elif k == "pGenDataInput":
                    name = "supply/pGenDataInput_v66_%s.csv" % s.lower()
                    if name not in files:
                        files[name], edits = gen_carry(s, v)
                        log.append("%s: %s" % (name, ", ".join("%s %s=%s" % (g, c, x) for (g, c), x in edits.items())))
                    col[k] = name
                elif k in ("pTradePrice", "pTradePriceExport") and s in ("KazPriceHigh", "KazPriceLow"):
                    f = 1.2 if s == "KazPriceHigh" else 0.8
                    name = base[k].replace("_v6_c0.csv", "_%s_v66_c0.csv" % s.lower())
                    if name == base[k]:
                        stop("unexpected border price file %s" % base[k])
                    if name not in files:
                        files[name] = kaz(base[k], f)
                    col[k] = name
                else:
                    stop("%s %s changes %s, no rule" % (s, case, k))
            out["Int_%s_%s_v66f" % (case, s)] = col
    # new sensitivities
    head, grows, _, _ = table(GEN66)
    k = {c: i for i, c in enumerate(head)}
    tr_vre = {"PV": 5700.0, "OnshoreWind": 2800.0, "OffshoreWind": 400.0}
    pace, before = {}, {}
    for r in grows:
        if r[k["z"]] in TRZ and r[k["Status"]] == "3" and r[k["tech"]] in tr_vre:
            before.setdefault(r[k["tech"]], []).append((r[0], float(r[k["BuildLimitperYear"]])))
    for tech, lst in before.items():
        tot = sum(v for _, v in lst)
        for g, v in lst:
            pace[(g, "BuildLimitperYear")] = "%.1f" % (v * tr_vre[tech] / tot)
        log.append("plan pace %s: %.0f -> %.0f MW a year over %d zones" % (tech, tot, tr_vre[tech], len(lst)))
    sinop = {("SINOP_%d" % i, "Status"): "2" for i in range(1, 5)}
    gas = {}
    for r in grows:
        if r[k["tech"]] in ("CCGT", "OCGT") and r[k["f"]] == "Gas" and r[k["Status"]] == "3":
            c = num(r[k["Capex"]])
            if r[k["tech"]] == "CCGT" and c == 1.0:
                gas[(r[0], "Capex")] = "1.8"
            elif r[k["tech"]] == "OCGT" and c == 0.8:
                gas[(r[0], "Capex")] = "1.2"
    log.append("gas plants at market cost: %d candidate rows (CCGT 1.0 -> 1.8, OCGT 0.8 -> 1.2 M$/MW)" % len(gas))
    by_g = {r[0]: r for r in grows}
    for g, want in (("Georgia_PV_Cand", "140"), ("Armenia_PV_Cand", "100"), ("AzerbaijanMain_PV_Generic", "175")):
        if num(by_g[g][k["BuildLimitperYear"]]) != float(want):
            stop("%s build limit %s, expected %s" % (g, by_g[g][k["BuildLimitperYear"]], want))
    sol = {("Georgia_PV_Cand", "BuildLimitperYear"): "180", ("Armenia_PV_Cand", "BuildLimitperYear"): "150"}
    az = list(by_g["AzerbaijanMain_PV_Generic"])
    az[0], az[k["StYr"]], az[k["BuildLimitperYear"]] = "AzerbaijanMain_PV_Generic_2031", "2031", "275"
    newfiles = {"TRPlanPace": ("supply/pGenDataInput_v66_trplanpace.csv", gen_variant(pace)),
                "Sinop": ("supply/pGenDataInput_v66_sinop.csv", gen_variant(sinop)),
                "GasPlantsMarket": ("supply/pGenDataInput_v66_gasplants.csv", gen_variant(gas)),
                "CauSolarHigh": ("supply/pGenDataInput_v66_causolarhigh.csv", gen_variant(sol, add=[az]))}
    for s, (name, data) in newfiles.items():
        files[name] = data
    for s, f in (("TRDemandHigh", 1.12), ("TRDemandLow", 0.66)):
        name = "load/pDemandForecast_v66_%s.csv" % s.lower()
        files[name], twh = demand(base["pDemandForecast"], f)
        log.append("%s: Turkish energy %.1f TWh in 2040" % (name, twh))
        newfiles[s] = (name, None)
    for s, cases in SENS_NEW.items():
        name = newfiles[s][0]
        row = "pDemandForecast" if s.startswith("TRDemand") else "pGenDataInput"
        for case in cases:
            col = cols["Int_%s_v66f" % case].copy()
            if col[row] != base[row]:
                stop("Int_%s_v66f reads %s for %s" % (case, col[row], row))
            col[row] = name
            out["Int_%s_%s_v66f" % (case, s)] = col
    for line in log:
        print("  " + line)
    return out, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=str(STAGE))
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    files, scen = build()
    root = DATA if a.install else Path(a.stage) / "data_blacksea"
    for name, data in files.items():
        p = DATA / name
        if p.exists() and p.read_bytes() != data:
            stop("%s exists in the data folder with another content" % name)
    for name, data in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.read_bytes() == data:
            print("same content, left as is: %s" % p)
            continue
        p.write_bytes(data)
        print("wrote %s (%d bytes)" % (p, len(data)))
    print("scenarios_v66f.csv: %d columns (%s)" % (len(scen.columns), "installed" if a.install else "staged"))


if __name__ == "__main__":
    main()
