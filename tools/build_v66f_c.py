"""v6.6 final configuration, part c (MB's go, 26 December 2026): 22 columns, 18 in scenarios_v66f_c.csv (run by
tools/run_v66f.sh with LOT_SIZE=9: lot 1 Türkiye, lot 2 Caucasus and Thrace) and the 4 two year runs in
scenarios_v66f_2y.csv (run one at a time, MAX_RUNS=1). Each column is a column of scenarios_v66f.csv or
scenarios_v66f_b.csv with only the rows of its change replaced; new files only.

  TEIASN, TEIAS15N (Base, Onland2R): the four TEIAS columns of part b with the four Sinop units imposed. The cells are
      those of the Sinop sensitivity (supply/pGenDataInput_v66_sinop.csv against supply/pGenDataInput_v66.csv,
      Status 3 to 2), set on teias/pGenDataInput_v66_teias.csv, so Turkish nuclear reaches 9.6 GW in 2040.
  CauREHigh (Base, BSSC, GECO, Onland2R, ArTur, FreeExp): yearly limit 500 MW for the generic solar and onshore wind
      candidates of Georgia, Azerbaijan (main zone) and Armenia (six rows). Named projects, Nakhchivan, potentials
      and the Georgian wind life (25 years, as in every other run) are unchanged.
  OnlandExit (Base): the Thrace to Bulgaria border +2,000 MW each way from 2031, the rule of the v6.3 exit file
      (pTransferLimit_robg_exit_hvdc_v63.csv against pTransferLimit_robg_base_hvdc_v63.csv) on the v6.6 Base file.
  2y (Base, BSSC, GECO, Onland2R): two year model years (y_2y.csv), as in scenarios_v65_2y.csv; nothing else.
  TRLim (Base, BSSC, GECO, Onland2R, FreeExpTR): Turkish internal limits of session B's table v2 (hourly flows
      measured in 2026) on eight pairs, both ways, every quarter and every year; the eight other pairs unchanged.
      DIRECT (CenterAna to Trakia, 4,000 MW from 2032) leaves the limits (the rows the NoDIRECT file drops) and
      becomes a candidate in pNewTransmission (CapacityPerLine 4000, Status 3; entry 2032, cost 3,100 M$, life 35).
  AMWind30 (Base, ArTur): the Armenian onshore wind profile of the c0 days scaled to a 30 % capacity factor (best 10 %
      of sites, Global Wind Atlas x 0.86 = 0.31), hours capped at 1; every other profile unchanged.

Every new file is edited line by line: the lines it does not change keep their bytes. The builder then checks each new
file against its parent cell by cell and each column against its parent row by row, and stops on any surprise.
Writes into the staging folder by default; --install writes into epm/input/data_blacksea (new files only).

    python tools/build_v66f_c.py [--stage <dir>] [--install]
"""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v66f_main as M  # noqa: E402

DATA = M.DATA
STAGE = M.STAGE.parent / "staging_c"
OUT = "scenarios_v66f_c.csv"
OUT2 = "scenarios_v66f_2y.csv"
BOM = b"\xef\xbb\xbf"

SINOP_REF = ("supply/pGenDataInput_v66.csv", "supply/pGenDataInput_v66_sinop.csv")
TEIAS_GEN = "teias/pGenDataInput_v66_teias.csv"
TEIAS_SINOP = "teias/pGenDataInput_v66_teias_sinop.csv"
TEIAS_COLS = {"Int_Base_TEIAS_v66f": "Int_Base_TEIASN_v66f", "Int_Base_TEIAS15_v66f": "Int_Base_TEIAS15N_v66f",
              "Int_Onland2R_TEIAS_v66f": "Int_Onland2R_TEIASN_v66f",
              "Int_Onland2R_TEIAS15_v66f": "Int_Onland2R_TEIAS15N_v66f"}

GEN = "supply/pGenDataInput_v66.csv"
CAU_GEN = "supply/pGenDataInput_v66_caurehigh.csv"
CAU_LIMIT = "500"
CAU_ROWS = {"Georgia_PV_Cand": "140", "Georgia_Wind_Cand": "130", "AzerbaijanMain_PV_Generic": "175",
            "AzerbaijanMain_Wind_Generic": "122.9", "Armenia_PV_Cand": "100", "Armenia_Wind_Cand": "121"}
CAU_CASES = ("Base", "BSSC", "GECO", "Onland2R", "ArTur", "FreeExp")

EXIT_REF = ("trade/pTransferLimit_robg_base_hvdc_v63.csv", "trade/pTransferLimit_robg_exit_hvdc_v63.csv")
BASE_TL = "trade/pTransferLimit_robg_base_hvdc_v66.csv"
EXIT_TL = "trade/pTransferLimit_robg_exit_hvdc_v66.csv"
EXIT_MW = 2000.0

Y2 = "y_2y.csv"
Y2_CASES = ("Base", "BSSC", "GECO", "Onland2R")

# session B, table v2 (message of 26 December 2026, 18:16): MW each way, model value then measured proposal
TRLIM = {("NorthWest", "Trakia"): (2000, 4000), ("CenterAna", "NorthWest"): (6000, 4000),
         ("CenterBlack", "NorthWest"): (4000, 1000), ("CenterAna", "SouthEast"): (8000, 4300),
         ("CenterAna", "EastMed"): (3000, 3800), ("CenterAna", "CenterBlack"): (4000, 2900),
         ("CenterBlack", "EastAna"): (3000, 1500), ("EastAna", "SouthEast"): (3000, 2000)}
TRLIM_CASES = {"Base": "base", "BSSC": "bssc", "GECO": "geco", "Onland2R": "onland2r", "FreeExpTR": "base"}
NODIRECT_REF = (BASE_TL, "trade/pTransferLimit_robg_base_nodirect_hvdc_v66.csv")
DIRECT = ("CenterAna", "Trakia")
NEWTRANS = {"trade/pNewTransmission_none_v66_l35.csv": "trade/pNewTransmission_none_directcand_v66_l35.csv",
            "trade/pNewTransmission_robg_freeexp_tr_v66_l35.csv":
                "trade/pNewTransmission_robg_freeexp_tr_directcand_v66_l35.csv"}
DIRECT_ROW = {"EarliestEntry": "2032", "MaximumNumOfLines": "1", "CapacityPerLine": "4000.0", "CostPerLine": "3100",
              "Life": "35", "Status": "3"}

VRE = "supply/pVREProfile_v66_c0.csv"
VRE_AM = "supply/pVREProfile_v66_c0_amwind30.csv"
HOURS = "pHours_c0.csv"
AM_TARGET = 0.30
AM_CASES = ("Base", "ArTur")


def stop(msg):
    sys.exit("build_v66f_c: %s; nothing written" % msg)


def parse(raw):
    bom = raw.startswith(BOM)
    txt = (raw[len(BOM):] if bom else raw).decode("utf-8")
    term = "\r\n" if "\r\n" in txt else "\n"
    lines = txt.split(term)
    header = next(csv.reader([lines[0]]))
    return bom, term, lines, header


def rows_of(raw, nkey):
    bom, term, lines, header = parse(raw)
    out = {}
    for ln in lines[1:]:
        if ln:
            f = next(csv.reader([ln]))
            out[tuple(f[:nkey])] = f
    return header, out


def edit_lines(raw, nkey, edits=None, drops=(), adds=()):
    """edits {key: {column: value}}, drops: keys to remove, adds: rows to append. Lines not touched keep their bytes."""
    edits = edits or {}
    bom, term, lines, header = parse(raw)
    idx = {h: i for i, h in enumerate(header)}
    out, seen = [lines[0]], set()
    tail = []
    if lines and lines[-1] == "":
        tail = [""]
        lines = lines[:-1]
    for ln in lines[1:]:
        if not ln:
            out.append(ln)
            continue
        f = next(csv.reader([ln]))
        k = tuple(f[:nkey])
        if k in drops:
            seen.add(k)
            continue
        if k in edits:
            for col, val in edits[k].items():
                if col not in idx:
                    stop("column %s missing" % col)
                f[idx[col]] = val
            s = io.StringIO()
            csv.writer(s, lineterminator="").writerow(f)
            ln = s.getvalue()
            seen.add(k)
        out.append(ln)
    for f in adds:
        s = io.StringIO()
        csv.writer(s, lineterminator="").writerow(f)
        out.append(s.getvalue())
    missing = (set(edits) | set(drops)) - seen
    if missing:
        stop("keys not found: %s" % sorted(missing)[:5])
    data = term.join(out + tail).encode("utf-8")
    return (BOM + data) if bom else data


def cell_diff(raw_a, raw_b, nkey):
    """Changed cells, removed keys and added keys between two files of the same header."""
    ha, ra = rows_of(raw_a, nkey)
    hb, rb = rows_of(raw_b, nkey)
    if ha != hb:
        stop("headers differ")
    cells = {}
    for k in set(ra) & set(rb):
        for i, h in enumerate(ha):
            if ra[k][i] != rb[k][i]:
                cells[(k, h)] = (ra[k][i], rb[k][i])
    return cells, sorted(set(ra) - set(rb)), sorted(set(rb) - set(ra))


def fmt1(v):
    return "%.1f" % v


def fmt6(v):
    """Six decimals at most, trailing zeros dropped, one decimal kept (0.0, 1.0), as the profile files write them."""
    s = ("%.6f" % v).rstrip("0")
    return s + "0" if s.endswith(".") else s


def teias_sinop():
    a, b = (DATA / SINOP_REF[0]).read_bytes(), (DATA / SINOP_REF[1]).read_bytes()
    cells, rem, add = cell_diff(a, b, 1)
    if rem or add or {h for (_, h) in cells} != {"Status"} or len(cells) != 4:
        stop("the Sinop sensitivity is not four Status cells")
    teias = (DATA / TEIAS_GEN).read_bytes()
    _, tr = rows_of(teias, 1)
    ha, _ = rows_of(teias, 1)
    edits = {}
    for (k, h), (old, new) in cells.items():
        if tr[k][ha.index(h)] != old:
            stop("%s %s is %s in the TEIAS file, not %s" % (k, h, tr[k][ha.index(h)], old))
        edits[k] = {h: new}
    return {TEIAS_SINOP: edit_lines(teias, 1, edits)}, edits


def cau_high():
    raw = (DATA / GEN).read_bytes()
    h, r = rows_of(raw, 1)
    edits = {}
    for g, old in CAU_ROWS.items():
        f = r.get((g,))
        if f is None or f[h.index("Status")] != "3" or f[h.index("BuildLimitperYear")] != old:
            stop("%s is not a candidate at %s MW a year" % (g, old))
        edits[(g,)] = {"BuildLimitperYear": CAU_LIMIT}
    return {CAU_GEN: edit_lines(raw, 1, edits)}, edits


def onland_exit():
    a, b = (DATA / EXIT_REF[0]).read_bytes(), (DATA / EXIT_REF[1]).read_bytes()
    cells, rem, add = cell_diff(a, b, 3)
    if rem or add:
        stop("the v6.3 exit file adds or drops rows")
    years = set()
    for (k, h), (old, new) in cells.items():
        if k[:2] not in (("Trakia", "Bulgaria"), ("Bulgaria", "Trakia")) or abs(float(new) - float(old) - EXIT_MW) > 1e-6:
            stop("the v6.3 exit rule is not +%d MW on Thrace and Bulgaria: %s %s" % (EXIT_MW, k, h))
        years.add(h)
    raw = (DATA / BASE_TL).read_bytes()
    h, r = rows_of(raw, 3)
    edits = {}
    for k in [k for k in r if k[:2] in (("Trakia", "Bulgaria"), ("Bulgaria", "Trakia"))]:
        edits[k] = {y: fmt1(float(r[k][h.index(y)]) + EXIT_MW) for y in sorted(years)}
    if len(edits) != 8:
        stop("Thrace and Bulgaria rows: %d, not 8" % len(edits))
    return {EXIT_TL: edit_lines(raw, 3, edits)}, (min(years), max(years))


def tr_limits(cols):
    """New transfer files with table v2 and without DIRECT, one per parent file; new pNewTransmission files."""
    a, b = (DATA / NODIRECT_REF[0]).read_bytes(), (DATA / NODIRECT_REF[1]).read_bytes()
    cells, rem, add = cell_diff(a, b, 3)
    if cells or add or sorted({k[:2] for k in rem}) != [("CenterAna", "Trakia"), ("Trakia", "CenterAna")]:
        stop("the NoDIRECT file is not the eight DIRECT rows dropped")
    files, names, report = {}, {}, []
    for case, tag in TRLIM_CASES.items():
        parent = cols["Int_%s_v66f" % case]["pTransferLimit"]
        new = "trade/pTransferLimit_robg_%s_trlim_hvdc_v66.csv" % tag
        names[case] = (parent, new)
        if new in files:
            if PLAN[new][0] != parent:
                stop("%s would come from two parents" % new)
            continue
        PLAN[new] = (parent, 3)
        raw = (DATA / parent).read_bytes()
        h, r = rows_of(raw, 3)
        years = [c for c in h if c.isdigit()]
        edits = {}
        for (z1, z2), (model, proposed) in TRLIM.items():
            for pair in ((z1, z2), (z2, z1)):
                keys = [k for k in r if k[:2] == pair]
                if len(keys) != 4:
                    stop("%s: pair %s has %d rows" % (parent, pair, len(keys)))
                for k in keys:
                    vals = {float(r[k][h.index(y)]) for y in years}
                    if vals != {float(model)}:
                        report.append("%s %s: values %s, table v2 assumed %d" % (parent, k, sorted(vals), model))
                    edits[k] = {y: fmt1(proposed) for y in years}
        drops = [k for k in r if k[:2] in (DIRECT, DIRECT[::-1])]
        if len(drops) != 8:
            stop("%s: DIRECT has %d rows" % (parent, len(drops)))
        files[new] = edit_lines(raw, 3, edits, drops=drops)
    for parent, new in NEWTRANS.items():
        raw = (DATA / parent).read_bytes()
        h, r = rows_of(raw, 2)
        f = r.get(DIRECT)
        if f is None or f[h.index("Status")] != "2" or f[h.index("CapacityPerLine")] != "0":
            stop("%s: DIRECT is not a committed cost row" % parent)
        for col, val in DIRECT_ROW.items():
            if col not in ("CapacityPerLine", "Status") and f[h.index(col)] != val:
                stop("%s: DIRECT %s is %s, not %s" % (parent, col, f[h.index(col)], val))
        files[new] = edit_lines(raw, 2, {DIRECT: {"CapacityPerLine": DIRECT_ROW["CapacityPerLine"],
                                                  "Status": DIRECT_ROW["Status"]}})
    return files, names, report


def am_wind():
    raw = (DATA / VRE).read_bytes()
    h, r = rows_of(raw, 4)
    hours = (DATA / HOURS).read_bytes()
    hh, hr = rows_of(hours, 2)
    tcols = [c for c in h if len(c) == 3 and c[0] == "t" and c[1:].isdigit()]   # t01 to t24, not "tech"
    pts = []
    for k, f in r.items():
        if k[0] == "Armenia" and k[1] == "OnshoreWind":
            w = hr[(k[2], k[3])]
            for t in tcols:
                pts.append((k, t, float(f[h.index(t)]), float(w[hh.index(t)])))
    if not pts:
        stop("no Armenian onshore wind rows")
    tot = sum(p[3] for p in pts)

    def cf(s):
        return sum(min(v * s, 1.0) * w for _, _, v, w in pts) / tot

    base = cf(1.0)
    lo, hi = 1.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cf(mid) < AM_TARGET else (lo, mid)
    s = (lo + hi) / 2
    edits = {}
    for k, f in r.items():
        if k[0] == "Armenia" and k[1] == "OnshoreWind":
            edits[k] = {t: fmt6(min(float(f[h.index(t)]) * s, 1.0)) for t in tcols}
    data = edit_lines(raw, 4, edits)
    # recompute on the written values
    h2, r2 = rows_of(data, 4)
    new = sum(float(r2[k][h2.index(t)]) * w for k, t, _, w in pts) / tot
    capped = sum(w for k, t, _, w in pts if float(r2[k][h2.index(t)]) >= 1.0) / tot
    return {VRE_AM: data}, (base, s, new, capped)


def build():
    import pandas as pd
    fa = pd.read_csv(DATA / "scenarios_v66f.csv", index_col=0, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    fb = pd.read_csv(DATA / "scenarios_v66f_b.csv", index_col=0, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rows = list(fb.index)
    if [r for r in fa.index if r not in rows] or [r for r in rows if r not in fa.index] != ["pEvolutionAvailability"]:
        stop("row sets of the two scenario files changed")
    fa = fa.reindex(rows, fill_value="")
    cols = {c: fa[c] for c in fa.columns}
    cols.update({c: fb[c] for c in fb.columns})
    out, parents, changed, files, notes = {}, {}, {}, {}, []

    def add(name, parent, change):
        if name in out or name in cols:
            stop("column %s exists already" % name)
        c = cols[parent].copy()
        for row, val in change.items():
            if row not in c.index:
                stop("row %s missing" % row)
            c[row] = val
        out[name], parents[name], changed[name] = c, parent, set(change)

    fl, ed = teias_sinop()
    files.update(fl)
    notes.append("TEIASN: Status 3 to 2 on %s" % ", ".join(k[0] for k in sorted(ed)))
    for parent, name in TEIAS_COLS.items():
        if cols[parent]["pGenDataInput"] != TEIAS_GEN:
            stop("%s does not read %s" % (parent, TEIAS_GEN))
        add(name, parent, {"pGenDataInput": TEIAS_SINOP})

    fl, ed = cau_high()
    files.update(fl)
    notes.append("CauREHigh: BuildLimitperYear 500 on %s" % ", ".join(k[0] for k in sorted(ed)))
    for case in CAU_CASES:
        parent = "Int_%s_v66f" % case
        if cols[parent]["pGenDataInput"] != GEN:
            stop("%s does not read %s" % (parent, GEN))
        add("Int_%s_CauREHigh_v66f" % case, parent, {"pGenDataInput": CAU_GEN})

    fl, yrs = onland_exit()
    files.update(fl)
    notes.append("OnlandExit: Thrace and Bulgaria +%d MW each way, years %s to %s" % (EXIT_MW, yrs[0], yrs[1]))
    if cols["Int_Base_v66f"]["pTransferLimit"] != BASE_TL:
        stop("Int_Base_v66f does not read %s" % BASE_TL)
    add("Int_OnlandExit_v66f", "Int_Base_v66f", {"pTransferLimit": EXIT_TL})

    fl, names, report = tr_limits(cols)
    files.update(fl)
    notes += report
    for case, (parent_file, new) in names.items():
        nt = cols["Int_%s_v66f" % case]["pNewTransmission"]
        if nt not in NEWTRANS:
            stop("Int_%s_v66f reads %s" % (case, nt))
        add("Int_%s_TRLim_v66f" % case, "Int_%s_v66f" % case, {"pTransferLimit": new, "pNewTransmission": NEWTRANS[nt]})

    fl, (base, s, new, capped) = am_wind()
    files.update(fl)
    notes.append("AMWind30: capacity factor %.3f to %.3f (scale %.3f, %.1f %% of hours capped at 1)" % (
        base, new, s, 100 * capped))
    for case in AM_CASES:
        parent = "Int_%s_v66f" % case
        if cols[parent]["pVREProfile"] != VRE:
            stop("%s does not read %s" % (parent, VRE))
        add("Int_%s_AMWind30_v66f" % case, parent, {"pVREProfile": VRE_AM})

    for case in Y2_CASES:
        add("Int_%s_2y_v66f" % case, "Int_%s_v66f" % case, {"y": Y2})

    # MB, 26 December: the two year runs in a file of their own (run one at a time); the 18 others in two lots of 9,
    # Türkiye first (TEIAS with Sinop, internal limits), then the Caucasus and Thrace (ceilings, exit, Armenian wind)
    order = ([TEIAS_COLS[p] for p in TEIAS_COLS] + ["Int_%s_TRLim_v66f" % c for c in TRLIM_CASES]
             + ["Int_%s_CauREHigh_v66f" % c for c in CAU_CASES] + ["Int_OnlandExit_v66f"]
             + ["Int_%s_AMWind30_v66f" % c for c in AM_CASES])
    order2 = ["Int_%s_2y_v66f" % c for c in Y2_CASES]
    if sorted(order + order2) != sorted(out):
        stop("column order does not hold every column once")
    tables = {}
    for fname, names in ((OUT, order), (OUT2, order2)):
        sc = pd.DataFrame({n: out[n] for n in names}, index=rows)
        sc.index.name = fb.index.name
        for name in sc.columns:  # every column against its parent, row by row
            diff = {r for r in rows if sc.at[r, name] != cols[parents[name]][r]}
            if diff != changed[name]:
                stop("%s differs from %s on %s, expected %s" % (name, parents[name], sorted(diff),
                                                                sorted(changed[name])))
        files[fname] = sc.to_csv(lineterminator="\n").encode("utf-8")
        missing = sorted({v for c in sc.columns for v in sc[c] if v.endswith(".csv") and not (DATA / v).exists()
                          and v not in files})
        if missing:
            stop("files named but missing: %s" % missing)
        tables[fname] = sc
    return files, tables, parents, notes


PLAN = {}   # new file -> (parent file, key columns), filled for the Turkish limit files by tr_limits


def check_files(files):
    """Each new file against its parent: only the intended cells, rows or keys differ."""
    plan = {TEIAS_SINOP: (TEIAS_GEN, 1), CAU_GEN: (GEN, 1), EXIT_TL: (BASE_TL, 3), VRE_AM: (VRE, 4)}
    for parent, new in NEWTRANS.items():
        plan[new] = (parent, 2)
    plan.update(PLAN)
    if set(plan) != set(files) - {OUT, OUT2}:
        stop("files without a parent check: %s" % sorted(set(files) - {OUT, OUT2} - set(plan)))
    out = []
    for new, (parent, nkey) in plan.items():
        cells, rem, add = cell_diff((DATA / parent).read_bytes(), files[new], nkey)
        keys = sorted({k for (k, _) in cells})
        out.append("%s: %d cells on %d rows changed, %d rows dropped, %d added (parent %s)" % (
            new, len(cells), len(keys), len(rem), len(add), parent))
    return out


def check_years(sc):
    """Two year columns: every file with year columns must cover the years of y_2y.csv."""
    years = [y for y in (DATA / Y2).read_text(encoding="utf-8-sig").split()[1:]]
    out = []
    for name in [c for c in sc.columns if c.endswith("_2y_v66f")]:
        for row in sc.index:
            v = sc.at[row, name]
            if not v.endswith(".csv") or v == Y2:
                continue
            with open(DATA / v, encoding="utf-8-sig", newline="") as fh:
                head = next(csv.reader(fh))
            ycols = [h for h in head if h.isdigit() and len(h) == 4]
            if len(ycols) >= 3:
                miss = [y for y in years if y not in ycols]
                if miss:
                    out.append("%s %s (%s): no column for %s" % (name, row, v, miss))
    return out or ["two year columns: every file with year columns covers %s" % ", ".join(years)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=str(STAGE))
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    files, tables, parents, notes = build()
    for line in notes + check_files(files) + check_years(tables[OUT2]):
        print(line)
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
    for fname, sc in tables.items():
        for name in sc.columns:
            print("  %-30s from %s" % (name, parents[name]))
        print("%s: %d columns (%s)" % (fname, len(sc.columns), "installed" if a.install else "staged"))


if __name__ == "__main__":
    main()
