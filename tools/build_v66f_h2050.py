# -*- coding: utf-8 -*-
"""Horizon 2050: the v6.6 final configuration run to 2050 (model years 2025, 2030, 2032, 2036, 2040, 2045, 2050).
16 runs (MB's choice of 27 December 2026, option 2): on the current central, Base, BSSC, GECO, Onland2R, ArTur and
TCasp without and with the real CBAM levy (12); on the proposed Turkish internal limits (TRLimD, MB's alternative
central of 27 December 2026), Base, BSSC, GECO and Onland2R (4, the only cases that exist with those limits).
Specification of session A (27 December 2026, 12:08), taken over by session D at MB's ask; MB's choices of
27 December 2026: thermal and hydro
units that would close between 2041 and 2050 stay to 2060 (her rule of 5 September 2026 extended past 2040),
wind and solar keep their technical life, Kozloduy 5 keeps its published date (2047); 20 GW more room for
Turkish solar candidates, at the same yearly pace.

Every input series of the central columns already runs to 2053 (demand, fuel prices, border prices, transfer
limits, losses, capex paths, trade shares, CBAM levies); the fuel caps stop in 2040 and are carried on here.

New files only, in the data folder (an existing file is never overwritten):
  y_s7.csv                                   model years, y_s5.csv plus 2045 and 2050
  constraint/pMaxFuellimit_robg_h2050.csv    constraint/pMaxFuellimit_robg.csv plus columns 2041 to 2053 carrying
                                             each row's 2040 value (the Georgian gas cap of 28 goes on; the
                                             Bulgarian coal rows stay empty, coal exits in 2038)
  supply/pGenDataInput_v66_h2050.csv         supply/pGenDataInput_v66.csv with
                                             (a) RetrYr 2060 (and Life 2060 - StYr where Life is filled) on every
                                                 Status 1 or 2 row closing in 2041 to 2050 that is not wind, solar
                                                 or storage, except Bulgaria_Kozloduy_5;
                                             (b) Capacity of the nine Turkish *_PV_Cand2025 rows raised so that
                                                 their total grows by 20,000 MW, in proportion to each zone's room
                                                 (BuildLimitperYear unchanged)
  scenarios_v66f_h2050.csv                   16 columns, in this order: Int_<case>_H2050_v66f (6, from the central
                                             columns of scenarios_v66f.csv), Int_<case>_TRLimD2050_v66f (4, from
                                             scenarios_v66f_trlimd.csv), Int_<case>_H2050CBAM_v66f (6, from
                                             scenarios_v66f_cbam.csv); in each, y, pMaxFuellimit and pGenDataInput
                                             are set to the three files above and nothing else changes
Every new file is checked against its parent cell by cell, every new column against its parent row by row. A file
that already exists is left alone when its content is the one this script would write, and refused otherwise.

    python -I -X utf8 tools/build_v66f_h2050.py [--data <data folder>] [--dry]
"""
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "epm" / "input" / "data_blacksea"
if "--data" in sys.argv:
    DATA = Path(sys.argv[sys.argv.index("--data") + 1])
DRY = "--dry" in sys.argv
CASES = ["Base", "BSSC", "GECO", "Onland2R", "ArTur", "TCasp"]
CASES_TRLIMD = ["Base", "BSSC", "GECO", "Onland2R"]
PARENT = {"y": "y_s5.csv", "pMaxFuellimit": "constraint/pMaxFuellimit_robg.csv",
          "pGenDataInput": "supply/pGenDataInput_v66.csv"}
NEW = {"y": "y_s7.csv", "pMaxFuellimit": "constraint/pMaxFuellimit_robg_h2050.csv",
       "pGenDataInput": "supply/pGenDataInput_v66_h2050.csv"}
VRE_OR_STORAGE = {"PV", "PVwSTO", "OnshoreWind", "OffshoreWind", "Storage"}
KEEP_DATE = {"Bulgaria_Kozloduy_5"}
TR_ZONES = {"Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"}
SOLAR_EXTRA_MW = 20000.0


def read_text(p):
    raw = p.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    return text, bom, ("\r\n" if "\r\n" in text else "\n")


def parse(text):
    return list(csv.reader(io.StringIO(text, newline="")))


def serialize(rows, eol):
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator=eol).writerows(rows)
    return buf.getvalue()


def write_new(rel, rows, bom, eol):
    p = DATA / rel
    data = (b"\xef\xbb\xbf" if bom else b"") + serialize(rows, eol).encode("utf-8")
    if p.exists():
        if p.read_bytes() == data:
            print("  unchanged %s (already there, same content)" % rel)
            return
        raise SystemExit("refused: %s exists with another content" % p)
    if DRY:
        print("  [dry] would write %s (%d rows)" % (rel, len(rows)))
        return
    p.write_bytes(data)
    print("  written %s (%d rows)" % (rel, len(rows)))


def load_columns(path, names):
    rows = parse(read_text(path)[0])
    head = rows[0]
    out = {}
    for n in names:
        j = head.index(n)
        out[n] = {r[0]: (r[j] if j < len(r) else "") for r in rows[1:]}
    return out, [r[0] for r in rows[1:]]


# ---- parent columns -----------------------------------------------------------------------------------------------
FAMILIES = [  # (new column pattern, parent file, parent column pattern, cases)
    ("Int_%s_H2050_v66f", "scenarios_v66f.csv", "Int_%s_v66f", CASES),
    ("Int_%s_TRLimD2050_v66f", "scenarios_v66f_trlimd.csv", "Int_%s_TRLimD_v66f", CASES_TRLIMD),
    ("Int_%s_H2050CBAM_v66f", "scenarios_v66f_cbam.csv", "Int_%s_CBAM_v66f", CASES),
]
par, orders = {}, {}
for new_pat, fname, par_pat, cases in FAMILIES:
    cols_, orders[fname] = load_columns(DATA / fname, [par_pat % c for c in cases])
    for c in cases:
        par[new_pat % c] = cols_[par_pat % c]
order = list(orders["scenarios_v66f_cbam.csv"])
for fname, o in orders.items():  # union of the rows, CBAM file order first; a row a parent lacks is empty there
    for k in o:
        if k not in order:
            print("row %s of %s added (empty in the columns whose parent has no such row)" % (k, fname))
            order.append(k)
for col in par.values():
    for k, f in PARENT.items():
        if col.get(k, "") != f:
            raise SystemExit("a parent column does not use %s for %s (%s)" % (f, k, col.get(k)))

# ---- y_s7.csv ------------------------------------------------------------------------------------------------------
yt, ybom, yeol = read_text(DATA / PARENT["y"])
yrows = parse(yt)
assert [r[0] for r in yrows] == ["y", "2025", "2030", "2032", "2036", "2040"], yrows
write_new(NEW["y"], yrows + [["2045"], ["2050"]], ybom, yeol)

# ---- fuel caps --------------------------------------------------------------------------------------------------
ft, fbom, feol = read_text(DATA / PARENT["pMaxFuellimit"])
frows = parse(ft)
fh = frows[0]
assert fh[-1] == "2040", fh
j40 = fh.index("2040")
extra = [str(y) for y in range(2041, 2054)]
fnew = [fh + extra] + [r + [r[j40]] * len(extra) for r in frows[1:]]
for r0, r1 in zip(frows, fnew):
    assert r1[:len(r0)] == r0
print("fuel caps carried 2041-2053:", {r[0] + " " + r[1]: (r[j40] or "empty") for r in frows[1:]})
write_new(NEW["pMaxFuellimit"], fnew, fbom, feol)

# ---- generator file -------------------------------------------------------------------------------------------------
gt, gbom, geol = read_text(DATA / PARENT["pGenDataInput"])
grows = parse(gt)
if serialize(grows, geol) != gt:
    raise SystemExit("round trip of the generator file is not byte exact: stop")
gh = grows[0]
I = {k: gh.index(k) for k in ("g", "z", "tech", "Status", "StYr", "RetrYr", "Life", "Capacity", "BuildLimitperYear")}
gnew = [list(r) for r in grows]
kept = defaultdict(float)
kept_rows = []
vre_closing = defaultdict(float)
for r in gnew[1:]:
    try:
        st = int(float(r[I["Status"]] or 0))
        ry = int(float(r[I["RetrYr"]] or 0))
    except ValueError:
        continue
    if st in (1, 2) and 2041 <= ry <= 2050:
        if r[I["tech"]] in VRE_OR_STORAGE:
            vre_closing[(r[I["z"]], r[I["tech"]])] += float(r[I["Capacity"]] or 0)
            continue
        if r[I["g"]] in KEEP_DATE:
            continue
        r[I["RetrYr"]] = "2060"
        if r[I["Life"]].strip():
            r[I["Life"]] = str(2060 - int(float(r[I["StYr"]])))
        kept[(r[I["z"]], r[I["tech"]])] += float(r[I["Capacity"]] or 0)
        kept_rows.append(r[I["g"]])
pv = [r for r in gnew[1:] if r[I["z"]] in TR_ZONES and r[I["tech"]] == "PV" and r[I["g"]].endswith("_PV_Cand2025")
      and r[I["Status"]].strip() in ("3", "3.0")]
assert len(pv) == 9, [r[I["g"]] for r in pv]
room0 = sum(float(r[I["Capacity"]]) for r in pv)
factor = (room0 + SOLAR_EXTRA_MW) / room0
pv_report = []
for r in pv:
    old = float(r[I["Capacity"]])
    new = round(old * factor, 1)
    r[I["Capacity"]] = ("%.1f" % new).rstrip("0").rstrip(".")
    pv_report.append((r[I["z"]], old, new, r[I["BuildLimitperYear"]]))
room1 = sum(x[2] for x in pv_report)
# cell by cell check against the parent
changed = defaultdict(set)
for i, (a, b) in enumerate(zip(grows, gnew)):
    for jj, (x, y) in enumerate(zip(a, b)):
        if x != y:
            changed[gh[jj]].add(b[I["g"]])
assert set(changed) <= {"RetrYr", "Life", "Capacity"}, changed
assert changed["RetrYr"] == set(kept_rows) and changed["Capacity"] == {r[I["g"]] for r in pv}
print("closures 2041-2050 moved to 2060 (MW):", {"%s %s" % k: round(v) for k, v in sorted(kept.items())},
      "| total %.0f MW, %d rows" % (sum(kept.values()), len(kept_rows)))
print("kept at their date: Bulgaria_Kozloduy_5 (2047); wind, solar and storage closing 2041-2050 (MW):",
      {"%s %s" % k: round(v) for k, v in sorted(vre_closing.items())})
print("Turkish solar room: %.0f -> %.1f MW (factor %.4f); by zone (old, new, MW/yr):" % (room0, room1, factor))
for z, o, n, bl in pv_report:
    print("   %-12s %8.0f %9.1f  %s" % (z, o, n, bl))
write_new(NEW["pGenDataInput"], gnew, gbom, geol)

# ---- scenario file --------------------------------------------------------------------------------------------------
cols = {}
for new_pat, fname, par_pat, cases in FAMILIES:
    for c in cases:
        cols[new_pat % c] = dict(par[new_pat % c])
for name, col in cols.items():
    for k, f in NEW.items():
        col[k] = f
srows = [["paramNames"] + list(cols)] + [[k] + [cols[n].get(k, "") for n in cols] for k in order]
for name in cols:  # row by row against the parent column
    diff = {k for k in order if cols[name].get(k, "") != par[name].get(k, "")}
    assert diff == set(NEW), (name, diff)
assert len(cols) == 16, len(cols)
st_, sbom, seol = read_text(DATA / "scenarios_v66f_cbam.csv")
write_new("scenarios_v66f_h2050.csv", srows, sbom, seol)
print("columns:", ", ".join(cols))
