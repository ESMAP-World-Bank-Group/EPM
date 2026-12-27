"""TEIAS15R (MB's go of 27 December 2026, relayed by the session "Quiz Black Sea"): the TR Plan with the plan's
interconnection, under the rule "the plan's interconnection holds for the case with the CEC".

Int_Onland2R_TEIAS15_v66f and Int_Onland2R_TEIAS15N_v66f stay as run: their border files trace a straight line on the
Turkish borders outside the corridor, plus the corridor from 2031 and 2032. The two Base columns are rebuilt by taking
the corridor out of the Onland2R TEIAS15 files:

  pTransferLimit: the Onland2R TEIAS15 file minus the corridor increments of the central files (central Onland2R minus
      central Base), cell by cell, on the rows and in the order of the Base TEIAS15 file. On the Turkish borders this
      gives Bulgaria and Trakia -2,000 MW, Georgia and EastAna -2,000, Nakhchivan and EastAna -1,000, each way; the
      trunk and the Nakhchivan link fall to zero and stay out, as in Base TEIAS15. Every other row gives back the Base
      TEIAS15 row exactly (checked), so only the Turkish border lines are rewritten; the others keep their bytes.
  pExtTransferLimit: the Onland2R TEIAS15 file itself, since the corridor does not touch the external borders (both
      centrals read the same file). Greece keeps its Onland2R TEIAS15 value.

The Base and Onland2R TEIAS15 columns then differ exactly as the central Base and Onland2R columns do, file by file and
cell by cell, so the CEC is a pure addition again. New names, because the launcher skips names already run:
  Int_Base_TEIAS15R_v66f   replaces Int_Base_TEIAS15_v66f  (teias fleet)
  Int_Base_TEIAS15NR_v66f  replaces Int_Base_TEIAS15N_v66f (teias_sinop fleet, Sinop imposed)
written to scenarios_v66f_teias15r.csv. New files only. Writes into the staging folder by default; --install writes
into epm/input/data_blacksea and refuses to change a file that exists with another content.

    python tools/build_v66f_teias15r.py [--stage <dir>] [--install]
"""
import argparse
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "epm" / "input" / "data_blacksea"
STAGE = HERE.parent.parent / "Data" / "v66f_build" / "staging_teias15r"
OUT = "scenarios_v66f_teias15r.csv"
BOM = b"\xef\xbb\xbf"

TL_BASE_C = "trade/pTransferLimit_robg_base_hvdc_v66.csv"
TL_ONL_C = "trade/pTransferLimit_robg_onland2r_hvdc_v63.csv"
TL_BASE_T15 = "teias/pTransferLimit_robg_base_teias15_hvdc_v66.csv"
TL_ONL_T15 = "teias/pTransferLimit_robg_onland2r_teias15_hvdc_v66.csv"
TL_NEW = "teias/pTransferLimit_robg_base_teias15r_hvdc_v66.csv"
EXT_C = "trade/pExtTransferLimit_robg_v63.csv"
EXT_BASE_T15 = "teias/pExtTransferLimit_robg_base_teias15_v66.csv"
EXT_ONL_T15 = "teias/pExtTransferLimit_robg_onland2r_teias15_v66.csv"

COLS = {"Int_Base_TEIAS15R_v66f": ("Int_Base_TEIAS15_v66f", "scenarios_v66f_b.csv", "Int_Onland2R_TEIAS15_v66f"),
        "Int_Base_TEIAS15NR_v66f": ("Int_Base_TEIAS15N_v66f", "scenarios_v66f_c.csv", "Int_Onland2R_TEIAS15N_v66f")}
TURKEY = {"Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"}
BORDERS = {("Bulgaria", "Trakia"), ("Trakia", "Bulgaria"), ("Georgia", "EastAna"), ("EastAna", "Georgia"),
           ("Nakhchivan", "EastAna"), ("EastAna", "Nakhchivan")}
INCREMENT = {"Bulgaria": 2000.0, "Georgia": 2000.0, "Nakhchivan": 1000.0}


def stop(msg):
    sys.exit("build_v66f_teias15r: %s; nothing written" % msg)


def parse(raw):
    bom = raw.startswith(BOM)
    txt = (raw[len(BOM):] if bom else raw).decode("utf-8")
    term = "\r\n" if "\r\n" in txt else "\n"
    return bom, term, txt.split(term)


def table(raw, nkey):
    bom, term, lines = parse(raw)
    header = next(csv.reader([lines[0]]))
    rows, order = {}, []
    for ln in lines[1:]:
        if ln:
            f = next(csv.reader([ln]))
            rows[tuple(f[:nkey])] = f
            order.append(tuple(f[:nkey]))
    return header, rows, order


def num(s):
    return float(s) if s.strip() != "" else 0.0


def fmt1(v):
    return "%.1f" % v


def read(name):
    return (DATA / name).read_bytes()


def scenario(fname):
    with open(DATA / fname, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    head = rows[0]
    return head, {head[j]: {r[0]: (r[j] if j < len(r) else "") for r in rows[1:]} for j in range(1, len(head))}, \
        [r[0] for r in rows[1:]]


def build_tl(notes):
    """The new Base transfer limit file, edited line by line from the Base TEIAS15 file."""
    raws = {n: read(n) for n in (TL_BASE_C, TL_ONL_C, TL_BASE_T15, TL_ONL_T15)}
    tabs = {n: table(r, 3) for n, r in raws.items()}
    hdr = tabs[TL_BASE_T15][0]
    if any(t[0] != hdr for t in tabs.values()):
        stop("transfer limit headers differ")
    years = hdr[3:]
    bc, oc, bt, ot = (tabs[n][1] for n in (TL_BASE_C, TL_ONL_C, TL_BASE_T15, TL_ONL_T15))
    zero = [""] * len(years)

    def vals(t, k):
        return [num(x) for x in t.get(k, ["", "", ""] + zero)[3:]]

    keys = list(tabs[TL_BASE_T15][2]) + [k for t in (ot, oc, bc) for k in t if k not in bt]
    keys = list(dict.fromkeys(keys))
    new, edited, start = {}, set(), {}
    for k in keys:
        inc = [o - b for o, b in zip(vals(oc, k), vals(bc, k))]
        v = [x - i for x, i in zip(vals(ot, k), inc)]
        if any(abs(x) > 1e-6 for x in inc) and (k[0], k[1]) in BORDERS:
            yr = next(y for y, i in zip(years, inc) if abs(i) > 1e-6)
            amount = {round(i, 6) for i in inc if abs(i) > 1e-6}
            side = k[0] if k[0] not in TURKEY else k[1]
            if amount != {INCREMENT[side]}:
                stop("corridor increment on %s is %s, expected %s" % (k, amount, INCREMENT[side]))
            start[(k[0], k[1])] = yr
        if k not in bt:
            if any(abs(x) > 1e-6 for x in v):
                stop("row %s is not in the Base TEIAS15 file but gives %s" % (k, v[:12]))
            continue
        if any(x < -1e-6 for x in v):
            stop("negative limit on %s" % (k,))
        if [round(x, 6) for x in v] != [round(x, 6) for x in vals(bt, k)]:
            if (k[0], k[1]) not in BORDERS:
                stop("row %s outside the Turkish borders would change" % (k,))
            edited.add(k)
        new[k] = v
    if {(k[0], k[1]) for k in edited} != BORDERS:
        stop("edited pairs %s, expected the six Turkish border pairs" % sorted({(k[0], k[1]) for k in edited}))
    notes.append("corridor increments start: %s" % ", ".join("%s>%s %s" % (a, b, y) for (a, b), y in sorted(start.items())))

    # write: Base TEIAS15 lines, the border lines rewritten with the new values, other lines untouched
    bom, term, lines = parse(raws[TL_BASE_T15])
    out, tail = [lines[0]], []
    if lines and lines[-1] == "":
        tail, lines = [""], lines[:-1]
    for ln in lines[1:]:
        if not ln:
            out.append(ln)
            continue
        f = next(csv.reader([ln]))
        k = tuple(f[:3])
        if k in edited:
            old = f[3:]
            f = f[:3] + [o if abs(num(o) - x) < 1e-6 else fmt1(x) for o, x in zip(old, new[k])]
            s = io.StringIO()
            csv.writer(s, lineterminator="").writerow(f)
            ln = s.getvalue()
        out.append(ln)
    data = term.join(out + tail).encode("utf-8")
    data = (BOM + data) if bom else data

    # checks on the written bytes
    nh, nr, no = table(data, 3)
    if nh != hdr or no != tabs[TL_BASE_T15][2]:
        stop("new file: header or row order differs from Base TEIAS15")
    ln_new = parse(data)[2]
    ln_bt = parse(raws[TL_BASE_T15])[2]
    changed_lines = [i for i, (a, b) in enumerate(zip(ln_new, ln_bt)) if a != b]
    if len(ln_new) != len(ln_bt) or len(changed_lines) != len(edited):
        stop("new file: %d lines changed, expected %d" % (len(changed_lines), len(edited)))
    for k in set(nr) | set(ot) | set(oc) | set(bc):  # pure addition: Onland2R T15 - new = central Onland2R - central Base
        d1 = [o - n for o, n in zip(vals(ot, k), vals(nr, k))]
        d2 = [o - b for o, b in zip(vals(oc, k), vals(bc, k))]
        if any(abs(a - b) > 0.05 for a, b in zip(d1, d2)):
            stop("pure addition fails on %s" % (k,))
    i40 = years.index("2040")
    got = {}
    for side in ("Bulgaria", "Georgia", "Nakhchivan"):
        tr = "Trakia" if side == "Bulgaria" else "EastAna"
        got[side] = {q: num(nr[(side, tr, q)][3 + i40]) for q in ("Q1", "Q2", "Q3", "Q4")}
        want = num(ot[(side, tr, "Q1")][3 + i40]) - INCREMENT[side]
        if len(set(got[side].values())) != 1 or abs(got[side]["Q1"] - want) > 0.05:
            stop("2040 %s toward Türkiye is %s, expected %.1f" % (side, got[side], want))
    notes.append("2040 toward Türkiye (MW): " + ", ".join("%s %.1f" % (s, got[s]["Q1"]) for s in got))
    notes.append("%s: %d lines of %d rewritten (the six border pairs, four quarters), the rest byte for byte as %s"
                 % (TL_NEW, len(edited), len(no), TL_BASE_T15))
    return data


def check_ext(notes):
    """The external file of Onland2R TEIAS15 against Base TEIAS15: only Greece differs; values in 2040."""
    hb, rb, ob = table(read(EXT_BASE_T15), 4)
    ho, ro, oo = table(read(EXT_ONL_T15), 4)
    if hb != ho or set(rb) != set(ro):
        stop("external files: headers or keys differ")
    diff = sorted({(k[0], k[1]) for k in rb if rb[k] != ro[k]})
    if diff != [("Trakia", "Greece")]:
        stop("external files differ on %s, expected Trakia to Greece only" % diff)
    yi = [i for i, h in enumerate(ho) if h == "2040"][0]
    imp = {num(ro[k][yi]) for k in ro if k[:2] == ("Trakia", "Greece") and k[3] == "Import"}
    exp = {num(ro[k][yi]) for k in ro if k[:2] == ("Trakia", "Greece") and k[3] == "Export"}
    if len(imp) != 1 or len(exp) != 1:
        stop("Greece 2040 values differ between quarters")
    notes.append("%s reused for the Base columns: differs from %s on Trakia to Greece only (2040: %.1f in, %.1f out)"
                 % (EXT_ONL_T15, EXT_BASE_T15, imp.pop(), exp.pop()))


def build():
    notes = []
    files = {TL_NEW: build_tl(notes)}
    check_ext(notes)
    hc, cen, oc = scenario("scenarios_v66f.csv")
    base_c, onl_c = cen["Int_Base_v66f"], cen["Int_Onland2R_v66f"]
    if base_c["pTransferLimit"] != TL_BASE_C or onl_c["pTransferLimit"] != TL_ONL_C or \
            base_c["pExtTransferLimit"] != EXT_C or onl_c["pExtTransferLimit"] != EXT_C:
        stop("central columns read other border files than expected")
    central_diff = sorted(r for r in set(base_c) | set(onl_c) if base_c.get(r, "") != onl_c.get(r, ""))
    out, order, head0 = {}, None, None
    for name, (parent, fname, onl) in COLS.items():
        head, sc, rows = scenario(fname)
        if name in sc:
            stop("column %s exists already in %s" % (name, fname))
        if order is None:
            order, head0 = rows, head[0]
        elif rows != order:
            stop("row order differs between the parent files")
        p, o = sc[parent], sc[onl]
        if p["pTransferLimit"] != TL_BASE_T15 or p["pExtTransferLimit"] != EXT_BASE_T15 or \
                o["pTransferLimit"] != TL_ONL_T15 or o["pExtTransferLimit"] != EXT_ONL_T15:
            stop("%s or %s read other border files than expected" % (parent, onl))
        c = dict(p)
        c["pTransferLimit"], c["pExtTransferLimit"] = TL_NEW, EXT_ONL_T15
        d_parent = sorted(r for r in rows if c.get(r, "") != p.get(r, ""))
        if d_parent != ["pExtTransferLimit", "pTransferLimit"]:
            stop("%s differs from %s on %s" % (name, parent, d_parent))
        d_onl = sorted(r for r in rows if c.get(r, "") != o.get(r, ""))
        if d_onl != central_diff:
            stop("%s differs from %s on %s, the centrals on %s" % (name, onl, d_onl, central_diff))
        notes.append("%s = %s with pTransferLimit and pExtTransferLimit changed; against %s it differs on %s, "
                     "as the central Base and Onland2R do" % (name, parent, onl, ", ".join(d_onl)))
        out[name] = c
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow([head0] + list(out))
    for r in order:
        w.writerow([r] + [out[n].get(r, "") for n in out])
    files[OUT] = s.getvalue().encode("utf-8")
    named = {v for c in out.values() for v in c.values() if v.endswith(".csv")}
    missing = sorted(v for v in named if not (DATA / v).exists() and v not in files)
    if missing:
        stop("files named but missing: %s" % missing)
    return files, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=str(STAGE))
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    files, notes = build()
    for line in notes:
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
    print("%s: %d columns (%s)" % (OUT, len(COLS), "installed" if a.install else "staged"))


if __name__ == "__main__":
    main()
