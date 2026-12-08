"""
v6.4 Dobrogea sensitivity of 2026-12-08: Romania in two zones, Dobrogea (section S6 of the Romanian transmission grid:
Constanta, Tulcea, Galati, Braila, Calarasi, Ialomita) and the rest, with the exit of the section limited. Six Int
columns in scenarios_v64_dobrogea.csv: Base, BSSC and GECO, each with the exit of today (3,200 MW) and with the
planned reinforcements of the Transelectrica development plan (4,700 MW).

    python tools/build_v64_dobrogea.py            write the files, then check them
    python tools/build_v64_dobrogea.py --check    check only

The rules of the v6.1 port (pre-analysis/pipelines/build_sens_v6.py, DobrogeaConstraint), on the v6.4 files:
  zcmap              Dobrogea joins the zone list, country Romania.
  pGenDataInput      the five Cernavoda rows, the 21 named wind farms of the section (3,055 MW; v6.3 dropped the
                     duplicate Crucea North of the v6.1 list) and the two offshore wind candidates move to Dobrogea.
                     Every other Romanian unit (generic candidates, solar, thermal, hydro, storage) stays in the rest.
  pDemandForecast    12 percent of the Romanian energy and peak in Dobrogea (population of the section, kept to two
                     decimals), the rest keeps the complement.
  pDemandProfile     the Romanian rows copied for Dobrogea. pVREProfile and the three default tables: the existing
                     v6.1 two zone files, which the same rule rebuilds byte for byte (checked).
  pTransferLimit     the BSSC and GEC cables land in Dobrogea; one link joins Dobrogea to the rest, the same limit
                     in both directions, every quarter and every year: 3,200 MW (Dobrogea32) or 4,700 MW
                     (Dobrogea47). The links with Bulgaria, Hungary and the external zones stay on the rest.
                     GECO only: the leg to Hungary of the GEC (the part of the GECO Romania to Hungary limits above the
                     Base limits) leaves from Dobrogea, where the cable lands, so it does not pass through the exit;
                     Romania to Hungary keeps the Base limits.
  pLossFactorInternal  the cable rows move with the cables; the exit link has a loss of 2 percent; the leg from
                     Dobrogea keeps the loss of the Romania to Hungary rows.
Each column is its v6.4 parent (Int_Base, Int_BSSC, Int_GECO of scenarios_v64.csv) with these files swapped, so it
keeps the Turkish zonal demand. A Dobrogea column is read against the Dobrogea Base of the same exit: the gain of a
project under the constraint is Base_DobrogeaNN minus Project_DobrogeaNN.
No existing file is changed: every file is created, and the script stops if one already exists. A file that the rule
rebuilds byte for byte is reused, not written again.
"""
import argparse
import csv
import io
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v63 as V  # noqa: E402

DATA = V.DATA
SCEN_IN = "scenarios_v64.csv"
SCEN_OUT = "scenarios_v64_dobrogea.csv"
TAG = "_v64_5y"
ZONE, HOST = "Dobrogea", "Romania"
LANDINGS = ("Georgia", "GEC_GE")
LEG_TO = "Hungary"
EXITS = {"Dobrogea32": 3200.0, "Dobrogea47": 4700.0}
EXIT_LOSS = "0.02"
LOAD_SHARE, CENT = Decimal("0.12"), Decimal("0.01")
NUCLEAR = "Cernavoda"
WIND = ("Fântânele", "Cogealac", "Deleni", "Eolica Sǎcele", "Eolica Casimcea", "Văcăreni", "Verbund Casimcea", "Pechea",
        "Sabloal Valea Dacilor", "EDP Cernavodă", "Eolica Beidaud", "Eolica Baia", "Eolica Sarichioi", "Valea Nucarilor",
        "Salbatica", "EDP Pestera", "Agighiol", "Facaeni", "Crucea Nord", "Gemenele Wind Farm", "Pantelimon")
WIND_MW = 3055.0
UNITS = (5, 21, 2)  # nuclear rows, wind farms, offshore candidates
CASES = ("Base", "BSSC", "GECO")

# parent file -> two zone file; None = built here under the name given in NEW
NEW = {
    "zcmap_robg_v6.csv": "zcmap_robg_v6_2z.csv",
    "supply/pGenDataInput_v63_s5.csv": "supply/pGenDataInput_v63_s5_2z.csv",
    "load/pDemandForecast_v63_trzonal.csv": "load/pDemandForecast_v63_trzonal_2z.csv",
    "load/pDemandProfile_v63_trzonal.csv": "load/pDemandProfile_v63_trzonal_2z.csv",
    "trade/pLossFactorInternal_robg_hvdc_v6.csv": "trade/pLossFactorInternal_robg_hvdc_v64_2z.csv",
    "trade/pLossFactorInternal_robg_bssc_hvdc_v6.csv": "trade/pLossFactorInternal_robg_bssc_hvdc_v64_2z.csv",
    "trade/pLossFactorInternal_robg_geco_hvdc_v6.csv": "trade/pLossFactorInternal_robg_geco_hvdc_v64_2z.csv",
}
REUSED = {  # parent -> existing two zone file of the v6.1 port, rebuilt byte for byte by the rule (checked)
    "zcmap_robg_geco_v6.csv": "zcmap_robg_geco_v6_2z.csv",
    "supply/pVREProfile_v6.csv": "supply/pVREProfile_v6_2z.csv",
    "supply/pGenDataInputDefault_v6.csv": "supply/pGenDataInputDefault_v6_2z.csv",
    "supply/pAvailabilityDefault_v6.csv": "supply/pAvailabilityDefault_v6_2z.csv",
    "supply/pCapexTrajectoriesDefault_v6.csv": "supply/pCapexTrajectoriesDefault_v6_2z.csv",
}
COPIED = {  # zone keyed tables whose Romanian rows are copied for Dobrogea: expected number of rows
    "load/pDemandProfile_v63_trzonal.csv": 28, "supply/pVREProfile_v6.csv": 84,
    "supply/pGenDataInputDefault_v6.csv": 25, "supply/pAvailabilityDefault_v6.csv": 20,
    "supply/pCapexTrajectoriesDefault_v6.csv": 27}
LIMIT = "trade/pTransferLimit_robg_%s_hvdc_v63.csv"
LIMIT_OUT = "trade/pTransferLimit_robg_%s_%s_hvdc_v64.csv"  # case, exit tag (2z32, 2z47)
BASE_LIMIT = LIMIT % "base"


def die(msg):
    sys.exit("STOP: " + msg)


def table(rel):
    """(bom, eol, header text, rows as text, rows as cells, final line end)."""
    ls, bom, eol = V.read(rel)
    head = ls[0].rstrip("\r\n")
    rows = [x.rstrip("\r\n") for x in ls[1:]]
    if '"' in head or any('"' in r for r in rows):
        die("%s: a quoted cell" % rel)
    width = len(head.split(","))
    parts = [r.split(",") for r in rows]
    if any(len(p) != width for p in parts):
        die("%s: a row without the %d cells of the header" % (rel, width))
    return bom, eol, head, rows, parts, ls[-1].endswith("\n")


def payload(bom, eol, head, rows, final):
    return V.encode([eol.join([head] + rows) + (eol if final else "")], bom)


def zcmap(rel):
    bom, eol, head, rows, parts, final = table(rel)
    if head.split(",") != ["z", "c"] or any(ZONE in p for p in parts) or [p for p in parts if HOST in p] != [[HOST, HOST]]:
        die("%s: %s is not one zone and its own country, or %s is already there" % (rel, HOST, ZONE))
    out = []
    for line, p in zip(rows, parts):
        out.append(line)
        if p[0] == HOST:
            out.append("%s,%s" % (ZONE, HOST))
    return payload(bom, eol, head, out, final)


def fleet(rel):
    bom, eol, head, rows, parts, final = table(rel)
    h = head.split(",")
    g, z, tech, status, cap = (h.index(c) for c in ("g", "z", "tech", "Status", "Capacity"))
    if any(p[z] == ZONE for p in parts):
        die("%s: %s is already a zone" % (rel, ZONE))
    host = [p for p in parts if p[z] == HOST]
    nuclear = [p for p in host if p[g].startswith(NUCLEAR)]
    wind = [p for p in host if p[g] in WIND]
    offshore = [p for p in host if p[tech] == "OffshoreWind"]
    if (len(nuclear), len(wind), len(offshore)) != UNITS or sorted(p[g] for p in wind) != sorted(WIND):
        die("%s: %d nuclear rows, %d wind farms of the section, %d offshore units, expected %s"
            % (rel, len(nuclear), len(wind), len(offshore), UNITS))
    if any(p[tech] != "Nuclear" for p in nuclear) or any(p[tech] != "OnshoreWind" for p in wind) or any(
            p[status] != "3" for p in offshore):
        die("%s: a unit of the section has an unexpected technology or status" % rel)
    if abs(sum(float(p[cap]) for p in wind) - WIND_MW) > 0.05:
        die("%s: the wind farms of the section add up to %.1f MW, expected %.1f"
            % (rel, sum(float(p[cap]) for p in wind), WIND_MW))
    moved = {p[g] for p in nuclear + wind + offshore}
    if sum(1 for p in parts if p[g] in moved) != len(moved):
        die("%s: a unit of the section shares its name with another row" % rel)
    out = []
    for line, p in zip(rows, parts):
        if p[z] == HOST and p[g] in moved:
            q = list(p)
            q[z] = ZONE
            out.append(",".join(q))
        else:
            out.append(line)
    return payload(bom, eol, head, out, final)


def demand(rel):
    bom, eol, head, rows, parts, final = table(rel)
    if head.split(",")[:2] != ["z", "type"] or any(p[0] == ZONE for p in parts) or sorted(
            p[1] for p in parts if p[0] == HOST) != ["Energy", "Peak"]:
        die("%s: no Peak and Energy rows for %s, or %s is already there" % (rel, HOST, ZONE))
    out = []
    for line, p in zip(rows, parts):
        if p[0] != HOST:
            out.append(line)
            continue
        if any(c == "" for c in p[2:]):
            die("%s: an empty cell in the %s row of %s" % (rel, p[1], HOST))
        mine = [(Decimal(c) * LOAD_SHARE).quantize(CENT, rounding=ROUND_HALF_EVEN) for c in p[2:]]
        rest = [format(Decimal(c) - m, "f") for c, m in zip(p[2:], mine)]
        out.append(",".join(p[:2] + rest))
        out.append(",".join([ZONE, p[1]] + [format(m, "f") for m in mine]))
    return payload(bom, eol, head, out, final)


def copied(rel):
    bom, eol, head, rows, parts, final = table(rel)
    mine = [k for k, p in enumerate(parts) if p[0] == HOST]
    if head.split(",")[0] not in ("z", "zone") or any(ZONE in p or HOST in p[1:] for p in parts):
        die("%s: the zone is not the first column alone, or %s is already there" % (rel, ZONE))
    if len(mine) != COPIED[rel]:
        die("%s: %d rows of %s, expected %d" % (rel, len(mine), HOST, COPIED[rel]))
    copies = [",".join([ZONE] + parts[k][1:]) for k in mine]
    last = mine[-1] + 1
    return payload(bom, eol, head, rows[:last] + copies + rows[last:], final)


def network(rel, keys, exit_value, leg):
    """rel with the cables moved to Dobrogea, the exit link added and, when leg is a dict, the leg to Hungary split
    off: leg = {(z, z2, q): Base cells of the Romania to Hungary row}."""
    bom, eol, head, rows, parts, final = table(rel)
    h = head.split(",")
    if h[:keys] != ["z", "z2", "q"][:keys] or not all(c.isdigit() for c in h[keys:]) or any(ZONE in p[:2] for p in parts):
        die("%s: unexpected header, or %s is already there" % (rel, ZONE))
    pairs = {(a, b) for far in LANDINGS for a, b in ((far, HOST), (HOST, far))}
    out, landed, split = [], set(), 0
    for line, p in zip(rows, parts):
        k = tuple(p[:keys])
        if (p[0], p[1]) in pairs:
            out.append(",".join([ZONE if c == HOST else c for c in p[:2]] + p[2:]))
            landed.add((p[0], p[1]))
        elif leg is not None and {p[0], p[1]} == {HOST, LEG_TO}:
            if keys == 3:
                base = leg[k]
                inc = [float(a) - float(b) for a, b in zip(p[keys:], base)]
                if any(v < 0 for v in inc) or not any(inc):
                    die("%s %s: GECO minus Base is not a leg (%s)" % (rel, k, inc))
                out.append(",".join(p[:keys] + base))
                out.append(",".join([ZONE if c == HOST else c for c in p[:2]] + p[2:keys]
                                    + ["%.1f" % v for v in inc]))
            else:
                out.append(line)
                out.append(",".join([ZONE if c == HOST else c for c in p[:2]] + p[2:]))
            split += 1
        else:
            out.append(line)
    if landed and {(b, a) for a, b in landed} != landed:
        die("%s: a cable row without its reverse" % rel)
    if leg is not None and split != (8 if keys == 3 else 2):
        die("%s: %d Romania and Hungary rows split, expected %d" % (rel, split, 8 if keys == 3 else 2))
    quarters = list(dict.fromkeys(p[2] for p in parts)) if keys == 3 else [None]
    for a, b in ((ZONE, HOST), (HOST, ZONE)):
        for q in quarters:
            out.append(",".join([a, b] + ([q] if q else []) + [exit_value] * (len(h) - keys)))
    return payload(bom, eol, head, out, final), sorted(landed)


def leg_base():
    bom, eol, head, rows, parts, final = table(BASE_LIMIT)
    return {tuple(p[:3]): p[3:] for p in parts if {p[0], p[1]} == {HOST, LEG_TO}}


def load_scen():
    raw = (DATA / SCEN_IN).read_bytes()
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    head = rows[0]
    cols = {head[j]: {r[0]: r[j] for r in rows[1:]} for j in range(1, len(head))}
    eol = "\r\n" if raw.split(b"\n", 1)[0].endswith(b"\r") else "\n"
    return [r[0] for r in rows[1:]], cols, raw.startswith(b"\xef\xbb\xbf"), eol


def name(case, sens):
    return "Int_%s_%s%s" % (case, sens, TAG)


def products():
    files, reuse = {}, {}
    files[NEW["zcmap_robg_v6.csv"]] = zcmap("zcmap_robg_v6.csv")
    reuse["zcmap_robg_geco_v6.csv"] = zcmap("zcmap_robg_geco_v6.csv")
    files[NEW["supply/pGenDataInput_v63_s5.csv"]] = fleet("supply/pGenDataInput_v63_s5.csv")
    files[NEW["load/pDemandForecast_v63_trzonal.csv"]] = demand("load/pDemandForecast_v63_trzonal.csv")
    for rel in COPIED:
        if rel in NEW:
            files[NEW[rel]] = copied(rel)
        else:
            reuse[rel] = copied(rel)
    legb = leg_base()
    landed = {}
    for case, loss in (("base", "trade/pLossFactorInternal_robg_hvdc_v6.csv"),
                       ("bssc", "trade/pLossFactorInternal_robg_bssc_hvdc_v6.csv"),
                       ("geco", "trade/pLossFactorInternal_robg_geco_hvdc_v6.csv")):
        leg = legb if case == "geco" else None
        for sens, mw in EXITS.items():
            files[LIMIT_OUT % (case, "2z" + sens[-2:])], landed[case] = network(LIMIT % case, 3, "%.1f" % mw, leg)
        files[NEW[loss]], lost = network(loss, 2, EXIT_LOSS, {} if case == "geco" else None)
        if lost != landed[case]:
            die("%s: cables in the losses %s, in the limits %s" % (case, lost, landed[case]))
    order, cols, bom, eol = load_scen()
    new, swaps = {}, {}
    for sens in EXITS:
        for case in CASES:
            parent = cols["Int_%s%s" % (case, TAG)]
            col = dict(parent)
            sw = {}
            for p, f in parent.items():
                if f in NEW:
                    sw[p] = NEW[f]
                elif f in REUSED:
                    sw[p] = REUSED[f]
            sw["pTransferLimit"] = LIMIT_OUT % (case.lower(), "2z" + sens[-2:])
            if parent["pTransferLimit"] != LIMIT % case.lower():
                die("%s: border file %s, expected %s" % (case, parent["pTransferLimit"], LIMIT % case.lower()))
            col.update(sw)
            new[name(case, sens)] = col
            swaps[name(case, sens)] = ("Int_%s%s" % (case, TAG), sw)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(["paramNames"] + list(new))
    for p in order:
        w.writerow([p] + [new[n][p] for n in new])
    files[SCEN_OUT] = (b"\xef\xbb\xbf" if bom else b"") + buf.getvalue().encode("utf-8")
    return files, reuse, cols, new, swaps, landed


def build():
    print("Building in %s" % DATA)
    files, reuse, _, _, _, _ = products()
    for parent, data in reuse.items():
        if (DATA / REUSED[parent]).read_bytes() != data:
            die("%s: the rule does not rebuild %s; nothing written" % (parent, REUSED[parent]))
    clash = [k for k in files if (DATA / k).exists()]
    if clash:
        die("files already there, nothing written: %s" % ", ".join(clash))
    for rel, data in files.items():
        with open(DATA / rel, "xb") as fh:
            fh.write(data)
        print("  written %s, %d lines" % (rel, data.count(b"\n")))


def check():
    files, reuse, old, new, swaps, landed = products()
    bad = []

    def say(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            bad.append(msg)

    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    for parent, data in reuse.items():
        say((DATA / REUSED[parent]).read_bytes() == data, "the rule rebuilds the existing %s byte for byte" % REUSED[parent])
    say(landed == {"base": [], "bssc": [("Georgia", "Romania"), ("Romania", "Georgia")],
                   "geco": [("GEC_GE", "Romania"), ("Georgia", "Romania"), ("Romania", "GEC_GE"), ("Romania", "Georgia")]},
        "cables moved to Dobrogea: none in Base, the BSSC in BSSC, the BSSC and the GEC in GECO")
    # demand: Romania plus Dobrogea equals the parent, and Dobrogea is 12 percent
    _, _, _, _, p0, _ = table("load/pDemandForecast_v63_trzonal.csv")
    p1 = list(csv.reader(io.StringIO(files[NEW["load/pDemandForecast_v63_trzonal.csv"]].decode("utf-8-sig"))))[1:]
    ok = True
    for t in ("Peak", "Energy"):
        a = [r for r in p0 if r[:2] == [HOST, t]][0]
        b = [r for r in p1 if r[:2] == [HOST, t]][0]
        c = [r for r in p1 if r[:2] == [ZONE, t]][0]
        ok &= all(Decimal(x) == Decimal(y) + Decimal(zz) and abs(Decimal(zz) - Decimal(x) * LOAD_SHARE) <= CENT / 2
                  for x, y, zz in zip(a[2:], b[2:], c[2:]))
    say(ok, "demand: Romania plus Dobrogea equals the parent in every year, Dobrogea 12 percent")
    say(len(p1) == len(p0) + 2, "demand: two rows added, every other zone unchanged")
    # fleet: only the zone of the 28 units changes
    _, _, h, _, f0, _ = table("supply/pGenDataInput_v63_s5.csv")
    f1 = list(csv.reader(io.StringIO(files[NEW["supply/pGenDataInput_v63_s5.csv"]].decode("utf-8-sig"))))[1:]
    zi = h.split(",").index("z")
    moved = [(a[0], a[zi], b[zi]) for a, b in zip(f0, f1) if a != b]
    say(len(f0) == len(f1) and len(moved) == sum(UNITS) and all(x[1:] == (HOST, ZONE) for x in moved)
        and all([c for j, c in enumerate(a) if j != zi] == [c for j, c in enumerate(b) if j != zi] for a, b in zip(f0, f1)),
        "fleet: 28 units move from Romania to Dobrogea, no other cell changes")
    # GECO leg: Romania to Hungary back to Base, Dobrogea to Hungary carries the difference
    for sens in EXITS:
        t = list(csv.reader(io.StringIO(files[LIMIT_OUT % ("geco", "2z" + sens[-2:])].decode("utf-8-sig"))))
        g = list(csv.reader(io.StringIO((DATA / (LIMIT % "geco")).read_text(encoding="utf-8-sig"))))
        b = list(csv.reader(io.StringIO((DATA / BASE_LIMIT).read_text(encoding="utf-8-sig"))))
        ok = True
        for row in g[1:]:
            if {row[0], row[1]} != {HOST, LEG_TO}:
                continue
            k = row[:3]
            ro = [r for r in t[1:] if r[:3] == k][0]
            dob = [r for r in t[1:] if r[:3] == [ZONE if c == HOST else c for c in k[:2]] + k[2:]][0]
            ba = [r for r in b[1:] if r[:3] == k][0]
            ok &= ro[3:] == ba[3:] and all(abs(float(x) - float(y) - float(zz)) < 1e-6
                                           for x, y, zz in zip(row[3:], ba[3:], dob[3:]))
        say(ok, "GECO %s: Romania to Hungary at the Base limits, Dobrogea to Hungary carries the leg" % sens)
        ex = [r for r in t[1:] if {r[0], r[1]} == {ZONE, HOST}]
        say(len(ex) == 8 and all(float(c) == EXITS[sens] for r in ex for c in r[3:]),
            "exit %s: 8 rows (both ways, 4 quarters) at %.0f MW in every year" % (sens, EXITS[sens]))
    # columns
    say(len(new) == 6, "6 columns")
    for n, (parent, sw) in swaps.items():
        diffs = {p for p in new[n] if new[n][p] != old[parent][p]}
        say(diffs == set(sw), "%s = %s except %s" % (n, parent, sorted(sw)))
        say("trzonal" in new[n]["pDemandProfile"] and "trzonal" in new[n]["pDemandForecast"],
            "%s keeps the Turkish zonal demand" % n)
        missing = [f for f in new[n].values() if f.strip() and not (DATA / f.strip()).exists()]
        say(not missing, "%s: every file exists%s" % (n, "" if not missing else " (missing %s)" % missing))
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
