"""
GEC fed by its renewable hubs only, v6.2 five year grid: seven new input files and one scenario file.

    python tools/build_gec_green_v62.py              write the files, then check them against their parents
    python tools/build_gec_green_v62.py --check      check only

The cable to Romania carries hub output only: the grid to hub direction of the two hub legs
(AzerbaijanMain to GEC_AZ, Georgia to GEC_GE) is set to 0.001 MW wherever the parent is open, the hub to
grid direction is kept, so a hub can still sell its surplus to its national grid. 0.001 MW and not 0: the
GDX drops zero cells and input_verification.py wants both directions of every pair. 1 kW is about 9 MWh a
year against TWh on the cable. Every other cell is copied from the parent.

  trade/pTransferLimit_robg_geco_green_hvdc_v62.csv    Int lines of the GECO case, grid to hub rows at 0.001 MW
  trade/pTransferLimit_ext_green_v62.csv               Ext lines, the same rows at 0.001 MW
  supply/pStorageDataInput_v6_s5_gecbatt.csv           Int storage plus one 4 hour battery candidate per hub
  trade/zext_ext_green_v6.csv                          Ext zones plus RomaniaGEC
  trade/pExtTransferLimit_ext_geco_green_v62.csv       GEC_GE trades with RomaniaGEC in place of Romania
  trade/pTradePrice_ext_green_v6.csv                   RomaniaGEC import price = Romania central import price
  trade/pTradePriceExport_ext_eu_central_cbam_green_v6.csv
                                                       CBAM export prices; RomaniaGEC takes the Romania
                                                       export price without the levy

RomaniaGEC is the CBAM exempt door of the hub. Under CBAM an import of renewable electricity may declare
its actual emissions (zero) when it has a purchase agreement, a nominated firm capacity and an hourly match
of production and nomination: the hub only cable meets these conditions, the grid power on the BSSC does not.
In the export price files the CBAM case is the central export price minus the levy, floored at 0.01
(tools/build_ext_inputs_v6.py), so the central Romania rows are the price without the levy.

Columns of scenarios_v62_green.csv, each one parent column with the files above:
  Int_GECOGreen_v62_5y                     Int_GECO_v62_5y
  Int_GECOGreenBatt_v62_5y                 Int_GECO_v62_5y, hub batteries
  Int_GECOGreen_EUNuclearDelay_v62_5y      Int_GECO_EUNuclearDelay_v62_5y
  Int_GECOGreenBatt_EUNuclearDelay_v62_5y  Int_GECO_EUNuclearDelay_v62_5y, hub batteries
  Ext_GECOGreen_EUCBAM_v62_5y              Ext_GECO_EUCBAM_v62_5y, RomaniaGEC
Comparators already run: Int_Base_v62_5y and Int_BSSC_v62_5y (scenarios_v62.csv), the EUNuclearDelay and
EUCBAM Base and BSSC columns (scenarios_v62_screen1.csv).
"""
import argparse
import csv
import io
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "epm" / "input" / "data_blacksea"
GRID_TO_HUB = {("AzerbaijanMain", "GEC_AZ"), ("Georgia", "GEC_GE")}
GREEN_ZONE = "RomaniaGEC"
GRID_TO_HUB_MW = "0.001"
# hub battery candidates: (name, zone, MW, MWh); every other field from AzerbaijanMain_BESS_Cand
BATTERIES = [("GEC_AZ_BESS_Hub", "GEC_AZ", 2000, 8000), ("GEC_GE_BESS_Hub", "GEC_GE", 1000, 4000)]
BATTERY_TEMPLATE = "AzerbaijanMain_BESS_Cand"
BATTERY_STYR = 2032

F = {
    "tl_int": ("trade/pTransferLimit_robg_geco_hvdc_v62.csv", "trade/pTransferLimit_robg_geco_green_hvdc_v62.csv"),
    "tl_ext": ("trade/pTransferLimit_ext_v62.csv", "trade/pTransferLimit_ext_green_v62.csv"),
    "sto": ("supply/pStorageDataInput_v6_s5.csv", "supply/pStorageDataInput_v6_s5_gecbatt.csv"),
    "zext": ("trade/zext_ext_v6.csv", "trade/zext_ext_green_v6.csv"),
    "exttl": ("trade/pExtTransferLimit_ext_geco_v62.csv", "trade/pExtTransferLimit_ext_geco_green_v62.csv"),
    "price": ("trade/pTradePrice_ext_v6.csv", "trade/pTradePrice_ext_green_v6.csv"),
    "export": ("trade/pTradePriceExport_ext_eu_central_cbam_v6.csv",
               "trade/pTradePriceExport_ext_eu_central_cbam_green_v6.csv"),
}
EXPORT_CENTRAL = "trade/pTradePriceExport_ext_v6.csv"
SCEN_OUT = "scenarios_v62_green.csv"
COLUMNS = [
    ("Int_GECOGreen_v62_5y", "scenarios_v62.csv", "Int_GECO_v62_5y",
     {"pTransferLimit": F["tl_int"][1]}),
    ("Int_GECOGreenBatt_v62_5y", "scenarios_v62.csv", "Int_GECO_v62_5y",
     {"pTransferLimit": F["tl_int"][1], "pStorageDataInput": F["sto"][1]}),
    ("Int_GECOGreen_EUNuclearDelay_v62_5y", "scenarios_v62_screen1.csv", "Int_GECO_EUNuclearDelay_v62_5y",
     {"pTransferLimit": F["tl_int"][1]}),
    ("Int_GECOGreenBatt_EUNuclearDelay_v62_5y", "scenarios_v62_screen1.csv", "Int_GECO_EUNuclearDelay_v62_5y",
     {"pTransferLimit": F["tl_int"][1], "pStorageDataInput": F["sto"][1]}),
    ("Ext_GECOGreen_EUCBAM_v62_5y", "scenarios_v62_screen1.csv", "Ext_GECO_EUCBAM_v62_5y",
     {"pTransferLimit": F["tl_ext"][1], "zext": F["zext"][1], "pExtTransferLimit": F["exttl"][1],
      "pTradePrice": F["price"][1], "pTradePriceExport": F["export"][1]}),
]


def lines(rel):
    """Lines of a file with their line ends, BOM kept on the first one."""
    return (DATA / rel).read_bytes().decode("utf-8").splitlines(keepends=True)


def eol(ls):
    return "\r\n" if ls[0].endswith("\r\n") else "\n"


def body(line):
    return line.rstrip("\r\n")


def write(rel, ls):
    path = DATA / rel
    if path.exists():
        sys.exit("refused: %s exists, delete it first if it must be rebuilt" % rel)
    if not ls[-1].endswith("\n"):
        ls = ls[:-1] + [ls[-1] + eol(ls)]
    path.write_bytes("".join(ls).encode("utf-8"))
    print("  written %s, %d lines" % (rel, len(ls)))


def zero_grid_to_hub(ls):
    out = []
    for i, ln in enumerate(ls):
        f = body(ln).split(",")
        if i and (f[0], f[1]) in GRID_TO_HUB:
            ln = ",".join(f[:3] + [GRID_TO_HUB_MW if float(v) > 0 else v for v in f[3:]]) + ln[len(body(ln)):]
        out.append(ln)
    return out


def storage(ls):
    head = next(csv.reader([body(ls[0]).lstrip("﻿")]))
    tmpl = [next(csv.reader([body(x)])) for x in ls[1:] if body(x).startswith(BATTERY_TEMPLATE + ",")]
    if len(tmpl) != 1:
        sys.exit("storage: one %s row expected, %d found" % (BATTERY_TEMPLATE, len(tmpl)))
    tmpl = tmpl[0]
    c = {h: i for i, h in enumerate(head)}
    life = int(float(tmpl[c["Life"]]))
    out = list(ls)
    for g, z, mw, mwh in BATTERIES:
        r = list(tmpl)
        r[c["g"]], r[c["z"]] = g, z
        r[c["StYr"]], r[c["RetrYr"]] = str(BATTERY_STYR), str(BATTERY_STYR + life)
        r[c["Capacity"]], r[c["BuildLimitperYear"]], r[c["CapacityMWh"]] = str(mw), str(mw), str(mwh)
        if not out[-1].endswith("\n"):
            out[-1] += eol(ls)
        out.append(",".join(r) + eol(ls))
    return out


def rename_zone(ls):
    return [ln.replace("GEC_GE,Romania,", "GEC_GE,%s," % GREEN_ZONE, 1) if i and ln.startswith("GEC_GE,Romania,")
            else ln for i, ln in enumerate(ls)]


def add_zone_rows(ls, source):
    rows = [GREEN_ZONE + body(ln)[len("Romania"):] + eol(ls) for ln in source[1:]
            if body(ln) == "Romania" or ln.startswith("Romania,")]
    out = list(ls)
    if not out[-1].endswith("\n"):
        out[-1] += eol(ls)
    return out + rows


def scenarios():
    def read(rel):
        r = list(csv.reader(io.StringIO((DATA / rel).read_text(encoding="utf-8-sig"))))
        return [x[0] for x in r[1:]], {r[0][j]: {x[0]: x[j] for x in r[1:]} for j in range(1, len(r[0]))}
    order, _ = read("scenarios_v62.csv")
    head = ["paramNames"] + [c[0] for c in COLUMNS]
    cols = []
    for name, rel, parent, swap in COLUMNS:
        o, t = read(rel)
        if o != order:
            sys.exit("%s: parameter rows differ from scenarios_v62.csv" % rel)
        col = dict(t[parent])
        for k, v in swap.items():
            if k not in col or not col[k]:
                sys.exit("%s: %s has no %s" % (name, parent, k))
            col[k] = v
        cols.append(col)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol(lines("scenarios_v62.csv")))
    w.writerow(head)
    for p in order:
        w.writerow([p] + [c[p] for c in cols])
    return buf.getvalue().splitlines(keepends=True)


def build():
    print("Building in %s" % DATA)
    write(F["tl_int"][1], zero_grid_to_hub(lines(F["tl_int"][0])))
    write(F["tl_ext"][1], zero_grid_to_hub(lines(F["tl_ext"][0])))
    write(F["sto"][1], storage(lines(F["sto"][0])))
    write(F["zext"][1], add_zone_rows(lines(F["zext"][0]), ["zext\n", "Romania\n"]))
    write(F["exttl"][1], rename_zone(lines(F["exttl"][0])))
    write(F["price"][1], add_zone_rows(lines(F["price"][0]), lines(F["price"][0])))
    write(F["export"][1], add_zone_rows(lines(F["export"][0]), lines(EXPORT_CENTRAL)))
    write(SCEN_OUT, scenarios())


def table(rel):
    r = list(csv.reader(io.StringIO((DATA / rel).read_text(encoding="utf-8-sig"))))
    return r[0], r[1:]


def check():
    """Every new file against its parent: only the intended rows differ."""
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= cond
        print("  %s  %s" % ("PASS" if cond else "FAIL", msg))

    print("Checks")
    for key in ("tl_int", "tl_ext"):
        hp, p = table(F[key][0])
        hn, n = table(F[key][1])
        same = [a == b for a, b in zip(p, n)]
        changed = [b for a, b, s in zip(p, n, same) if not s]
        say(hp == hn and len(p) == len(n), "%s: same header and %d rows" % (F[key][1], len(n)))
        say(len(changed) == 8 and all((r[0], r[1]) in GRID_TO_HUB and max(float(v) for v in r[3:]) == float(GRID_TO_HUB_MW)
                                      for r in changed),
            "%s: 8 rows changed, all grid to hub, at most %s MW" % (F[key][1], GRID_TO_HUB_MW))
        hub_to_grid = [r for r in n if (r[1], r[0]) in GRID_TO_HUB]
        say(len(hub_to_grid) == 8 and all(max(float(v) for v in r[3:]) > 0 for r in hub_to_grid),
            "%s: hub to grid rows kept (8 rows, open from 2032)" % F[key][1])
        gecro = [r for r in n if (r[0], r[1]) == ("GEC_GE", "Romania")]
        if gecro:
            say(max(float(v) for r in gecro for v in r[3:]) == 3783.0, "%s: GEC_GE to Romania up to 3,783 MW" % F[key][1])
    hp, p = table(F["sto"][0])
    hn, n = table(F["sto"][1])
    say(hp == hn and n[:len(p)] == p and len(n) == len(p) + 2, "%s: parent rows unchanged, 2 rows added" % F["sto"][1])
    for r in n[len(p):]:
        d = dict(zip(hn, r))
        print("        %s %s %s MW %s MWh StYr %s RetrYr %s BuildLimitperYear %s Capex %s CapexMWh %s"
              % (d["g"], d["z"], d["Capacity"], d["CapacityMWh"], d["StYr"], d["RetrYr"], d["BuildLimitperYear"],
                 d["Capex"], d["CapexMWh"]))
    _, p = table(F["zext"][0])
    _, n = table(F["zext"][1])
    say(n == p + [[GREEN_ZONE]], "%s: parent zones plus %s" % (F["zext"][1], GREEN_ZONE))
    hp, p = table(F["exttl"][0])
    hn, n = table(F["exttl"][1])
    diff = [(a, b) for a, b in zip(p, n) if a != b]
    say(hp == hn and len(p) == len(n) and len(diff) == 8
        and all(a[0] == "GEC_GE" and a[1] == "Romania" and b[1] == GREEN_ZONE and a[2:] == b[2:] for a, b in diff),
        "%s: 8 GEC_GE rows moved from Romania to %s, values unchanged" % (F["exttl"][1], GREEN_ZONE))
    say(not any(r[0] == "GEC_GE" and r[1] == "Romania" for r in n), "%s: no GEC_GE to Romania row left" % F["exttl"][1])
    for key, src in (("price", F["price"][0]), ("export", EXPORT_CENTRAL)):
        _, p = table(F[key][0])
        _, n = table(F[key][1])
        _, s = table(src)
        rom = [r[1:] for r in s if r[0] == "Romania"]
        add = [r[1:] for r in n[len(p):] if r[0] == GREEN_ZONE]
        say(n[:len(p)] == p and add == rom and len(n) == len(p) + len(rom),
            "%s: parent rows unchanged, %d %s rows = Romania rows of %s" % (F[key][1], len(add), GREEN_ZONE, src))
    _, cb = table(F["export"][0])
    _, ce = table(EXPORT_CENTRAL)
    k = {tuple(r[:4]): r[4:] for r in ce if r[0] == "Romania"}
    gap = [float(a) - float(b) for r in cb if r[0] == "Romania" for a, b in zip(k[tuple(r[:4])], r[4:])]
    print("        Romania export price without levy minus with levy: mean %.1f, max %.1f USD/MWh"
          % (sum(gap) / len(gap), max(gap)))
    _, sc = table(SCEN_OUT)
    for j, (name, rel, parent, swap) in enumerate(COLUMNS, start=1):
        _, t = table(rel)
        pc = {r[0]: r[list(table(rel)[0]).index(parent)] for r in t}
        nc = {r[0]: r[j] for r in sc}
        d = {x: nc[x] for x in nc if nc[x] != pc.get(x)}
        say(d == swap and all((DATA / v).exists() for v in nc.values() if v),
            "%s: parent %s, changes %s, every file present" % (name, parent, ", ".join(sorted(d))))
    print("All checks passed" if ok else "Some checks FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="check the written files only")
    a = ap.parse_args()
    if not a.check:
        build()
    sys.exit(0 if check() else 1)
