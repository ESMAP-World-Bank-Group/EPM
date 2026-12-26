"""Scenarios: v6.6 final configuration, real CBAM levy (MB, 26 December 2026), replacing the CBAMBan proxy.

Writes, in epm/input/data_blacksea:
  trade/pCBAMLevy_<case>_v66f.csv     levy on internal flows entering the EU (From, To, years)
  trade/pCBAMLevyExt_<case>_v66f.csv  levy on exports to an external EU zone (z, zext, direction, years)
  scenarios_v66f_cbam.csv             9 columns Int_<case>_CBAM_v66f = the central column + the two rows above

Rules (session A design, values of Rozeta Karova's GECO legal note, section 8, checked against the regulation):
- Levy in USD/MWh = EU CO2 price of the model (the TYNDP 2026 path of the v6 fuel prices, column co2_usd_t_v6 of
  pre-analysis/output_prices/robg_v6/edit2_gas_co2_paths.csv) x emission factor of the country of production.
- Factors in tCO2/MWh, Annex III of Commission Implementing Regulation (EU) 2025/2621: Georgia 0.440, Türkiye 0.718,
  Russia 0.585, Serbia 1.041, North Macedonia 0.887, Ukraine 0.907, Moldova 0.530. Azerbaijan, Armenia,
  Kazakhstan, Iran, Iraq and Syria have no row, so the EU factor 0.612 applies (Annex IV point 4.2.2 of Regulation
  (EU) 2023/956). Electricity produced in the EU carries no levy.
- Country of production: transit and pooling in a third country do not change origin (Annex IV point 4.2). Each
  hour of the case's central v66f run is traced by proportional sharing: a zone sends the mix of what it receives
  (own generation, storage output included, imports from external zones, and inflows from other zones net of the
  loss factor). The factor of a border in a model year is the mean of the traced origin factors, weighted by the
  energy the border delivers to the EU; a border with less than 1 GWh in the central run takes the supply mix of
  its exporting zone.
- Full levy from 2026 (the free allocation adjustment factor of electricity is zero, Implementing Regulation (EU)
  2025/2620), no Article 9 deduction (no recognised carbon price in Georgia, Azerbaijan, nor in Türkiye in the
  central), no Article 2(7) exemption, actual-emission route not modelled. No levy before 2026.
- Borders: every line from a third-country zone to an EU zone in the case's topology (existing or candidate), on
  the energy received in the EU zone, and every external EU zone the case can export to from a third-country zone
  (Trakia to Greece). No levy on imports from Serbia, North Macedonia, Ukraine and Moldova: their border prices come
  from TYNDP 2026, which applies one CO2 trajectory to the whole modelled system.
- Years outside the model years: factor of the nearest model year (2026 to 2029 take 2030), linear in between.

Usage: python tools/build_v66f_cbam.py <results source> [<results source> ...] [--force]
A results source is a folder holding <column>/epmresults.gdx and <column>/input_treated.gdx, or a part zip of the
night lot (nested run zips v66f_<column>_<date>.zip). The first source that holds a column is used.
"""
import argparse
import csv
import io
import re
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "epm" / "input" / "data_blacksea"
CO2_FILE = ROOT / "pre-analysis" / "output_prices" / "robg_v6" / "edit2_gas_co2_paths.csv"
SCEN_IN = "scenarios_v66f.csv"
SCEN_OUT = "scenarios_v66f_cbam.csv"
CASES = ["Base", "BSSC", "FreeExp", "GECO", "Onland2R", "AllCorridors", "ArTur", "TCasp", "AllProjects"]
YEARS = list(range(2024, 2054))
FIRST_YEAR = 2026
MIN_GWH = 1.0

EU_COUNTRIES = {"Romania", "Bulgaria", "Hungary"}
EU_EXTERNAL = {"Greece", "Austria", "Slovakia", "Croatia", "Slovenia"}
EU_FACTOR = 0.612
FACTOR = {"Georgia": 0.440, "Turkiye": 0.718, "Russia": 0.585, "Serbia": 1.041, "NorthMacedonia": 0.887,
          "Ukraine": 0.907, "Moldova": 0.530}
NO_ROW = {"Azerbaijan", "Armenia", "Kazakhstan", "Iran", "Iraq", "Syria", "iran_swap"}


def stop(msg):
    raise SystemExit("STOP: " + msg)


def factor_of(origin):
    """Emission factor of a country of production (zone country or external zone name)."""
    if origin in EU_COUNTRIES or origin in EU_EXTERNAL:
        return 0.0
    if origin in FACTOR:
        return FACTOR[origin]
    if origin in NO_ROW:
        return EU_FACTOR
    stop("no CBAM factor rule for origin %s" % origin)


def group_of(origin):
    if origin in EU_COUNTRIES or origin in EU_EXTERNAL:
        return "EU"
    if origin in ("Georgia", "Turkiye"):
        return {"Georgia": "GE", "Turkiye": "TR"}[origin]
    if origin == "Azerbaijan":
        return "AZ"
    return "other"


def co2_path():
    with open(CO2_FILE, encoding="utf-8-sig", newline="") as fh:
        path = {int(r["year"]): float(r["co2_usd_t_v6"]) for r in csv.DictReader(fh)}
    missing = [y for y in YEARS if y not in path]
    if missing:
        stop("no EU CO2 price for %s" % missing)
    return path


def read_scen(name):
    with open(DATA / name, encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r]
    return rows


# ------------------------------------------------------------------------------------------- results access
class Sources:
    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]
        self.tmp = Path(tempfile.mkdtemp(prefix="cbam_"))

    def get(self, col):
        """Return (epmresults.gdx, input_treated.gdx, origin label) for a column."""
        pat = re.compile(r"(^|/)v66f_%s_\d{8}\.zip$" % re.escape(col))
        for src in self.paths:
            if src.is_dir():
                r, i = src / col / "epmresults.gdx", src / col / "input_treated.gdx"
                if r.is_file() and i.is_file():
                    return r, i, str(src / col)
            elif src.suffix == ".zip" and src.is_file():
                with zipfile.ZipFile(src) as zf:
                    inner = [n for n in zf.namelist() if pat.search(n)]
                    if not inner:
                        continue
                    with zipfile.ZipFile(io.BytesIO(zf.read(inner[0]))) as iz:
                        out = self.tmp / col
                        out.mkdir(parents=True, exist_ok=True)
                        for leaf in ("epmresults.gdx", "input_treated.gdx"):
                            member = "%s/%s" % (col, leaf)
                            if member not in iz.namelist():
                                stop("%s has no %s" % (inner[0], member))
                            (out / leaf).write_bytes(iz.read(member))
                    return out / "epmresults.gdx", out / "input_treated.gdx", "%s:%s" % (src.name, inner[0])
        stop("no results found for %s" % col)

    def drop(self, col):
        shutil.rmtree(self.tmp / col, ignore_errors=True)

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def records(container, name):
    if name not in container.listSymbols():
        return None
    return container[name].records


# ------------------------------------------------------------------------------------------------- tracing
def trace(res_gdx, inp_gdx):
    """Proportional sharing of every hour of a run. Returns zcmap, borders and per (border, year): energy delivered to
    the EU (MWh), weighted factor sum, weighted shares by origin group; plus the fallback supply mix per (zone, year)."""
    import gams.transfer as gt

    r = gt.Container()
    r.read(str(res_gdx), symbols=["pHourlyFlow", "pHourlyFlowExternal", "pDispatchTechFuel"])
    i = gt.Container()
    i.read(str(inp_gdx))  # small file: read every symbol, some are empty in some cases
    for need in ("pHours", "zcmap"):
        if need not in i.listSymbols() or records(i, need) is None:
            stop("%s has no %s" % (inp_gdx, need))
    zc = records(i, "zcmap")
    zone_c = {z: c for z, c in zc.iloc[:, :2].itertuples(index=False, name=None)}
    zones = sorted(zone_c)
    zi = {z: k for k, z in enumerate(zones)}
    hours = {(q, d, t): v for q, d, t, v in records(i, "pHours").itertuples(index=False, name=None)}
    loss = {}
    lr = records(i, "pLossFactorInternal")
    if lr is not None:
        for a, b, y, v in lr.itertuples(index=False, name=None):
            loss[(a, b, str(y))] = v
        for (a, b, y), v in list(loss.items()):
            loss.setdefault((b, a, y), v)  # main.gms fills the reverse direction the same way

    # borders of the case: third-country zone -> EU zone (existing or candidate line); exports to external EU zones
    pairs = set()
    tl = records(i, "pTransferLimit")
    if tl is not None:
        for a, b, *_rest, v in tl.itertuples(index=False, name=None):
            if v > 0:
                pairs.add((a, b))
    nt = records(i, "pNewTransmission")
    if nt is not None:
        for a, b, *_rest in nt.itertuples(index=False, name=None):
            pairs.add((a, b))
            pairs.add((b, a))
    internal = sorted((a, b) for a, b in pairs if a in zone_c and b in zone_c
                      and zone_c[a] not in EU_COUNTRIES and zone_c[b] in EU_COUNTRIES)
    external = set()
    et = records(i, "pExtTransferLimit")
    if et is not None:
        for z, ze, q, dirn, y, v in et.itertuples(index=False, name=None):
            if dirn == "Export" and v > 0 and z in zone_c and zone_c[z] not in EU_COUNTRIES and ze in EU_EXTERNAL:
                external.add((z, ze))
    external = sorted(external)

    flow = records(r, "pHourlyFlow")
    ext = records(r, "pHourlyFlowExternal")
    gen = records(r, "pDispatchTechFuel")
    ucol = [c for c in ext.columns if c not in ("z", "zext", "y", "q", "d", "t", "value")][0]
    years = sorted({str(y) for y in gen["y"].unique()})
    ext_names = sorted(set(ext["zext"].astype(str)))
    origins = sorted(set(zone_c.values())) + [e for e in ext_names if e not in set(zone_c.values())]
    oi = {o: k for k, o in enumerate(origins)}
    ef = np.array([factor_of(o) for o in origins])
    grp = [group_of(o) for o in origins]

    # hourly tensors per year
    G = defaultdict(lambda: np.zeros(len(zones)))
    g = gen.groupby(["y", "q", "d", "t", "z"], observed=True)["value"].sum()
    for (y, q, d, t, z), v in g.items():
        if z in zi:
            G[(str(y), q, d, t)][zi[z]] += v
    X = defaultdict(lambda: np.zeros((len(zones), len(origins))))
    EXP = defaultdict(float)
    for z, ze, y, q, d, u, t, v in ext.itertuples(index=False, name=None):
        if z not in zi:
            continue
        if str(u).lower().startswith("import"):
            X[(str(y), q, d, t)][zi[z], oi[ze]] += v
        else:
            EXP[(z, ze, str(y), q, d, t)] += v
    R = defaultdict(lambda: np.zeros((len(zones), len(zones))))
    for a, b, y, q, d, t, v in flow.itertuples(index=False, name=None):
        if a in zi and b in zi and v > 0:
            R[(str(y), q, d, t)][zi[a], zi[b]] += v * (1 - loss.get((b, a, str(y)), 0.0))

    out = defaultdict(lambda: {"mwh": 0.0, "fsum": 0.0, "groups": defaultdict(float)})
    supply = defaultdict(lambda: {"mwh": 0.0, "fsum": 0.0, "groups": defaultdict(float)})
    keys = sorted(set(G) | set(X) | set(R))
    home = np.zeros((len(zones), len(origins)))
    for z in zones:
        home[zi[z], oi[zone_c[z]]] = 1.0
    for key in keys:
        y, q, d, t = key
        h = hours.get((q, d, t), 0.0)
        if h <= 0:
            continue
        Gv, Xv, Rv = G[key], X[key], R[key]
        S = home * Gv[:, None] + Xv
        T = Gv + Xv.sum(axis=1) + Rv.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            Mt = np.where(T[:, None] > 1e-9, Rv / T[:, None], 0.0)  # Mt[z2, z] = share of z2's supply received by z
        Y = np.linalg.solve(np.eye(len(zones)) - Mt.T, S)
        bad = np.abs(Y.sum(axis=1) - T) > 1e-4 * np.maximum(1.0, T)
        if bad.any():
            stop("origin balance fails in %s for %s" % (key, [zones[k] for k in np.where(bad)[0]]))
        mix = np.where(T[:, None] > 1e-9, Y / np.maximum(T[:, None], 1e-12), 0.0)
        for z in zones:
            k = zi[z]
            if T[k] > 1e-9:
                s = supply[(z, y)]
                w = T[k] * h
                s["mwh"] += w
                s["fsum"] += w * float(mix[k] @ ef)
                for o, val in zip(grp, mix[k]):
                    s["groups"][o] += w * val
        for a, b in internal:
            w = Rv[zi[a], zi[b]] * h
            if w > 0:
                o = out[((a, b), y)]
                o["mwh"] += w
                o["fsum"] += w * float(mix[zi[a]] @ ef)
                for gname, val in zip(grp, mix[zi[a]]):
                    o["groups"][gname] += w * val
        for a, ze in external:
            w = EXP.get((a, ze, y, q, d, t), 0.0) * h
            if w > 0:
                o = out[((a, ze), y)]
                o["mwh"] += w
                o["fsum"] += w * float(mix[zi[a]] @ ef)
                for gname, val in zip(grp, mix[zi[a]]):
                    o["groups"][gname] += w * val
    return zone_c, internal, external, years, out, supply


def border_factor(border, exporter, y, out, supply, zone_c):
    """Flow-weighted traced factor; else the supply mix of the exporting zone; else (a zone with no supply that year,
    such as a corridor node whose links are not built) the factor of the zone's own country."""
    o = out.get((border, y))
    sent = o["mwh"] if o else 0.0
    if o and o["mwh"] / 1e3 >= MIN_GWH:
        return o["fsum"] / o["mwh"], sent, {k: v / o["mwh"] for k, v in o["groups"].items()}, "flow"
    s = supply.get((exporter, y))
    if s and s["mwh"] > 0:
        return s["fsum"] / s["mwh"], sent, {k: v / s["mwh"] for k, v in s["groups"].items()}, "supply"
    home = zone_c[exporter]
    return factor_of(home), sent, {group_of(home): 1.0}, "home"


def yearly(fac_by_model_year, co2):
    """Levy for every year of YEARS from factors on model years (>= FIRST_YEAR)."""
    pts = sorted((int(y), f) for y, f in fac_by_model_year.items() if int(y) >= FIRST_YEAR)
    if not pts:
        stop("no model year from %d" % FIRST_YEAR)
    xs, fs = [p[0] for p in pts], [p[1] for p in pts]
    vals = []
    for yr in YEARS:
        if yr < FIRST_YEAR:
            vals.append(0.0)
            continue
        f = float(np.interp(yr, xs, fs))  # flat outside the model years
        vals.append(f * co2[yr])
    return vals


def fmt(v):
    return "0" if v == 0 else ("%.4f" % v).rstrip("0").rstrip(".")


def write_csv(path, head, rows, force):
    if path.exists() and not force:
        stop("%s exists (use --force to overwrite)" % path.relative_to(DATA))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    co2 = co2_path()
    scen = read_scen(SCEN_IN)
    head = scen[0]
    cols_in = ["Int_%s_v66f" % c for c in CASES]
    for c in cols_in:
        if c not in head:
            stop("%s not in %s" % (c, SCEN_IN))
    for p in ("pCBAMLevy", "pCBAMLevyExt"):
        if any(r[0] == p for r in scen[1:]):
            stop("%s already has a row %s" % (SCEN_IN, p))
    src = Sources(args.sources)
    summary = []
    new_cols = {}
    try:
        for case, col in zip(CASES, cols_in):
            res, inp, where = src.get(col)
            zone_c, internal, external, years, out, supply = trace(res, inp)
            src.drop(col)
            lev_rows, ext_rows = [], []
            for border in internal + external:
                exporter = border[0]
                facs = {}
                for y in years:
                    if int(y) < FIRST_YEAR:
                        continue
                    f, mwh, groups, basis = border_factor(border, exporter, y, out, supply, zone_c)
                    facs[y] = f
                    summary.append([case, "%s>%s" % border, y, basis, "%.3f" % (mwh / 1e6), "%.4f" % f,
                                    "%.1f" % (f * co2[int(y)])] + ["%.3f" % groups.get(k, 0.0)
                                                                    for k in ("GE", "TR", "AZ", "other", "EU")])
                vals = [fmt(v) for v in yearly(facs, co2)]
                if border in internal:
                    lev_rows.append([border[0], border[1]] + vals)
                else:
                    ext_rows.append([border[0], border[1], "Export"] + vals)
            name_l = "trade/pCBAMLevy_%s_v66f.csv" % case
            name_x = "trade/pCBAMLevyExt_%s_v66f.csv" % case
            write_csv(DATA / name_l, ["From", "To"] + [str(y) for y in YEARS], lev_rows, args.force)
            write_csv(DATA / name_x, ["z", "zext", "direction"] + [str(y) for y in YEARS], ext_rows, args.force)
            new_cols["Int_%s_CBAM_v66f" % case] = (col, name_l, name_x)
            print("%-12s %-60s internal %s, external %s" % (case, where[-60:], internal, external))
    finally:
        src.close()

    # scenario file: central column + the two levy rows
    j = {c: head.index(c) for c in cols_in}
    out_head = ["paramNames"] + list(new_cols)
    rows = []
    for r in scen[1:]:
        rows.append([r[0]] + [r[j[v[0]]] if len(r) > j[v[0]] else "" for v in new_cols.values()])
    rows.append(["pCBAMLevy"] + [v[1] for v in new_cols.values()])
    rows.append(["pCBAMLevyExt"] + [v[2] for v in new_cols.values()])
    write_csv(DATA / SCEN_OUT, out_head, rows, args.force)
    # check: every new column equals its central column on every original row
    chk = read_scen(SCEN_OUT)
    for k, (col, _l, _x) in enumerate(new_cols.values(), 1):
        for r_old, r_new in zip(scen[1:], chk[1:]):
            if r_old[0] != r_new[0] or (r_old[j[col]] if len(r_old) > j[col] else "") != r_new[k]:
                stop("column %s differs from %s on row %s" % (chk[0][k], col, r_old[0]))
    print("\ncase,border,year,basis,TWh_to_EU,factor_t_per_MWh,levy_usd_per_MWh,GE,TR,AZ,other,EU")
    for s in summary:
        print(",".join(s))
    print("\n%s: %d columns, central column + pCBAMLevy and pCBAMLevyExt rows" % (SCEN_OUT, len(new_cols)))


if __name__ == "__main__":
    main()
