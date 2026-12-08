"""
v6.5 of 2026-12-08: every v6.4 run again with the real Armenian hourly demand shape. Writes two demand profile files
and scenarios_v65.csv (301 columns: the 286 of scenarios_v64.csv, the 9 of scenarios_v64_extra.csv and the 6 of
scenarios_v64_dobrogea.csv), and gives the lots of tools/run_v65.sh.

    python tools/build_v65.py --workbook PATH            write the files, then check them
    python tools/build_v65.py --workbook PATH --check    check only
    python tools/build_v65.py --lots                     print the lots, one per line: name|scenarios (for run_v65.sh)

PATH is the Armenian country team workbook (Arm.EPM data.xlsx, sheet "Demand.Hourly ", hourly load of 2024, 8,784
rows, the hour given by the row order within each date). The workbook stays outside git and DVC; only the derived
profile goes to the data folder. Nothing Armenian is printed in MW or GWh: shares and load factors only.

Why: every run up to v6.4 gives Armenia the Georgian ENTSO-E 2023 shape (the Armenia rows of Load_2023.csv equal the
Georgia rows), stretched by an exponent in September 2026 to meet the forecast load factor.

Method, as tools/build_v63_trzonal.py for the Turkish zones
  1. The 2024 series in Yerevan time (UTC + 4, no daylight saving) is moved to UTC like the other zones.
  2. Each 2023 day takes the 2024 day 52 weeks later (364 days, same weekday, so weekends match the other zones);
     1 January 2023 takes 7 January 2024, the same weekday a week later, since 31 December 2023 is not in the data.
  3. The 2023 series is divided by its own annual maximum (the 19 September convention), then the 28 representative
     days of repr_days.csv are taken (day = day within the calendar quarter). No exponent: the 2024 load factor of the
     workbook already matches the forecast (checked below), so the shape is used as it is.
  4. pDemandProfile_v65_amhourly.csv = pDemandProfile_v63_trzonal.csv (the v6.4 profile) with the 28 Armenia rows
     replaced; pDemandProfile_v65_amhourly_2z.csv = the same on the two zone Romania profile of the Dobrogea runs.
     pHours, pDemandForecast and every other zone are unchanged.
Each v6.5 column is its v6.4 column with pDemandProfile swapped to the matching new file, nothing else, and its name
ending in _v65_5y. No existing file is changed: every file is created, and the script stops if one already exists.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

EPM = Path(__file__).resolve().parents[1]
DATA = EPM / "epm" / "input" / "data_blacksea"
REP = EPM / "pre-analysis" / "representative_days"
LOAD_2023 = REP / "input" / "Load_2023.csv"
REP_DAYS = REP / "output" / "blacksea" / "repr_days.csv"
ZONE, PROXY = "Armenia", "Georgia"
SHEET = "Demand.Hourly "
UTC_OFFSET_H = 4  # Yerevan, UTC + 4 all year
PROFILES = {"load/pDemandProfile_v63_trzonal.csv": "load/pDemandProfile_v65_amhourly.csv",
            "load/pDemandProfile_v63_trzonal_2z.csv": "load/pDemandProfile_v65_amhourly_2z.csv"}
SCEN_IN = ("scenarios_v64.csv", "scenarios_v64_extra.csv", "scenarios_v64_dobrogea.csv")
SCEN_OUT = "scenarios_v65.csv"
OLD, NEW = "_v64_5y", "_v65_5y"
TC = ["t%02d" % i for i in range(1, 25)]
QSTART = {1: (1, 1), 2: (4, 1), 3: (7, 1), 4: (10, 1)}
PROFILE_MAX_FLOOR, LF_GAP_TOLERANCE = 0.95, 0.05  # as deploy_repdays.py and input_verification.py

# ---------------------------------------------------------------- lots, launch order
CASES = ["FreeExp", "Base", "BSSC", "GECO", "Onland2R", "AllCorridors", "ArTur", "TCasp", "AllProjects"]
INT_SENS = ["NoCTN", "NoNukeAM", "ArmeniaGasV61", "GeorgiaPolicy",  # the Armenian ones first
            "WorldGasHigh", "WorldGasLow", "CBAMBan", "T24", "Fixed", "EU24NT", "EU26LEV", "EU26HEV", "EU24GA", "EU24DE",
            "NoNukeEU", "EUDataCentres", "EUNuclearDelay", "EUREPlan", "CaucasusGasNetback", "CaucasusRESigned",
            "RussiaOpen"]
EXT_SENS = ["EUCBAM", "EU24NT", "EU24NTCBAM", "EU26LEV", "EU26HEV", "EU24GA", "EU24DE"]
ROUTES = ["FreeExpAll", "OnlandTR", "OnlandGe", "OnlandAz", "OnlandAm", "GECONoLeg", "GECOArTur", "Onland2RArTur",
          "GECOTCasp", "Onland2RTCasp"]
EXTRA = ["FreeExpCables", "FreeExpCables_WorldGasHigh", "FreeExpCables_EU24NT", "FreeExpCables_EU26HEV", "AraZ",
         "ThraceGreece", "BSSCOnland2R"]
DOBROGEA = ["GECO_Dobrogea32", "GECO_Dobrogea47", "BSSC_Dobrogea32", "BSSC_Dobrogea47", "Base_Dobrogea32",
            "Base_Dobrogea47"]
REST = ["FreeExp_Capex50", "FreeExp_Capex75", "FreeExp_Capex150", "FreeExpTR_WorldGasHigh", "FreeExpTR_TRCapex50",
        "TCasp_KazPriceHigh", "TCasp_KazPriceLow"]


def lots():
    """[(name, [scenarios])] in launch order: the test Base first, Int before Ext. 301 scenarios."""
    n = lambda scope, k: "%s_%s%s" % (scope, k, NEW)  # noqa: E731
    out = [("test_int_base", [n("Int", "Base")]),
           ("int_centrals", [n("Int", k) for k in ["FreeExp", "FreeExpTR"] + CASES[2:]]),
           ("int_routes_combos", [n("Int", k) for k in ROUTES]),
           ("int_extra", [n("Int", k) for k in EXTRA])]
    for s in INT_SENS:  # T24 and Fixed now hold Onland2R too (complement lot of v6.4)
        out.append(("int_" + s.lower(), [n("Int", "%s_%s" % (k, s)) for k in CASES]))
    out += [("int_dobrogea", [n("Int", k) for k in DOBROGEA]), ("int_rest", [n("Int", k) for k in REST]),
            ("ext_centrals", [n("Ext", k) for k in CASES])]
    for s in EXT_SENS:
        out.append(("ext_" + s.lower(), [n("Ext", "%s_%s" % (k, s)) for k in CASES]))
    return out


def die(msg):
    sys.exit("STOP: " + msg)


# ---------------------------------------------------------------- shape
def series_2023(workbook):
    """The Armenian 2024 series on the 2023 UTC calendar, divided by its annual maximum (pandas Series, 8,760 h),
    with the workbook figures used by the checks (as ratios)."""
    import pandas as pd
    o = pd.read_excel(workbook, sheet_name=SHEET)
    o = o[o.iloc[:, 1].apply(lambda v: isinstance(v, (int, float)) and v == v)].copy()
    o["date"] = pd.to_datetime(o.iloc[:, 0]).dt.normalize()
    sizes = o.groupby("date").size()
    if len(o) != 8784 or len(sizes) != 366 or (sizes != 24).any():
        die("workbook: %d rows on %d dates, expected 8784 on 366 with 24 each" % (len(o), len(sizes)))
    o["local"] = o["date"] + pd.to_timedelta(o.groupby("date").cumcount(), unit="h")
    s = pd.Series(o.iloc[:, 1].astype(float).to_numpy(), index=o["local"] - pd.Timedelta(hours=UTC_OFFSET_H))
    wb = {"lf_2024": s.mean() / s.max()}
    ld = pd.read_csv(LOAD_2023)
    g = ld[ld.zone == PROXY].sort_values(["month", "day", "hour"]).reset_index(drop=True)
    a = ld[ld.zone == ZONE].sort_values(["month", "day", "hour"]).reset_index(drop=True)
    wb["proxy_equal"] = len(a) == 8760 and (a.value.to_numpy() == g.value.to_numpy()).all()
    utc = pd.to_datetime(dict(year=2023, month=g.month, day=g.day, hour=g.hour))
    shift = pd.Series(pd.Timedelta(days=364), index=utc.index)
    shift[utc.dt.normalize() + pd.Timedelta(days=364) < pd.Timestamp("2024-01-01")] = pd.Timedelta(days=371)
    target = utc + shift
    x = s.reindex(target.to_numpy())
    if x.isna().any() or (target.dt.weekday != utc.dt.weekday).any():
        die("calendar mapping: %d hours without a 2024 value" % x.isna().sum())
    v = x.to_numpy() / x.max()
    q = (utc.dt.month - 1) // 3 + 1
    start = pd.to_datetime(dict(year=2023, month=q.map(lambda k: QSTART[k][0]), day=q.map(lambda k: QSTART[k][1])))
    dq = (utc.dt.normalize() - start).dt.days + 1
    return v, q.to_numpy(), dq.to_numpy(), wb, g.value.to_numpy() / g.value.max()


def rep_rows(v, q, dq):
    """{(season, daytype): 24 values} on the 28 representative days."""
    out = {}
    with open(REP_DAYS, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            m = (q == int(r["season"][1])) & (dq == int(r["day"]))
            vals = v[m]
            if len(vals) != 24:
                die("rep day %s %s: %d hours" % (r["season"], r["daytype"], len(vals)))
            out[(r["season"], r["daytype"])] = [float(x) for x in vals]
    if len(out) != 28:
        die("%d representative days, expected 28" % len(out))
    return out


def profile_file(src, rows):
    """src with the Armenia rows replaced, every other line kept byte for byte."""
    raw = (DATA / src).read_bytes()
    text = raw.decode("utf-8-sig")
    eol = "\r\n" if "\r\n" in text.split("\n", 1)[0] + "\n" else "\n"
    lines = text.split(eol)
    head = lines[0].split(",")
    if head != ["zone", "season", "daytype"] + TC:
        die("%s: header %s" % (src, head[:5]))
    hit = 0
    for i, ln in enumerate(lines[1:], 1):
        f = ln.split(",")
        if f[0] == ZONE:
            lines[i] = ",".join(f[:3] + [repr(x) for x in rows[(f[1], f[2])]])
            hit += 1
    if hit != 28:
        die("%s: %d Armenia rows, expected 28" % (src, hit))
    return (b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b"") + eol.join(lines).encode("utf-8")


# ---------------------------------------------------------------- scenarios
def scenarios():
    order, cols, bom, eol = None, {}, False, "\n"
    for f in SCEN_IN:
        raw = (DATA / f).read_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        if order is None:
            order, bom = [r[0] for r in rows[1:]], raw.startswith(b"\xef\xbb\xbf")
            eol = "\r\n" if raw.split(b"\n", 1)[0].endswith(b"\r") else "\n"
        elif [r[0] for r in rows[1:]] != order:
            die("%s: other parameter rows than %s" % (f, SCEN_IN[0]))
        for j, name in enumerate(rows[0][1:], 1):
            if name in cols:
                die("%s twice" % name)
            cols[name] = {r[0]: r[j] for r in rows[1:]}
    new = {}
    for lot, names in lots():
        for nm in names:
            src = nm.replace(NEW, OLD)
            if src not in cols:
                die("%s: no v6.4 column %s" % (nm, src))
            c = dict(cols[src])
            if c["pDemandProfile"] not in PROFILES:
                die("%s: pDemandProfile %s has no v6.5 twin" % (src, c["pDemandProfile"]))
            c["pDemandProfile"] = PROFILES[c["pDemandProfile"]]
            new[nm] = c
    if len(new) != len(cols):
        die("%d v6.5 columns for %d v6.4 columns" % (len(new), len(cols)))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(["paramNames"] + list(new))
    for p in order:
        w.writerow([p] + [new[n][p] for n in new])
    return (b"\xef\xbb\xbf" if bom else b"") + buf.getvalue().encode("utf-8"), cols, new


def products(workbook):
    v, q, dq, wb, proxy = series_2023(workbook)
    rows = rep_rows(v, q, dq)
    files = {out: profile_file(src, rows) for src, out in PROFILES.items()}
    files[SCEN_OUT], old, new = scenarios()
    return files, rows, wb, (v, q, dq, proxy), old, new


def build(workbook):
    files = products(workbook)[0]
    clash = [k for k in files if (DATA / k).exists()]
    if clash:
        die("files already there, nothing written: %s" % ", ".join(clash))
    for rel, data in files.items():
        with open(DATA / rel, "xb") as fh:
            fh.write(data)
        print("  written %s, %d lines" % (rel, data.count(b"\n")))


def check(workbook):
    files, rows, wb, (v, q, dq, proxy), old, new = products(workbook)
    bad = []

    def say(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            bad.append(msg)

    for rel, data in files.items():
        say((DATA / rel).exists() and (DATA / rel).read_bytes() == data, "%s on disk equals a fresh build" % rel)
    say(wb["proxy_equal"], "Load_2023.csv: the Armenia series equals the Georgia series (the proxy replaced here)")
    vals = [x for r in rows.values() for x in r]
    say(len(vals) == 28 * 24 and all(x == x for x in vals), "28 x 24 values, no NaN")
    say(abs(max(v) - 1) < 1e-12, "2023 series divided by its annual maximum (max 1)")
    say(max(vals) <= 1 + 1e-12 and min(vals) > 0, "rep days: max %.4f at most 1, min %.3f above 0" % (max(vals), min(vals)))
    if max(vals) < PROFILE_MAX_FLOOR:  # the 19 September rule: no stretch; input_verification.py warns the same way
        print("  note  rep days max %.4f below %.2f: the Armenian peak day is not a representative day, so the modelled "
              "peak is %.1f %% under the forecast Peak (warning only, no stretch)"
              % (max(vals), PROFILE_MAX_FLOOR, 100 * (1 - max(vals))))
    for src, out in PROFILES.items():
        a = (DATA / src).read_text(encoding="utf-8-sig").splitlines()
        b = files[out].decode("utf-8-sig").splitlines()
        diff = [(x.split(",")[0]) for x, y in zip(a, b) if x != y]
        say(len(a) == len(b) and len(diff) == 28 and set(diff) == {ZONE}, "%s: only the 28 Armenia rows differ" % out)
    a2 = files[PROFILES["load/pDemandProfile_v63_trzonal_2z.csv"]].decode("utf-8-sig").splitlines()
    a1 = files[PROFILES["load/pDemandProfile_v63_trzonal.csv"]].decode("utf-8-sig").splitlines()
    say([x for x in a2 if x.startswith(ZONE + ",")] == [x for x in a1 if x.startswith(ZONE + ",")],
        "the two new files carry the same Armenia rows")
    # load factors and quarterly shares on the rep days, weighted by pHours (no MW, no GWh)
    hours = {(r["q"], r["d"]): [float(r[t]) for t in TC]
             for r in csv.DictReader(open(DATA / "pHours.csv", encoding="utf-8-sig"))}
    prof_old = {(r[1], r[2]): [float(x) for x in r[3:]]
                for r in csv.reader(open(DATA / "load/pDemandProfile_v63_trzonal.csv", encoding="utf-8-sig"))
                if r[0] == ZONE}

    def lf_and_shares(p):
        tot, wsum, qs = 0.0, 0.0, {}
        for k, vals in p.items():
            w = hours[k]
            e = sum(a * b for a, b in zip(vals, w))
            tot += e
            wsum += sum(w)
            qs[k[0]] = qs.get(k[0], 0.0) + e
        return tot / wsum, {k: 100 * e / tot for k, e in sorted(qs.items())}  # mean as in build_v63_trzonal.py

    fc = {r[1]: r for r in csv.reader(open(DATA / "load/pDemandForecast_v63_trzonal.csv", encoding="utf-8-sig"))
          if r[0] == ZONE}
    head = next(csv.reader(open(DATA / "load/pDemandForecast_v63_trzonal.csv", encoding="utf-8-sig")))
    lf_fc = {y: float(fc["Energy"][head.index(y)]) * 1e3 / (8760 * float(fc["Peak"][head.index(y)]))
             for y in ("2024", "2025", "2030", "2040")}
    lf_new, sh_new = lf_and_shares(rows)
    lf_old, sh_old = lf_and_shares(prof_old)
    print("  load factor: workbook 2024 %.3f, new profile on the rep days %.3f (v6.4 profile %.3f); forecast %s"
          % (wb["lf_2024"], lf_new, lf_old, ", ".join("%s %.3f" % kv for kv in lf_fc.items())))
    print("  quarterly energy shares on the rep days, v6.4 -> v6.5: %s"
          % ", ".join("%s %.1f -> %.1f %%" % (k, sh_old[k], sh_new[k]) for k in sh_new))
    say(abs(wb["lf_2024"] - lf_fc["2024"]) < 0.01, "workbook load factor 2024 equals the forecast 2024 within 0.01")
    say(all(abs(lf_new - x) <= LF_GAP_TOLERANCE for x in lf_fc.values()),
        "new profile and forecast load factors within 0.05 in every year shown (no exponent needed)")
    # columns
    say(len(new) == 301 and len(old) == 301, "301 columns, one per v6.4 column")
    names = [c for _, cs in lots() for c in cs]
    say(list(new) == names and len(set(names)) == 301, "columns in lot order, no duplicate")
    rest_same = all({p for p in new[n] if new[n][p] != old[n.replace(NEW, OLD)][p]} == {"pDemandProfile"} for n in new)
    say(rest_same, "every v6.5 column = its v6.4 column except pDemandProfile")
    say(all(new[n]["pDemandProfile"] == PROFILES[old[n.replace(NEW, OLD)]["pDemandProfile"]] for n in new),
        "pDemandProfile: one zone files to the v65 file, Dobrogea files to the v65 _2z file")
    missing = sorted({f for c in new.values() for f in c.values() if f.strip() and not (DATA / f.strip()).exists()})
    say(not missing, "every file named exists%s" % ("" if not missing else " (missing %s)" % missing))
    print("  lots: %s" % ", ".join("%s %d" % (k, len(c)) for k, c in lots()))
    print("All checks passed" if not bad else "%d checks FAILED" % len(bad))
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", help="Arm.EPM data.xlsx (local copy, Official Use Only)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lots", action="store_true", help="print the lots for tools/run_v65.sh, nothing else")
    a = ap.parse_args()
    if a.lots:
        for name, cols in lots():
            print("%s|%s" % (name, " ".join(cols)))
        return
    if not a.workbook:
        die("--workbook is needed to build or check")
    if not a.check:
        build(a.workbook)
    sys.exit(0 if check(a.workbook) else 1)


if __name__ == "__main__":
    main()
