"""Checks of what GAMS actually reads for a v6.6 column: the input_treated.gdx of a compile (preflight) or run.

The builder checks the csv files it writes; this script checks the treated inputs, after EPM's defaults and
treatment, for the traps found in the final check of 24 December 2026.

Usage (gams_env): python -I -B tools/check_inputs_v66.py <input_treated.gdx> [more gdx ...]
"""
import sys

import gams.transfer as gt
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SETTINGS = {"fCommitNextModelYear": 1, "sStorageCreditHours": 4, "sStorageCapacityCredit": 0.75,
            "fRORCreditMeanOutput": 1, "fCountIntercoForReserves": 1, "sIntercoReserveShare": 0.5,
            "sExtIntercoReserveShare": 0.5}
CARBON = {"Gas": 0.05328, "Geothermal": 0.2}


def records(c, name):
    return c[name].records if name in c.data and c[name].records is not None else pd.DataFrame()


def wide(df, header):
    gcol = df.columns[0]
    return df.pivot_table(index=gcol, columns=header, values="value", aggfunc="first", observed=True)


def check(path):
    c = gt.Container()
    c.read(path)
    fails, oks = [], []

    def test(cond, good, bad):
        (oks if cond else fails).append(good if cond else bad)

    # 1. hour order
    t = list(records(c, "t").iloc[:, 0].astype(str))
    test(t[:2] == ["t01", "t02"] and t[-1] == "t24", "hours run t01 to t24 (day starts at 00:00 UTC)",
         "hour order starts %s" % t[:3])
    # 2. settings
    st = records(c, "pSettings")
    smap = dict(zip(st.iloc[:, 0].astype(str), st["value"])) if not st.empty else {}
    bad = {k: smap.get(k) for k, v in SETTINGS.items() if abs((smap.get(k) or 0) - v) > 1e-9}
    test(not bad, "settings: " + ", ".join("%s %s" % (k, v) for k, v in SETTINGS.items()), "settings off: %s" % bad)
    # 3. generator data after defaults
    gd = records(c, "pGenDataInput")
    hdr = [x for x in gd.columns if x.endswith("Header")][0]
    g = wide(gd, hdr)
    gi = gd.drop_duplicates(gd.columns[0]).set_index(gd.columns[0])
    zone = gi[gd.columns[1]].astype(str)
    tech = gi[gd.columns[2]].astype(str)
    fuel = gi[gd.columns[3]].astype(str)
    status = g.get("Status", pd.Series(dtype=float))
    tr_zones = {"Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast",
                "EastAna"}
    # Defaults are filled in Python before this file is written, on empty cells only; an explicit 0 then has no
    # record here (GAMS reads 0), while an empty cell carries its default: a missing value therefore means 0.
    def val(x, col):
        v = g.loc[x].get(col) if x in g.index else None
        return 0.0 if v is None or pd.isna(v) else float(v)

    bio = [x for x in g.index if fuel.get(x) == "Biomass" and zone.get(x) in tr_zones and status.get(x) in (1, 2)]
    bio_bad = [x for x in bio if abs(val(x, "HeatRate")) > 1e-9]
    test(bio and not bio_bad, "%d Turkish biomass rows in service or committed at heat rate 0" % len(bio),
         "Turkish biomass heat rate not 0: %s" % bio_bad[:5])
    if "CUMRA_TERMIK_KONYA" in g.index:
        cum, seker = val("CUMRA_TERMIK_KONYA", "MinGenShareAllHours"), val("CUMRA_SEKER_KONYA", "MinGenShareAllHours")
        test(abs(cum) < 1e-9, "Cumra Termik must-run 0 (its empty twin CUMRA_SEKER_KONYA gets the default %s)" % seker,
             "Cumra Termik must-run %s" % cum)
    else:
        fails.append("CUMRA_TERMIK_KONYA not in the generator data")
    # 4. must-run under the lowest quarterly availability
    av = records(c, "pAvailability")
    if not av.empty:
        acol = av.columns[0]
        amin = av.groupby(acol, observed=True)["value"].min()
        mr = g.get("MinGenShareAllHours", pd.Series(dtype=float)).dropna()
        over = [(x, round(v, 3), round(amin[x], 3)) for x, v in mr.items() if v > 0 and x in amin.index
                and v > amin[x] + 1e-9 and status.get(x) in (1, 2, 3)]
        test(not over, "must-run at or below the lowest quarterly availability on %d rows" % (mr > 0).sum(),
             "must-run above availability: %s" % over[:5])
    # 5. candidates that state a capacity but can never be built
    cand = [x for x in g.index if status.get(x) == 3 and (g.loc[x].get("Capacity") or 0) > 0
            and not (g.loc[x].get("BuildLimitperYear") or 0) > 0]
    test(not cand, "every candidate with a capacity has a build limit", "candidates without build limit: %s" % cand[:8])
    # 6. storage
    sd = records(c, "pStorageDataInput")
    if not sd.empty:
        sh = [x for x in sd.columns if x.endswith("Header")][0]
        s = wide(sd, sh)
        bat_c = [x for x in s.index if "_BESS_Cand" in str(x)]
        bad_b = [x for x in bat_c if not (s.loc[x].get("CapacityMWh") or 0) > 0]
        test(bat_c and not bad_b, "%d Turkish battery candidates with an energy cap (CapacityMWh > 0)" % len(bat_c),
             "battery candidates without energy cap: %s" % (bad_b or "none found"))
    # 7. committed and forced asset costs
    nt = records(c, "pNewTransmission")
    if not nt.empty:
        ncol = [x for x in nt.columns if x.endswith("Header")]
        txt = nt.astype(str)
        has_direct = ((txt.iloc[:, 0] == "CenterAna") & (txt.iloc[:, 1] == "Trakia")).any()
        has_ctn = ((txt.iloc[:, 0] == "Georgia") & (txt.iloc[:, 1] == "Armenia")).any()
        test(has_direct and has_ctn, "cost rows of DIRECT and CTN present in pNewTransmission",
             "pNewTransmission: DIRECT %s, CTN %s" % (has_direct, has_ctn))
    # 8. spinning reserve cost 0 for every unit (an explicit 0 has no record, or a -0.0 one)
    rc_bad = []
    for name in ("pGenDataInput", "pStorageDataInput"):
        d = records(c, name)
        if d.empty:
            continue
        h = [x for x in d.columns if x.endswith("Header")][0]
        r = d[(d[h].astype(str) == "ReserveCost") & (d["value"].abs() > 1e-9)]
        rc_bad += ["%s %s" % (a, v) for a, v in zip(r.iloc[:, 0].astype(str), r["value"])]
    test(not rc_bad, "spinning reserve cost 0 for every generator and storage unit (%d units)" % len(g.index),
         "ReserveCost not 0: %s" % rc_bad[:5])
    # 9. 2025 gas price of Romania, Bulgaria and Hungary (observed 36 EUR/MWh plus CO2) and calibrated biomass
    fp = records(c, "pFuelPrice")
    if not fp.empty:
        t = fp.astype({fp.columns[0]: str, fp.columns[1]: str, fp.columns[2]: str})
        g25 = {r[t.columns[0]]: r["value"] for _, r in t.iterrows()
               if r[t.columns[1]] == "Gas" and r[t.columns[2]] == "2025"
               and r[t.columns[0]] in ("Romania", "Bulgaria", "Hungary")}
        test(len(g25) == 3 and all(abs(v - 15.4799) < 1e-3 for v in g25.values()),
             "2025 gas of Romania, Bulgaria and Hungary at 15.48 $/MMBtu with CO2 (observed 36 EUR/MWh)",
             "2025 gas price off: %s" % g25)
    if not av.empty and "Hungary_AGG_Biomass" in set(av[acol].astype(str)):
        hb = av[(av[acol].astype(str) == "Hungary_AGG_Biomass") & (av.iloc[:, 1].astype(str) == "2025")]["value"]
        test(len(hb) and abs(hb.mean() - 0.4423) < 1e-3, "Hungarian biomass availability %.4f (2025 output = Ember "
             "2.40 TWh)" % hb.mean(), "Hungarian biomass availability %s" % list(hb.round(4)))
    # 10. carbon content
    cc = records(c, "pFuelCarbonContent")
    if not cc.empty:
        cmap = dict(zip(cc.iloc[:, 0].astype(str), cc["value"]))
        bad_c = {k: cmap.get(k) for k, v in CARBON.items() if abs((cmap.get(k) or 0) - v) > 1e-6}
        test(not bad_c, "carbon content on the gross basis: gas %s, geothermal %s" % (cmap.get("Gas"),
                                                                                    cmap.get("Geothermal")),
             "carbon content off: %s" % bad_c)
    return oks, fails


def main():
    total = 0
    for p in sys.argv[1:]:
        oks, fails = check(p)
        print("==", p)
        for o in oks:
            print("   ok  ", o)
        for f in fails:
            print("   FAIL", f)
        total += len(fails)
    print("RESULT:", "PASS" if not total else "FAIL (%d)" % total)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
