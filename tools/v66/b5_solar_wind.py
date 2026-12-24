"""Step 5, solar and wind: five rows of the rerun table of 24 December 2026.

Türkiye
  "Wind": onshore level by zone on the 28 days (pHours weighted), Ninja shape kept, capped at 1 with the
      factor set so that the mean after the cap equals the target; offshore at the Global Wind Atlas level of
      the coast site x 0.86 on the Ninja shape of the coastal zone.
  "Solar and wind zone limits (line 5a)": yearly build limit and total room (candidate Capacity) by zone,
      slide 602.
Common
  "Solar PV, committed rows and build limits outside Türkiye" (Data/regional_solar/SOLAR_LIMITS_RECO.md).
  "Solar seasons (line 38 reopened)": one factor per quarter on the PV rows of the profile, so that each
      quarter's share of the yearly PV energy equals the Global Solar Atlas share, yearly energy kept, hours
      capped at 1 with the quarter energy kept.
  "Wind build limits outside Türkiye": committed rows at their real commissioning year, two generic rows per
      country (one from 2026 at the near-term pace, one from 2031 adding the difference).

Profiles are handled by hour label (t01 to t24) in the csv files, never by position. Generator rows come from
the table handed over by the earlier blocks (fleet changes of b3 and b4 included); new rows copy a similar row
and its entries in the custom availability and capex trajectory files.
"""
import csv
import json

import numpy as np
import pandas as pd

from v66.api import fmt, num

STEP = 5
ROWS = [
    "Wind",
    "Solar and wind zone limits (line 5a)",
    "Solar PV, committed rows and build limits outside Türkiye",
    "Solar seasons (line 38 reopened)",
    "Wind build limits outside Türkiye",
]
R_WIND, R_5A, R_SOLAR, R_SEASONS, R_WINDLIM = ROWS

HOURS = ["t%02d" % i for i in range(1, 25)]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
TR = ["Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"]

# ---------------------------------------------------------------------------------------------------------
# Sources (files of the other sessions, read at the build)
WIND_TARGETS = "deck_generators/8611614f/wind_dig/rerun_values.json"       # wind_rerun_values.py, 23 Dec
GWA_SITES = "deck_generators/9c712bd7/wind_topo/out/gwa_cf_sites.csv"      # gwa_cf.py, 24 Dec
PV_FACTORS = "deck_generators/9c712bd7/solar_topo/out/pv_quarter_factors.json"  # solar_zone_seasons.py
SOLAR_RECO = "Data/regional_solar/SOLAR_LIMITS_RECO.md"
WIND_RESEARCH = "deck_generators/9c712bd7/wind_topo/limits"

# Values as printed in the rerun table, used to guard the source files against later edits
SPEC_WIND_PCT = {"Trakia": 36, "NorthWest": 32, "WestAna": 38, "WestMed": 30, "CenterAna": 33,
                 "CenterBlack": 27, "EastMed": 33, "SouthEast": 23, "EastAna": 24}
SPEC_PV_FACTORS = {
    "Trakia": (1.04, 1.02, 1.02, 0.89), "NorthWest": (0.85, 1.16, 0.98, 0.98),
    "WestAna": (0.88, 0.99, 1.09, 1.02), "WestMed": (0.89, 1.08, 1.04, 0.97),
    "CenterAna": (0.86, 1.23, 0.97, 0.94), "CenterBlack": (0.89, 1.18, 0.94, 0.99),
    "EastMed": (0.91, 1.15, 1.02, 0.89), "SouthEast": (0.81, 1.08, 1.07, 1.01),
    "EastAna": (0.81, 1.06, 1.14, 0.94), "Romania": (1.17, 1.08, 0.94, 0.84),
    "Bulgaria": (0.88, 1.04, 1.09, 0.94), "Hungary": (1.09, 1.19, 0.96, 0.73),
    "Georgia": (0.81, 1.02, 1.01, 1.23), "Armenia": (0.92, 1.08, 1.10, 0.85),
    "AzerbaijanMain": (1.09, 1.06, 1.03, 0.81)}
# Global Solar Atlas quarter shares (percent) of the six other countries, solar_zone_seasons.py (OTHERS)
ATLAS_OTHERS = {"Romania": (20, 32, 32, 17), "Bulgaria": (20, 31, 32, 17), "Hungary": (19, 33, 32, 15),
                "Georgia": (19, 30, 32, 19), "Armenia": (20, 29, 32, 19), "AzerbaijanMain": (20, 30, 31, 19)}
# PV zones without a factor of their own: the zone carries an exact copy of its country's profile
PV_KEY = {"Nakhchivan": "AzerbaijanMain", "GEC_AZ": "AzerbaijanMain", "GEC_GE": "Georgia"}

# Turkish zones with offshore wind plants (Offshore_Trakia_*, Offshore_NorthWest*, Offshore_WestAna_*)
OFFSHORE_ZONES = ["Trakia", "NorthWest", "WestAna"]

# Line 5a, slide 602: (solar MW a year, onshore wind MW a year, solar room MW, wind room MW)
LINE5A = {"Trakia": (160, 170, 3700, 3900), "NorthWest": (470, 0, 5300, 0),
          "WestAna": (240, 450, 4200, 8000), "WestMed": (370, 120, 6000, 2000),
          "CenterAna": (1090, 190, 25100, 4500), "CenterBlack": (500, 270, 10900, 6200),
          "EastMed": (150, 150, 3200, 3500), "SouthEast": (1010, 250, 19200, 4900),
          "EastAna": (710, 300, 17900, 8000)}

# ---------------------------------------------------------------------------------------------------------
# Generator rows outside Türkiye. Edits of existing rows: name -> (row, {column: value}, source)
EDITS = {
    # solar, Romania
    "Generic Solar Fixed": (R_SOLAR, {"BuildLimitperYear": 500},
                            "Romanian generic PV limit from 1,020 to 500 MW a year (%s)" % SOLAR_RECO),
    "Romania_PV_2026": (R_SOLAR, {"StYr": 2026}, "built in 2026, carried in 2025 (%s)" % SOLAR_RECO),
    "PV_INECP_1": (R_SOLAR, {"StYr": 2026}, "built in 2026, carried in 2025 (%s)" % SOLAR_RECO),
    "PV_INECP_2": (R_SOLAR, {"StYr": 2026}, "built in 2026, carried in 2025 (%s)" % SOLAR_RECO),
    # solar, Bulgaria
    "Bulgaria_AGG_PV_2026": (R_SOLAR, {"Capacity": 1060, "StYr": 2026},
                             "717 MW block replaced by the 2026 additions, 1,060 MW, about 7.5 GW at the end "
                             "of 2026 against 6.44 GW in the 2025 stock (%s)" % SOLAR_RECO),
    "Generic_Solar_Bulgaria": (R_SOLAR, {"BuildLimitperYear": 470},
                               "Bulgarian generic PV limit from 390 to 470 MW a year (%s)" % SOLAR_RECO),
    # solar, Hungary
    "Generic_Solar_Hungary": (R_SOLAR, {"BuildLimitperYear": 400},
                              "Hungarian generic PV limit from 300 to 400 MW a year (%s)" % SOLAR_RECO),
    # solar, Azerbaijan
    "Azerbaijan_Bilasuvar_PV": (R_SOLAR, {"StYr": 2026}, "real commissioning year, 445 MW inaugurated on "
                                "24 Dec 2026 (%s)" % SOLAR_RECO),
    "Azerbaijan_Shafag_Solar_Plant_PV": (R_SOLAR, {"StYr": 2027}, "real commissioning year (%s)" % SOLAR_RECO),
    "Azerbaijan_Jabrayil_PV": (R_SOLAR, {"StYr": 2027}, "real commissioning year, Shams 50 MW plus Ufuq "
                               "50 MW (%s)" % SOLAR_RECO),
    "Azerbaijan_Neftchala_PV": (R_SOLAR, {"StYr": 2028}, "real commissioning year, financial close Sep 2026 "
                                "(%s)" % SOLAR_RECO),
    "AzerbaijanMain_PV_Generic": (R_SOLAR, {"BuildLimitperYear": 175},
                                  "mainland generic PV limit from 145 to 175 MW a year (%s)" % SOLAR_RECO),
    "Nakhchivan_Solar_PV": (R_SOLAR, {"Capacity": 39}, "existing Nakhchivan PV from 20 to 39 MW (Nakhchivan "
                            "SPP 22, Sharur 11, Kangarli 5, Julfa 1; %s)" % SOLAR_RECO),
    "Nakhchivan_PV_Generic": (R_SOLAR, {"BuildLimitperYear": 30},
                              "Nakhchivan generic PV limit from 145 to 30 MW a year (%s)" % SOLAR_RECO),
    # wind, near-term generic rows (from 2026)
    "Generic_Wind_Bulgaria": (R_WINDLIM, {"BuildLimitperYear": 90},
                              "near-term generic onshore limit from 220 to 90 MW a year from 2026 (%s/"
                              "research_BG_HU.md)" % WIND_RESEARCH),
    "Generic_Wind_Hungary": (R_WINDLIM, {"BuildLimitperYear": 35},
                             "near-term generic onshore limit from 110 to 35 MW a year from 2026 (%s/"
                             "research_BG_HU.md)" % WIND_RESEARCH),
}

# New rows: (name, template, row, {column: value}, source). RetrYr = StYr + Life of the template (25 if blank).
RO_PV = "TEL contract list, MW AC; %s" % SOLAR_RECO
RO_WIND = "%s/research_RO.md" % WIND_RESEARCH
NEW_ROWS = [
    # solar, Romania: committed, under construction and financed
    ("Romania_PV_CorbiiMari_2027", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 217.2}, "Corbii Mari, %s" % RO_PV),
    ("Romania_PV_Butimanu_2027", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 222.7}, "Butimanu, %s" % RO_PV),
    ("Romania_PV_Ogrezeni_2027", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 534.3}, "Ogrezeni, %s" % RO_PV),
    ("Romania_PV_OMVPetrom_CEOltenia_2027", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 403}, "OMV Petrom and CE Oltenia, %s" % RO_PV),
    ("Romania_PV_Scatec_2027", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 190}, "Scatec, %s" % RO_PV),
    ("Romania_PV_Parau2_2028", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2028, "Capacity": 293.9}, "Parau 2, %s" % RO_PV),
    ("Romania_PV_Dama_2028", "Generic Solar Fixed", R_SOLAR,
     {"Status": 2, "StYr": 2028, "Capacity": 1043.7}, "Dama, %s" % RO_PV),
    ("Romania_Rooftop_PV_2026", "Romania_Rooftop_PV", R_SOLAR,
     {"Status": 2, "StYr": 2026, "Capacity": 800},
     "rooftop tranche installed in 2026: Romania_Rooftop_PV (3,900 MW) is the mid 2026 level, ANRE 4,470 MW "
     "on 1 Nov 2026, about 4.7 GW at the end of 2026 (%s)" % SOLAR_RECO),
    # solar, Hungary
    ("Hungary_PV_Com2026", "Generic_Solar_Hungary", R_SOLAR,
     {"Status": 2, "StYr": 2026, "Capacity": 517},
     "2026 additions, 161 MW utility plus 356 MW rooftop (MAVIR to 1 Dec 2026; %s)" % SOLAR_RECO),
    ("Hungary_PV_Heves_2027", "Generic_Solar_Hungary", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 249.6},
     "Heves, 249.6 MW AC (450 MWp), under construction, first units by May 2027 (%s)" % SOLAR_RECO),
    # solar, Georgia: existing utility PV
    ("Georgia_PV_Exist2025", "Georgia_PV_Cand", R_SOLAR,
     {"Status": 1, "StYr": 2025, "Capacity": 11},
     "six small grid-connected plants, 11 MW (GNERC 2026 balance; %s)" % SOLAR_RECO),
    # solar, Armenia
    ("Armenia_PV_Com2026", "Armenia_PV_Cand", R_SOLAR,
     {"Status": 2, "StYr": 2026, "Capacity": 60},
     "licensed small plants built in 2026, 60 MW (%s)" % SOLAR_RECO),
    # solar, Nakhchivan (template without the 0.17 custom availability of Nakhchivan_Solar_PV)
    ("Nakhchivan_PV_Shams1_2027", "Nakhchivan_PV_Generic", R_SOLAR,
     {"Status": 2, "StYr": 2027, "Capacity": 25},
     "Shams 1, 25 MW, under construction (%s)" % SOLAR_RECO),
    # wind, Romania: the CfD cohort, 2,675 MW over three rounds, commissioning 2026 to 2029, split by year
    ("Romania_Wind_Com2026", "Wind_INECP_1", R_WINDLIM,
     {"Status": 2, "StYr": 2026, "Capacity": 490},
     "commissioned in 2026: Transelectrica licensed 3,136 MW on 1 Jan 2026 and 3,626 MW on 1 Jan 2027 "
     "(VIFOR 1, Green Breeze, Urleasca, Pecineaga; %s)" % RO_WIND),
    ("Romania_Wind_Com2027", "Wind_INECP_1", R_WINDLIM,
     {"Status": 2, "StYr": 2027, "Capacity": 1163.1},
     "under construction or financed, commissioning 2027: VIFOR 2 269, Ialomita Nord 253.1, Gura Vaii 50, "
     "Podu Turcului 100, Poiana 155, Frumusita 66, Vector 24, Pecineaga NE 48, Scanteiesti 96, Vacareni 102 "
     "(date not found, taken with 2027) (%s)" % RO_WIND),
    ("Romania_Wind_Com2028", "Wind_INECP_1", R_WINDLIM,
     {"Status": 2, "StYr": 2028, "Capacity": 729.4},
     "Pestera II 392 (financed, 2028) plus 337.4 MW, the rest of the 2,675 MW CfD cohort awarded with a "
     "contractual commissioning date by 2028 (%s)" % RO_WIND),
    ("Romania_Wind_Com2029", "Wind_INECP_1", R_WINDLIM,
     {"Status": 2, "StYr": 2029, "Capacity": 292.5},
     "Dunarea East, construction from Nov 2026, early 2029 (%s)" % RO_WIND),
    # wind, Bulgaria
    ("Bulgaria_Strazhitsa_Wind", "Bulgaria_Tenevo_wind_farm_Wind", R_WINDLIM,
     {"Status": 2, "StYr": 2027, "Capacity": 70},
     "Strazhitsa, financed, 11 Vestas V162 ordered, Q2 to Q4 2027 (%s/research_BG_HU.md)" % WIND_RESEARCH),
    ("Generic_Wind_Bulgaria_2031", "Generic_Wind_Bulgaria", R_WINDLIM,
     {"StYr": 2031, "BuildLimitperYear": 110},
     "second generic row from 2031, +110 MW a year, 200 MW a year in total from 2031 (%s/research_BG_HU.md)"
     % WIND_RESEARCH),
    # wind, Hungary
    ("Hungary_Vadosfa_Wind", "Generic_Wind_Hungary", R_WINDLIM,
     {"Status": 2, "StYr": 2030, "Capacity": 196},
     "Vadosfa, 196 MW grid right to end 2029, committed in 2030 (%s/research_BG_HU.md)" % WIND_RESEARCH),
    ("Generic_Wind_Hungary_2031", "Generic_Wind_Hungary", R_WINDLIM,
     {"StYr": 2031, "BuildLimitperYear": 265},
     "second generic row from 2031, +265 MW a year, 300 MW a year in total from 2031 (%s/research_BG_HU.md)"
     % WIND_RESEARCH),
]

REMOVE = {
    "Bulgaria_Tsenovo_solar_farm_PV": (R_SOLAR, "candidate already in service since Oct 2024 (%s)" % SOLAR_RECO),
    "Bulgaria_Belozem_solar_farm_PV": (R_SOLAR, "candidate already in service (Belozem Solar Park 2, Sep 2025; "
                                                "%s)" % SOLAR_RECO),
    "Bulgaria_Ogosta_solar_farm_PV": (R_SOLAR, "candidate shelved (%s)" % SOLAR_RECO),
    "Wind_INECP_1": (R_WINDLIM, "generic INECP row of 2030 replaced by the committed CfD cohort (%s)" % RO_WIND),
    "Wind_INECP_2": (R_WINDLIM, "generic INECP row of 2030 replaced by the committed CfD cohort (%s)" % RO_WIND),
}

# Romanian generic onshore wind: nine inert classes (same profile, availability and capex). The row from 2026
# keeps the near-term pace; the classes from 2031 with a capacity share the difference to the 2031 pace.
RO_GENERIC_PREFIX = "Generic Onshore Wind"
RO_NEAR_ROW = "Generic Onshore WindHigh2_2026"
RO_PACE_2031 = 500.0

# Expected totals for the checks
COMMITTED_NEW = {"Romania PV": 2904.8 + 800, "Hungary PV": 517 + 249.6, "Armenia PV": 60, "Nakhchivan PV": 25,
                 "Romania wind": 2675.0, "Bulgaria wind": 70, "Hungary wind": 196}
GENERIC_PV = {"Generic Solar Fixed": 500, "Generic_Solar_Bulgaria": 470, "Generic_Solar_Hungary": 400,
              "Georgia_PV_Cand": 140, "Armenia_PV_Cand": 100, "AzerbaijanMain_PV_Generic": 175,
              "Nakhchivan_PV_Generic": 30}


# ---------------------------------------------------------------------------------------------------------
# Source files
def _wind_targets(ctx):
    d = json.load(open(ctx.blacksea(WIND_TARGETS), encoding="utf-8"))["zones"]
    out = {}
    for z in TR:
        t = float(d[z]["target"])
        if int(round(100 * t)) != SPEC_WIND_PCT[z]:
            raise ValueError("%s: target of %s is %.4f, the rerun table says %d %%" % (WIND_TARGETS, z, t,
                                                                                       SPEC_WIND_PCT[z]))
        out[z] = (t, float(d[z]["factor"]))
    return out


def _offshore_level(ctx):
    with open(ctx.blacksea(GWA_SITES), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["iso"] == "TUR"]
    if len(rows) != 1:
        raise ValueError("%s: no single TUR row" % GWA_SITES)
    r = rows[0]
    v, raw = float(r["x 0.86"]), float(r["GWA IEC1 sea mean"])
    if not 0.37 <= v <= 0.39:
        raise ValueError("%s: Turkish offshore level %.4f, expected about 0.38" % (GWA_SITES, v))
    return v, raw, r["sea area"]


def _pv_factors(ctx):
    d = json.load(open(ctx.blacksea(PV_FACTORS), encoding="utf-8"))
    for z, spec in SPEC_PV_FACTORS.items():
        got = d[z]
        if len(got) != 4 or any(abs(g - s) > 0.005 + 1e-9 for g, s in zip(got, spec)):
            raise ValueError("%s: factors of %s %s differ from the rerun table %s" % (PV_FACTORS, z, got, spec))
    return {z: np.array(v, dtype=float) for z, v in d.items()}


def _hours(ctx):
    rel = ctx.files.get("pHours", "pHours.csv")
    h = ctx.source(rel)
    qc, dc = h.columns[0], h.columns[1]
    missing = [t for t in HOURS if t not in h.columns]
    if missing:
        raise ValueError("%s: hour labels missing %s" % (rel, missing))
    return {(r[qc], r[dc]): np.array([num(r[t]) for t in HOURS], dtype=float) for _, r in h.iterrows()}


# ---------------------------------------------------------------------------------------------------------
# Profile helpers (by label)
def _cols(df):
    zc, tc, sc, dc = df.columns[:4]
    missing = [t for t in HOURS if t not in df.columns]
    if missing:
        raise ValueError("pVREProfile: hour labels missing %s" % missing)
    return zc, tc, sc, dc


def _block(df, zone, tech, H):
    zc, tc, sc, dc = _cols(df)
    idx = list(df.index[(df[zc] == zone) & (df[tc] == tech)])
    p = np.array([[num(df.at[i, t]) for t in HOURS] for i in idx], dtype=float)
    w = np.array([H[(df.at[i, sc], df.at[i, dc])] for i in idx], dtype=float)
    q = np.array([QUARTERS.index(df.at[i, sc]) for i in idx])
    return idx, p, w, q


def _solve(p, w, energy):
    """k >= 0 such that sum(w * min(1, k p)) = energy (monotone in k, bisection to machine precision)."""
    f = lambda k: float((w * np.minimum(1.0, k * p)).sum())
    if energy <= 0:
        return 0.0
    if f(1e9) < energy * (1 - 1e-12):
        raise ValueError("target energy above the hours with output")
    lo, hi = 0.0, 1.0
    while f(hi) < energy:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < energy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _write(df, idx, new):
    for r, i in enumerate(idx):
        for j, t in enumerate(HOURS):
            old = num(df.at[i, t])
            v = float(new[r, j])
            if old is None or abs(v - old) > 1e-12:
                df.at[i, t] = fmt(v)


def _cf(p, w):
    return float((w * p).sum() / w.sum())


def _shares(p, w, q):
    e = np.array([(w[q == k] * p[q == k]).sum() for k in range(4)])
    return e / e.sum()


def _profile(df, ctx, rel):
    df = df.copy()
    H = _hours(ctx)
    zc, tc, sc, dc = _cols(df)

    # Türkiye, onshore level by zone; offshore on the original onshore shape of the coastal zone
    targets = _wind_targets(ctx)
    off, off_raw, off_area = _offshore_level(ctx)
    shapes = {}
    for z in TR:
        idx, p, w, q = _block(df, z, "OnshoreWind", H)
        if len(idx) != 28:
            raise ValueError("pVREProfile: %d OnshoreWind rows for %s, expected 28" % (len(idx), z))
        shapes[z] = (p, w)
        target, k_json = targets[z]
        k = _solve(p, w, target * w.sum())
        new = np.minimum(1.0, k * p)
        _write(df, idx, new)
        capped = float((w * (k * p >= 1.0)).sum() / w.sum())
        ctx.note(R_WIND, "pVREProfile", rel,
                 "%s onshore wind: capacity factor on the 28 days %.1f %% to %.2f %% (observed 2025 level raised "
                 "to the 2019 to 2025 national mean, %s), factor %.4f on the Ninja shape (rerun_values.json "
                 "%.4f), %.1f %% of hours capped at 1" % (z, 100 * _cf(p, w), 100 * target, WIND_TARGETS, k,
                                                         k_json, 100 * capped))
    for z in OFFSHORE_ZONES:
        idx, p0, w0, q0 = _block(df, z, "OffshoreWind", H)
        if len(idx) != 28:
            raise ValueError("pVREProfile: %d OffshoreWind rows for %s, expected 28" % (len(idx), z))
        p, w = shapes[z]
        k = _solve(p, w, off * w.sum())
        _write(df, idx, np.minimum(1.0, k * p))
        capped = float((w * (k * p >= 1.0)).sum() / w.sum())
        ctx.note(R_WIND, "pVREProfile", rel,
                 "%s offshore wind: capacity factor %.1f %% to %.2f %% = Global Wind Atlas IEC1 sea mean %.3f "
                 "x 0.86 at the coast site computed for Türkiye (%s, %s), on the Ninja onshore shape of the "
                 "zone, factor %.4f, %.1f %% of hours capped at 1" % (z, 100 * _cf(p0, w0), 100 * off, off_raw,
                                                                     off_area, GWA_SITES, k, 100 * capped))

    # Solar seasons, every PV zone of the profile
    factors = _pv_factors(ctx)
    zones = list(dict.fromkeys(df.loc[df[tc] == "PV", zc]))
    for z in zones:
        key = PV_KEY.get(z, z)
        if key not in factors:
            raise ValueError("pVREProfile: no quarter factors for PV zone %s" % z)
        idx, p, w, q = _block(df, z, "PV", H)
        if len(idx) != 28:
            raise ValueError("pVREProfile: %d PV rows for %s, expected 28" % (len(idx), z))
        m = _shares(p, w, q)
        s = factors[key] * m
        s = s / s.sum()
        year = float((w * p).sum())
        new = p.copy()
        ks, caps = [], []
        for k in range(4):
            rows = q == k
            kq = _solve(p[rows], w[rows], s[k] * year)
            new[rows] = np.minimum(1.0, kq * p[rows])
            ks.append(kq)
            caps.append(float((w[rows] * (kq * p[rows] >= 1.0)).sum() / w[rows].sum()))
        _write(df, idx, new)
        src = "factors of %s, " % key if key != z else ""
        ctx.note(R_SEASONS, "pVREProfile", rel,
                 "%s PV: quarter shares %s %% to %s %% (Global Solar Atlas, %s%s), quarter factors %s after the "
                 "cap at 1 (hours capped %s %%), yearly capacity factor kept at %.2f %%"
                 % (z, " / ".join("%.1f" % (100 * x) for x in m), " / ".join("%.1f" % (100 * x) for x in s),
                    src, PV_FACTORS, " / ".join("%.4f" % x for x in ks),
                    " / ".join("%.1f" % (100 * x) for x in caps), 100 * _cf(p, w)))
    return df


# ---------------------------------------------------------------------------------------------------------
# Generator table
def _find(df, name):
    hits = list(df.index[df[df.columns[0]] == name])
    if len(hits) != 1:
        raise ValueError("pGenDataInput: %d rows named %s" % (len(hits), name))
    return hits[0]


def _candidate(df, zone, tech):
    hits = list(df.index[(df["z"] == zone) & (df["tech"] == tech) & (df["Status"].str.strip() == "3")])
    if len(hits) != 1:
        raise ValueError("pGenDataInput: %d candidate %s rows in %s, expected 1" % (len(hits), tech, zone))
    return hits[0]


def _set(df, i, col, value):
    df.at[i, col] = fmt(value) if isinstance(value, (int, float)) else str(value)


def _gen(df, ctx, rel):
    df = df.copy()
    gcol = df.columns[0]

    # Line 5a: Turkish PV and onshore wind candidates
    for z in TR:
        sl, wl, sr, wr = LINE5A[z]
        i = _candidate(df, z, "PV")
        old = (df.at[i, "BuildLimitperYear"], df.at[i, "Capacity"])
        _set(df, i, "BuildLimitperYear", sl)
        _set(df, i, "Capacity", sr)
        ctx.note(R_5A, "pGenDataInput", rel, "%s: yearly limit %s to %s MW, total room (Capacity) %s to %s MW "
                 "(slide 602)" % (df.at[i, gcol], old[0], fmt(sl), old[1], fmt(sr)))
        i = _candidate(df, z, "OnshoreWind")
        old = (df.at[i, "BuildLimitperYear"], df.at[i, "Capacity"])
        _set(df, i, "BuildLimitperYear", wl)
        _set(df, i, "Capacity", wr)
        if wl == 0 and wr == 0:
            _set(df, i, "Status", 0)
            ctx.note(R_5A, "pGenDataInput", rel, "%s: no room left for new onshore wind (slide 602), candidate "
                     "closed: Status 0, yearly limit %s to 0, Capacity %s to 0" % (df.at[i, gcol], old[0], old[1]))
        else:
            ctx.note(R_5A, "pGenDataInput", rel, "%s: yearly limit %s to %s MW, total room (Capacity) %s to %s "
                     "MW (slide 602)" % (df.at[i, gcol], old[0], fmt(wl), old[1], fmt(wr)))

    # Edits of existing rows outside Türkiye
    for name, (row, values, src) in EDITS.items():
        i = _find(df, name)
        parts = []
        for col, v in values.items():
            if num(df.at[i, col]) == float(v):
                parts.append("%s %s (already in the two-year file)" % (col, fmt(v)))
            else:
                parts.append("%s %s to %s" % (col, df.at[i, col] or "blank", fmt(v)))
            _set(df, i, col, v)
        ctx.note(row, "pGenDataInput", rel, "%s: %s; %s" % (name, ", ".join(parts), src))

    # Romanian generic onshore wind: 500 MW a year from 2031
    ro = df[(df["z"] == "Romania") & (df["tech"] == "OnshoreWind") & (df["Status"].str.strip() == "3")
            & df[gcol].str.startswith(RO_GENERIC_PREFIX)]
    near = _find(df, RO_NEAR_ROW)
    near_lim = num(df.at[near, "BuildLimitperYear"])
    late = [i for i in ro.index if num(df.at[i, "StYr"]) == 2031 and (num(df.at[i, "Capacity"]) or 0) > 0]
    if not late or near_lim is None:
        raise ValueError("pGenDataInput: Romanian generic onshore rows not found")
    share = RO_PACE_2031 - near_lim
    each = round(share / len(late), 6)
    for n, i in enumerate(late):
        old = df.at[i, "BuildLimitperYear"]
        lim = each if n < len(late) - 1 else round(share - each * (len(late) - 1), 6)
        _set(df, i, "BuildLimitperYear", lim)
        ctx.note(R_WINDLIM, "pGenDataInput", rel,
                 "%s: yearly limit %s to %s MW from 2031 (the %d inert 2031 classes share %s MW a year; with %s "
                 "MW a year of %s from 2026, 500 MW a year in total from 2031; %s)"
                 % (df.at[i, gcol], old, fmt(lim), len(late), fmt(share), fmt(near_lim), RO_NEAR_ROW, RO_WIND))

    # New rows, inserted after their template; removed rows dropped
    names = set(df[gcol])
    for name, *_ in NEW_ROWS:
        if name in names:
            raise ValueError("pGenDataInput: new row %s already present" % name)
    after = {}
    for name, tpl, row, values, src in NEW_ROWS:
        i = _find(df, tpl)
        r = df.loc[i].copy()
        r[gcol] = name
        for col, v in values.items():
            r[col] = fmt(v) if isinstance(v, (int, float)) else str(v)
        if "Capacity" in values and "BuildLimitperYear" not in values:
            r["BuildLimitperYear"] = fmt(values["Capacity"])
        life = num(r["Life"]) or 25
        r["RetrYr"] = fmt(num(r["StYr"]) + life)
        after.setdefault(i, []).append(r)
        status = {"1": "existing", "2": "committed", "3": "candidate"}[r["Status"]]
        ctx.note(row, "pGenDataInput", rel, "%s: new %s row, %s MW, StYr %s, yearly limit %s, copy of %s; %s"
                 % (name, status, r["Capacity"], r["StYr"], r["BuildLimitperYear"], tpl, src))
    for name, (row, src) in REMOVE.items():
        i = _find(df, name)
        ctx.note(row, "pGenDataInput", rel, "%s (%s MW, Status %s) removed: %s" % (name, df.at[i, "Capacity"],
                                                                                  df.at[i, "Status"], src))
    rows = []
    for i in df.index:
        if df.at[i, gcol] not in REMOVE:
            rows.append(list(df.loc[i].values))
        rows.extend(list(r.values) for r in after.get(i, []))
    return pd.DataFrame(rows, columns=df.columns)


def _aux(df, ctx, param, rel):
    """Custom availability and capex trajectory files, keyed by generator: copy the template's entry for each
    new row, drop the entries of removed rows."""
    gcol = df.columns[0]
    keys = list(df[gcol])
    changed = False
    rows = []
    templates = {}
    for name, tpl, row, values, src in NEW_ROWS:
        templates.setdefault(tpl, []).append((name, row))
    for i in df.index:
        g = df.at[i, gcol]
        if g in REMOVE:
            ctx.note(REMOVE[g][0], param, rel, "%s: entry removed with the generator" % g)
            changed = True
        else:
            rows.append(list(df.loc[i].values))
        for name, row in templates.get(g, []):
            if name in keys:
                continue
            r = list(df.loc[i].values)
            r[0] = name
            rows.append(r)
            ctx.note(row, param, rel, "%s: entry copied from %s (first values %s)"
                     % (name, g, ", ".join(df.loc[i].values[1:5])))
            changed = True
    if not changed:
        return None
    return pd.DataFrame(rows, columns=df.columns)


def transform(param, rel, df, ctx):
    if param == "pVREProfile":
        return _profile(df, ctx, rel)
    if param == "pGenDataInput":
        return _gen(df, ctx, rel)
    if param in ("pAvailability", "pCapexTrajectories"):
        return _aux(df, ctx, param, rel)
    return None


# ---------------------------------------------------------------------------------------------------------
# Checks on the final tables of one column
def checks(final, ctx):
    fails = []
    gen, prof, av = final.get("pGenDataInput"), final.get("pVREProfile"), final.get("pAvailability")
    avd = final.get("pAvailabilityDefault")
    if gen is None or prof is None:
        return ["pGenDataInput or pVREProfile missing"]
    gcol = gen.columns[0]
    G = gen.set_index(gcol)
    H = _hours(ctx)
    src_prof = ctx.source(ctx.files["pVREProfile"])
    zc, tc, sc, dc = _cols(prof)

    def cap(name):
        return num(G.at[name, "Capacity"]) or 0.0

    # --- Wind (Türkiye)
    targets = _wind_targets(ctx)
    off = _offshore_level(ctx)[0]
    bad, cfz = [], {}
    for z in TR:
        idx, p, w, q = _block(prof, z, "OnshoreWind", H)
        cfz[z] = _cf(p, w)
        if abs(cfz[z] - targets[z][0]) > 1e-5 or p.max() > 1 + 1e-9:
            bad.append("%s %.4f against %.4f, max %.3f" % (z, cfz[z], targets[z][0], p.max()))
    if bad:
        fails.append("Turkish onshore capacity factors off target: %s" % "; ".join(bad))
    else:
        ctx.check_note("Türkiye onshore wind, weighted capacity factor on the 28 days equals the target, max 1: "
                       + ", ".join("%s %.1f" % (z, 100 * cfz[z]) for z in TR) + " %")
    trw = gen[(gen["z"].isin(TR)) & (gen["tech"] == "OnshoreWind")]
    fleet = {}
    for _, r in trw.iterrows():
        st, y, c = r["Status"].strip(), num(r["StYr"]), num(r["Capacity"]) or 0.0
        if st in ("1", "2") and (y is None or y <= 2025):
            fleet[r["z"]] = fleet.get(r["z"], 0.0) + c
    nat = sum(cfz[z] * fleet.get(z, 0.0) for z in TR) / sum(fleet.values())
    if abs(nat - 0.344) > 0.01:
        fails.append("Turkish national onshore capacity factor %.1f %% at the 2025 fleet, expected about 34.4 %%"
                     % (100 * nat))
    else:
        ctx.check_note("Türkiye national onshore wind %.1f %% at the 2025 fleet of the table (%.0f MW), target "
                       "34.4 %% (2019 to 2025 mean)" % (100 * nat, sum(fleet.values())))
    bad = []
    for z in OFFSHORE_ZONES:
        idx, p, w, q = _block(prof, z, "OffshoreWind", H)
        c = _cf(p, w)
        if abs(c - off) > 1e-5 or p.max() > 1 + 1e-9:
            bad.append("%s %.4f" % (z, c))
    offz = set(gen.loc[(gen["z"].isin(TR)) & (gen["tech"] == "OffshoreWind")
                       & (gen["Capacity"].map(lambda x: (num(x) or 0) > 0)), "z"])
    if bad or not offz <= set(OFFSHORE_ZONES):
        fails.append("Turkish offshore profiles: %s; zones with offshore plants %s" % (bad, sorted(offz)))
    else:
        ctx.check_note("Türkiye offshore wind %.1f %% in %s (all zones with offshore plants), max 1"
                       % (100 * off, ", ".join(OFFSHORE_ZONES)))
    notone = []
    trwind = set(gen.loc[(gen["z"].isin(TR)) & gen["tech"].isin(["OnshoreWind", "OffshoreWind"]), gcol])
    if av is not None:
        for _, r in av.iterrows():
            if r[av.columns[0]] in trwind and any(abs((num(x) or 0) - 1) > 1e-9 for x in r.values[1:5]):
                notone.append(r[av.columns[0]])
    if avd is not None:
        for _, r in avd.iterrows():
            if r[avd.columns[0]] in TR and r[avd.columns[1]] in ("OnshoreWind", "OffshoreWind") \
                    and any(abs((num(x) or 0) - 1) > 1e-9 for x in r.values[3:7]):
                notone.append("default %s %s" % (r[avd.columns[0]], r[avd.columns[1]]))
    if notone:
        fails.append("Turkish wind availability not 1: %s" % notone[:10])
    else:
        ctx.check_note("Türkiye wind availability 1 (custom and default), so the profile is the output")

    # --- Line 5a
    bad, sp, sw = [], 0.0, 0.0
    for z in TR:
        sl, wl, sr, wr = LINE5A[z]
        rp = gen[(gen["z"] == z) & (gen["tech"] == "PV") & (gen["Status"].str.strip() == "3")]
        st = gen["Status"].str.strip()
        rw = gen[(gen["z"] == z) & (gen["tech"] == "OnshoreWind")
                 & ((st == "3") | ((st == "0") & gen[gcol].str.contains("Cand")))]
        if len(rp) != 1 or num(rp.iloc[0]["BuildLimitperYear"]) != sl or num(rp.iloc[0]["Capacity"]) != sr:
            bad.append("%s PV" % z)
        else:
            sp += sl
        if len(rw) != 1 or num(rw.iloc[0]["BuildLimitperYear"]) != wl or num(rw.iloc[0]["Capacity"]) != wr \
                or (wl == 0 and rw.iloc[0]["Status"].strip() != "0"):
            bad.append("%s wind" % z)
        else:
            sw += wl
    offl = sum(num(r["BuildLimitperYear"]) or 0 for _, r in gen.iterrows()
               if r["z"] in TR and r["tech"] == "OffshoreWind" and r["Status"].strip() == "3")
    if bad or abs(sp - 4700) > 1e-6 or abs(sw - 1900) > 1e-6:
        fails.append("line 5a limits: %s, PV %.0f, wind %.0f" % (bad, sp, sw))
    else:
        ctx.check_note("line 5a: nine Turkish PV and onshore candidates at the slide 602 limits and rooms; national "
                       "pace %.0f MW of PV and %.0f MW of onshore wind a year, offshore %.0f MW a year (unchanged), "
                       "NorthWest wind closed" % (sp, sw, offl))

    # --- Solar seasons
    factors = _pv_factors(ctx)
    bad, lines, worst = [], [], 0.0
    for z in list(dict.fromkeys(prof.loc[prof[tc] == "PV", zc])):
        key = PV_KEY.get(z, z)
        idx, p, w, q = _block(prof, z, "PV", H)
        idx0, p0, w0, q0 = _block(src_prof, z, "PV", H)
        m0 = _shares(p0, w0, q0)
        s = factors[key] * m0
        s = s / s.sum()
        m = _shares(p, w, q)
        dy = abs(_cf(p, w) - _cf(p0, w0))
        da = float(np.abs(m - s).max())
        do = float(np.abs(m - np.array(ATLAS_OTHERS[key]) / sum(ATLAS_OTHERS[key])).max()) \
            if key in ATLAS_OTHERS else 0.0
        worst = max(worst, do)
        if dy > 1e-5 or da > 1e-4 or do > 2e-4 or p.max() > 1 + 1e-9:
            bad.append("%s (yearly %.2g, atlas %.2g, published shares %.2g, max %.3f)" % (z, dy, da, do, p.max()))
        lines.append("%s %s" % (z, "/".join("%.1f" % (100 * x) for x in m)))
    if bad:
        fails.append("PV seasons: %s" % "; ".join(bad))
    else:
        ctx.check_note("PV seasons: yearly capacity factor by zone unchanged (within 1e-5), quarter shares equal to "
                       "the atlas (within 0.01 point; outside Türkiye within %.3f point of the published "
                       "percentages), max 1, shares Q1/Q2/Q3/Q4 %%: " % (100 * worst) + ", ".join(lines))

    # --- Solar outside Türkiye, and wind outside Türkiye
    zcmap = ctx.zone_country()
    missing = [n for n, *_ in NEW_ROWS if n not in G.index]
    present = [n for n in REMOVE if n in G.index]
    if missing or present:
        fails.append("rows missing %s, rows still present %s" % (missing, present))
    bad = []
    for name, tpl, row, values, src in NEW_ROWS + [(n, None, r, v, s) for n, (r, v, s) in EDITS.items()]:
        if name not in G.index:
            continue
        for col, v in values.items():
            if num(G.at[name, col]) != float(v):
                bad.append("%s %s %s" % (name, col, G.at[name, col]))
    if bad:
        fails.append("row values: %s" % bad)
    groups = {"Romania PV": ("Romania", "PV"), "Hungary PV": ("Hungary", "PV"), "Armenia PV": ("Armenia", "PV"),
              "Nakhchivan PV": ("Nakhchivan", "PV"), "Romania wind": ("Romania", "OnshoreWind"),
              "Bulgaria wind": ("Bulgaria", "OnshoreWind"), "Hungary wind": ("Hungary", "OnshoreWind")}
    got = {}
    for k, (z, t) in groups.items():
        got[k] = sum(cap(n) for n, tpl, row, values, src in NEW_ROWS
                     if n in G.index and G.at[n, "z"] == z and G.at[n, "tech"] == t
                     and G.at[n, "Status"].strip() == "2")
        if abs(got[k] - COMMITTED_NEW[k]) > 1e-6:
            fails.append("new committed %s %.1f MW, expected %.1f" % (k, got[k], COMMITTED_NEW[k]))
    ctx.check_note("new committed MW: " + ", ".join("%s %s" % (k, fmt(v)) for k, v in got.items())
                   + "; Bulgaria_AGG_PV_2026 %s MW; Georgia existing PV +%s MW; Nakhchivan existing %s MW"
                   % (fmt(cap("Bulgaria_AGG_PV_2026")), fmt(cap("Georgia_PV_Exist2025")),
                      fmt(cap("Nakhchivan_Solar_PV"))))
    # committed and existing MW by country and technology, StYr up to 2030
    by = {}
    for n, r in G.iterrows():
        if r["tech"] not in ("PV", "OnshoreWind") or zcmap.get(r["z"], r["z"]) == "Turkiye":
            continue
        st, y = r["Status"].strip(), num(r["StYr"])
        if st in ("1", "2") and (y is None or y <= 2030) and (num(r["RetrYr"]) or 9999) > 2030:
            key = (zcmap.get(r["z"], r["z"]), r["tech"])
            by[key] = by.get(key, 0.0) + (num(r["Capacity"]) or 0.0)
    ctx.check_note("existing plus committed MW in service in 2030 (StYr up to 2030): " + ", ".join(
        "%s %s %.0f" % (c, "PV" if t == "PV" else "wind", v) for (c, t), v in sorted(by.items())))
    bad = [(n, G.at[n, "BuildLimitperYear"]) for n, v in GENERIC_PV.items() if num(G.at[n, "BuildLimitperYear"]) != v]
    if bad:
        fails.append("generic PV limits: %s" % bad)
    else:
        ctx.check_note("generic PV limits, MW a year: " + ", ".join("%s %s" % (n, fmt(v)) for n, v in GENERIC_PV.items()))
    # wind generic paths
    ro = G[(G["z"] == "Romania") & (G["tech"] == "OnshoreWind") & (G["Status"].str.strip() == "3")
           & G.index.str.startswith(RO_GENERIC_PREFIX)]
    ro_near = sum(num(r["BuildLimitperYear"]) for n, r in ro.iterrows()
                  if num(r["StYr"]) <= 2026 and (num(r["Capacity"]) or 0) > 0)
    ro_all = sum(num(r["BuildLimitperYear"]) for n, r in ro.iterrows() if (num(r["Capacity"]) or 0) > 0)
    paths = {"Romania": (ro_near, ro_all, 43.4, 500.0),
             "Bulgaria": (num(G.at["Generic_Wind_Bulgaria", "BuildLimitperYear"]),
                          num(G.at["Generic_Wind_Bulgaria", "BuildLimitperYear"])
                          + num(G.at["Generic_Wind_Bulgaria_2031", "BuildLimitperYear"]), 90.0, 200.0),
             "Hungary": (num(G.at["Generic_Wind_Hungary", "BuildLimitperYear"]),
                         num(G.at["Generic_Wind_Hungary", "BuildLimitperYear"])
                         + num(G.at["Generic_Wind_Hungary_2031", "BuildLimitperYear"]), 35.0, 300.0)}
    bad = [c for c, (a, b, ea, eb) in paths.items() if abs(a - ea) > 1e-3 or abs(b - eb) > 1e-3]
    if num(G.at["Generic_Wind_Bulgaria_2031", "StYr"]) != 2031 or num(G.at["Generic_Wind_Hungary_2031", "StYr"]) != 2031:
        bad.append("StYr of the 2031 rows")
    src_gen = ctx.source(ctx.files["pGenDataInput"].replace("_s5", "_2y")).set_index(gcol)
    for n in ("Georgia_Wind_Cand", "Armenia_Wind_Cand", "AzerbaijanMain_Wind_Generic", "Nakhchivan_Wind_Generic"):
        if G.at[n, "BuildLimitperYear"] != src_gen.at[n, "BuildLimitperYear"]:
            bad.append("%s changed" % n)
    if bad:
        fails.append("generic wind paths: %s %s" % (bad, paths))
    else:
        ctx.check_note("generic onshore wind, MW a year from 2026 / from 2031: " + ", ".join(
            "%s %s / %s" % (c, fmt(a), fmt(b)) for c, (a, b, ea, eb) in paths.items())
            + "; Georgia, Armenia, Azerbaijan unchanged")
    # custom availability of the new rows equals the template's
    if av is not None:
        A = av.set_index(av.columns[0])
        A0 = ctx.source(ctx.files["pAvailability"]).set_index(av.columns[0])
        bad = []
        for name, tpl, row, values, src in NEW_ROWS:
            if tpl in A0.index:
                if name not in A.index or list(A.loc[name].values) != list(A0.loc[tpl].values):
                    bad.append(name)
            elif name in A.index:
                bad.append(name)
        bad += [n for n in REMOVE if n in A.index]
        if bad:
            fails.append("custom availability entries: %s" % bad)
        else:
            ctx.check_note("custom availability: new rows carry their template's entry (Romanian wind 0.6853, "
                           "Romanian PV 0.985, Bulgarian wind 0.6851, Hungarian wind 0.7331), removed rows dropped")
    return fails
