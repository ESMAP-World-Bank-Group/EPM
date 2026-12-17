# -*- coding: utf-8 -*-
"""Tables of the Ghana model (data_ghana), from the WAPP model (data_wapp) and the sourced changes below.

    python -I data_build/gha_assemble.py STUDY_DIR       (after gha_timeseries.py; STUDY_DIR = ghana_2026)

Writes data_build/extracted/gha_*.csv, read by build_ghana.yaml. Every change from data_wapp is listed here with its
source; everything else is the WAPP model's Ghana rows, unchanged.

Model: Ghana alone, one zone; 12 months x 5 representative days (gha_timeseries.py); years as data_wapp.
Demand: the WAPP model's Ghana forecast, which is the IPSMP 2023 Reference "Total Ghana" (Vol. 2 Tables 13-14), and
includes exports, VALCO and transmission losses; so external exchange stays off in the base (no double count).
The neighbours as external zones (Cote d'Ivoire, Togo, Burkina) are written as the tables of a variant (gha_trade_*).

Gas: EPM gives each plant one fuel (main.gms lines 404-422: gfmap from the primary fuel only; the fuel2 mapping is
commented out), so the four supply sources cannot be four pools that every plant draws from. One pool "Gas" holds
the four sources of GNPC's outlook (Jubilee/TEN, Sankofa, N-Gas, Shell LNG) for the existing and committed plants:
  cap   = GNPC supply less industry demand, million MMBtu;
  price = the volume-weighted average of the four (the principle of PURC's weighted average cost of gas, WACOG).
New gas plants burn "LNG", the Tema terminal's room above the Shell contract, at the WAPP model's LNG price.
Sankofa's use is read after the run, in the order Jubilee/TEN, Sankofa, N-Gas, Shell LNG.
"""
import csv, sys
from pathlib import Path
import openpyxl

STUDY = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
REF = HERE.parent / "epm" / "input" / "data_wapp"
OUT = HERE / "extracted"
YEARS = [2025] + list(range(2026, 2051))
MONTHS = [f"Q{m}" for m in range(1, 13)]
DRY = {1, 2, 3, 4, 5, 11, 12}               # WAPP 2026 seasons: dry Jan-May, Nov-Dec; wet Jun-Oct (Changes2026.docx)
MMSCFD_TO_MMMBTU = 365 * 1100 / 1e6        # million MMBtu a year per MMscfd, at 1,100 Btu/scf (GNPC price model)


def read(rel):
    with open(REF / rel, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def write(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(header); w.writerows(rows)


def num(x):
    return f"{x:.6g}" if isinstance(x, float) else str(x)


# ---- gas: GNPC outlook and price model -------------------------------------------------------------------------
# GNPC demand and supply outlook 2026-2040 (Sept 2026), Table 2 (supply by source) and text (industry 40 to 173
# MMscfd, about 11% a year); 2025: Energy Outlook 2026 printed p. 44 (PDF p. 50) flows 87 / 239.7 / 89.5, no LNG.
GAS_SUP = {
    "jubtem": [87.0, 116, 116, 116, 156, 173, 175, 176, 176, 176, 176, 176, 176, 165, 86, 74],
    "sankofa": [239.7, 264, 270, 333, 333, 333, 333, 333, 332, 288, 234, 143, 102, 79, 61, 46],
    "ngas": [89.5, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
    "lng": [0, 0, 5, 65, 90, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140],
}                                                       # 2025, 2026 ... 2040; held at 2040 after (placeholder)
def sup(src, y):
    return GAS_SUP[src][min(y, 2040) - 2025]
def industry(y):
    return 40 * 1.11 ** (min(y, 2040) - 2026) if y >= 2026 else 40 / 1.11
# prices, USD/MMBtu: IMF SIP/2026/086 PDF p. 10 (Jubilee/TEN about 2.90, N-Gas about 8.75); Sankofa from the GNPC
# price model (OCTP Sankofa NAG upgrade model_WB.xlsx, sheet Gas Price Reconciliation): column J (price less 0.60)
# up to 230 MMscfd, column K (40% discount; less 0.15 from 2037) above 230 and for all volumes once the P10
# threshold is passed (2034 on); 2043-2050 held at 2042 (placeholder); Shell LNG: the WAPP model's LNG price, 11.
P_JUB, P_NGAS, P_LNG = 2.90, 8.75, 11.0
wb = openpyxl.load_workbook(STUDY / "Context/sources_inbox/internal_emails/gnpc_via_dsahai_2026-12-16/"
                            "OCTP Sankofa NAG upgrade model_WB.xlsx", data_only=True)
ws = wb["Gas Price Reconciliation "]
SK = {}
for r in ws.iter_rows(min_row=6, max_row=23, values_only=True):
    y = r[1]
    if isinstance(y, int):
        SK[y] = dict(I=r[8], J=r[9], K=r[10], P10=bool(r[4]))
assert abs(SK[2026]["J"] - 9.77) < 0.01 and abs(SK[2040]["K"] - 7.9646) < 1e-3, SK[2026]
def p_sankofa(y):
    s = SK[min(y, 2042)]
    v = sup("sankofa", y)
    if y < 2026:
        return SK[2025]["I"]
    if y >= 2034:                                   # P10 threshold passed during 2033 (column E); 2033 kept split
        return s["K"]
    return (min(v, 230) * s["J"] + max(v - 230, 0) * s["K"]) / v
def wacog(y):
    v = {k: sup(k, y) for k in GAS_SUP}
    cost = v["jubtem"] * P_JUB + v["sankofa"] * p_sankofa(y) + v["ngas"] * P_NGAS + v["lng"] * P_LNG
    return cost / sum(v.values())
def gas_cap(y):
    return (sum(sup(k, y) for k in GAS_SUP) - industry(y)) * MMSCFD_TO_MMMBTU
def lng_cap(y):          # Tema terminal 400 MMscfd (GRIDCo ESP 2025 p. 96) less the Shell contract; first LNG Q4 2027
    return (400 - sup("lng", y)) * MMSCFD_TO_MMMBTU if y >= 2028 else 0.0
gas_rows = [[y, *(round(sup(k, y), 1) for k in GAS_SUP), round(industry(y), 1), round(p_sankofa(y), 3),
             round(wacog(y), 3), round(gas_cap(y), 2), round(lng_cap(y), 2)] for y in YEARS]
write("gha_gas_supply.csv", ["y", "jubilee_ten", "sankofa", "ngas", "shell_lng", "industry", "price_sankofa",
                             "wacog", "cap_gas_mmmbtu", "cap_lng_mmmbtu"], gas_rows)

# ---- plants ----------------------------------------------------------------------------------------------------
h, rows = read("supply/pGenDataInput.csv")
I = {c.strip(): i for i, c in enumerate(h)}
gh = [r for r in rows if r[I["z"]] == "Ghana"]
byg = {r[I["g"]]: r for r in gh}
def setv(g, **kw):
    for k, v in kw.items():
        byg[g][I[k]] = num(v)
# Energy Commission, National Energy Statistics 2026, Table 3.5 (printed p. 10): installed MW, 2025
setv("Genser", Capacity=290)
setv("EarlyPower_U1_IPP", Capacity=200)
setv("TAPCO_IPP", Capacity=330)
setv("Kaleo", Capacity=28)
setv("BUI (BXC solar)_IPP", Capacity=105)                       # Bui solar, 105 MW
# GRIDCo ESP 2025 Table 6.4 (printed pp. 94-95): VRA T3 retrofit, 132 MW, committed for 2027 (idle since 2015, ES26)
setv("TAPCO_T3", Status=2, StYr=2027)
# Bridge Power phase II, 315 MW, Sep 2029 (ESP 2025)
setv("EarlyPower_U2_IPP", Capacity=315, StYr=2029, BuildLimitperYear=315)
# heat rates, MMBtu/MWh: World Bank 2022 Ghana dispatch model (WB_EPM_8_5.gdx, pGenDataExcel, ECG plant data)
HR = {"TAPCO_IPP": 8.32, "TICO": 8.32, "SUNSONASOGLI_IPP": 9.20, "SUNSONASOGLI2_IPP": 8.20, "KTPP1_IPP": 11.20,
      "CENIT_IPP": 11.40, "AMERI_6units_IPP": 9.80, "AMERI_4units_IPP": 9.80, "AKSA_IPP": 12.0,
      "KARPOWERIII_IPP": 8.50, "TT1PP": 12.20, "TT2PP": 11.70, "EarlyPower_U1_IPP": 9.91, "CENPOWER_IPP": 8.30,
      "Amandi_IPP": 8.22}
for g, v in HR.items():
    setv(g, HeatRate=v)
# same model: KTPP, CENIT and TT1PP burn natural gas as first fuel (fuel1 = 1, NaturalGas)
for g in ("KTPP1_IPP", "CENIT_IPP", "TT1PP"):
    setv(g, fuel="Gas")
# KTPP steam turbine, +110 to 330 MW combined cycle, Q1 2028 (ESP 2025): the open cycle retires, a 330 MW CCGT enters
setv("KTPP1_IPP", RetrYr=2028)
# yearly build limits of solar and batteries: the WAPP model's 250 MW a year (no source given; Changes2026.docx
# names build limits as a 2026 change) leaves 20% of the 2040 demand unserved in the Ghana base (run ghana_v3); the
# base sets the yearly limit to the candidate's total potential (30,000 MW), the variant build_wapp keeps 250 MW
WAPP_LIMITS = {"PV_CAND_Ghana": byg["PV_CAND_Ghana"][I["BuildLimitperYear"]]}
setv("PV_CAND_Ghana", BuildLimitperYear=float(byg["PV_CAND_Ghana"][I["Capacity"]]))
# new gas plants burn LNG, the room of the Tema terminal above the Shell contract
for g in ("CC_GAS_LNG_GHA", "GT_Ghana"):
    setv(g, fuel="LNG")

def newrow(g, tech, fuel, status, styr, retr, cap, hr, like):
    r = list(byg[like]); r[I["g"]] = g; r[I["tech"]] = tech; r[I["fuel"]] = fuel; r[I["Status"]] = str(status)
    r[I["StYr"]] = str(styr); r[I["RetrYr"]] = str(retr); r[I["Capacity"]] = num(float(cap))
    r[I["BuildLimitperYear"]] = num(float(cap)); r[I["HeatRate"]] = num(float(hr)) if hr else ""
    return r
CC_HR, OC_HR = 6.4, 9.0                                         # WAPP generic heat rates
added = [
    # ESP 2025 Table 6.4 and section 6.2.3 (printed pp. 94-95); Energy Outlook 2026 printed p. 29
    newrow("KTPP_CC", "CCGT", "Gas", 2, 2028, 2058, 330, CC_HR, "TAPCO_IPP"),
    newrow("AKSA_Anwomaso_CC", "CCGT", "Gas", 2, 2026, 2056, 205, CC_HR, "TAPCO_IPP"),        # 141 + 64 MW ST, 2026
    newrow("AKSA_Anwomaso_III", "CCGT", "Gas", 2, 2028, 2058, 150, CC_HR, "TAPCO_IPP"),       # +150 MW, 2028
    newrow("CENIT_Anwomaso", "OCGT", "Gas", 2, 2026, 2056, 110, OC_HR, "AMERI_6units_IPP"),   # April 2026
    newrow("CENIT_Anwomaso_II", "CCGT", "Gas", 2, 2027, 2057, 220, CC_HR, "TAPCO_IPP"),       # +220 MW, 2027
    newrow("Rotan_Aboadze", "CCGT", "Gas", 2, 2028, 2058, 600, CC_HR, "TAPCO_IPP"),           # PPA with ECG, 2028
    newrow("SAPP_Solar", "PV", "Solar", 2, 2026, 2051, 200, None, "Kaleo"),                   # 200 MWp, 2025-26
    newrow("Pwalugu_Solar", "PV", "Solar", 2, 2026, 2051, 16, None, "Kaleo"),                 # April 2026
    newrow("Yendi_Solar", "PV", "Solar", 2, 2026, 2051, 50, None, "Kaleo"),                   # July 2026
]
for r in added:
    for k in ("Capex",):
        r[I[k]] = byg["TAPCO_IPP"][I[k]] if r[I["tech"]] == "CCGT" else r[I[k]]
gen_base = list(byg.values()) + added
write("gha_pGenDataInput.csv", h, gen_base)
gen_wapp = [list(r) for r in gen_base]
for r in gen_wapp:
    if r[I["g"]] in WAPP_LIMITS:
        r[I["BuildLimitperYear"]] = WAPP_LIMITS[r[I["g"]]]
write("gha_build_wapp_pGenDataInput.csv", h, gen_wapp)
GHA_GENS = [r[I["g"]] for r in gen_base]

# calibration fleet, 2025: the plants in service in 2025, nothing to build
calib = []
for r in gen_base:
    st, sy = r[I["Status"]], r[I["StYr"]]
    if st == "1" and (not sy or int(float(sy)) <= 2025):
        calib.append(list(r))
calib.append(newrow("AKSA_Anwomaso", "OCGT", "Gas", 1, 2025, 2026, 141, OC_HR, "AMERI_6units_IPP"))  # Dec 2025
for r in calib:
    if r[I["g"]] == "KTPP1_IPP":
        r[I["RetrYr"]] = ""
write("gha_calib2025_pGenDataInput.csv", h, calib)

# ---- availability by month ------------------------------------------------------------------------------------
ha, rows_a = read("supply/pAvailabilityCustom.csv")
av = {r[0]: r for r in rows_a}
# monthly shape of the reservoirs: World Bank 2022 dispatch model, pAvailability (2022 generation), Akosombo and Bui
import warnings; warnings.filterwarnings("ignore")
import gams.transfer as gt
A22 = gt.Container(str(STUDY / "Context/sources_inbox/sharepoint_country_models/Ghana/2022 runs/1.UpdatedPPAs (27Mar)"
                       "/WB_EPM_8_5.gdx"))["pAvailability"].records
A22.columns = ["g", "q", "v"]
shape = {}
for g22, g in (("Akosombo", "Akosombo"), ("Bui", "Bui_IPP")):
    s = A22[A22.g == g22].set_index("q")["v"]
    vals = [float(s[f"M{m}"]) for m in range(1, 13)]
    mean = sum(vals) / 12
    shape[g] = [v / mean for v in vals]
# hydro of the base: GRIDCo's sustainable generation, held flat (ESP 2025 section 4.2.2, PDF pp. 64-65: Akosombo
# 6,450, Kpong 1,000, Bui 1,211 GWh, 8,661 in all, "the sustainable generation from VRA hydro ... based on a risk
# analysis"); over the installed MW of ES26 Table 3.5; monthly shape of 2022 for the two reservoirs, flat for Kpong.
# Variant hydro_low: the WAPP model's factors (Akosombo 0.6, Bui 0.21, Kpong 0.48 dry and 0.52 wet).
PLAN = {"Akosombo": 6450 / (1020 * 8.76), "Bui_IPP": 1211 / (404 * 8.76), "Kpong": 1000 / (160 * 8.76)}
# existing solar: 2025 output 207 GWh (Energy Outlook 2026 PDF p. 3) over the output of the 2025 solar fleet at the
# Renewables.ninja yield of the model (computed below from pVREProfile and pHours); new solar keeps the full yield
EXISTING_PV = {"BUI (BXC solar)_IPP": 105, "Kaleo": 28, "Winneba (BXC solar)_IPP": 20, "Meinenergy_IPP": 20,
               "Lawra": 6.5, "Navrongo": 2.5}                                    # ES26 Table 3.5, MW
def _pv_yield():
    hrs = {(r[0], r[1]): float(r[2]) for r in csv.reader(open(OUT / "gha_pHours.csv", encoding="utf-8")) if r[0] != "q"}
    e = sum(sum(float(v) for v in r[4:]) * hrs[(r[2], r[3])] for r in csv.reader(open(OUT / "gha_pVREProfile.csv",
            encoding="utf-8")) if r[1] == "PV")
    return e                                                                 # MWh a year per MW
PV_YIELD = _pv_yield()
PV_FACTOR = 207e3 / (sum(EXISTING_PV.values()) * PV_YIELD)

def monthly(g, dry, wet, plan=True):
    if g in PLAN and plan:
        if g in shape:
            return [round(min(PLAN[g] * f, 1.0), 4) for f in shape[g]]
        return [round(PLAN[g], 4)] * 12
    if g in shape:
        base = (7 * float(dry) + 5 * float(wet)) / 12
        return [round(min(base * f, 1.0), 4) for f in shape[g]]
    if g in EXISTING_PV and plan:
        return [round(float(dry) * PV_FACTOR, 4)] * 12
    return [dry if m in DRY else wet for m in range(1, 13)]
LIKE = {"KTPP_CC": "TAPCO_IPP", "AKSA_Anwomaso_CC": "TAPCO_IPP", "AKSA_Anwomaso_III": "TAPCO_IPP",
        "CENIT_Anwomaso": "AMERI_6units_IPP", "CENIT_Anwomaso_II": "TAPCO_IPP", "Rotan_Aboadze": "TAPCO_IPP",
        "SAPP_Solar": "Kaleo", "Pwalugu_Solar": "Kaleo", "Yendi_Solar": "Kaleo", "AKSA_Anwomaso": "AMERI_6units_IPP"}
avail_rows = []
for g in GHA_GENS + ["AKSA_Anwomaso"]:
    src = av.get(g) or av.get(LIKE.get(g, ""))
    if src is None:
        continue
    avail_rows.append([g] + monthly(g, src[1], src[2]))
write("gha_pAvailabilityCustom.csv", ["g"] + MONTHS, avail_rows)
low_rows = []
for g in GHA_GENS + ["AKSA_Anwomaso"]:
    src = av.get(g) or av.get(LIKE.get(g, ""))
    if src is None:
        continue
    low_rows.append([g] + (monthly(g, src[1], src[2], plan=False) if g in PLAN else
                           next(r[1:] for r in avail_rows if r[0] == g)))
write("gha_hydro_low_pAvailabilityCustom.csv", ["g"] + MONTHS, low_rows)
# calibration 2025: the reservoirs at their 2025 output (Energy Outlook 2026 Figure 7, PDF p. 23: Akosombo 6,330,
# Kpong 1,082, Bui 1,340 GWh) over their installed MW, with the 2022 monthly shape
ACT = {"Akosombo": 6330 / (1020 * 8.76), "Bui_IPP": 1340 / (404 * 8.76), "Kpong": 1082 / (160 * 8.76)}
cal_av = []
for r in avail_rows:
    g = r[0]
    if g in shape:
        cal_av.append([g] + [round(min(ACT[g] * f, 1.0), 4) for f in shape[g]])
    elif g == "Kpong":
        cal_av.append([g] + [round(ACT[g], 4)] * 12)
    elif g in EXISTING_PV:
        cal_av.append(r)                                     # same derating as the base
    else:
        cal_av.append(r)
write("gha_calib2025_pAvailabilityCustom.csv", ["g"] + MONTHS, cal_av)
hd, rows_d = read("supply/pAvailabilityDefault.csv")
write("gha_pAvailabilityDefault.csv", hd[:3] + MONTHS,
      [r[:3] + [r[3] if m in DRY else r[4] for m in range(1, 13)] for r in rows_d if r[0] == "Ghana"])

# ---- zone rows, fuels, caps, emissions -------------------------------------------------------------------------
def ghana_rows(rel, col=0, out=None, fix=None):
    hh, rr = read(rel)
    sel = [r for r in rr if r[col] == "Ghana"]
    if fix:
        sel = [fix(hh, r) for r in sel]
    write(out, hh, sel)
    return hh, sel
ghana_rows("load/pDemandForecast.csv", out="gha_pDemandForecast.csv")
ghana_rows("supply/pGenDataInputDefault.csv", out="gha_pGenDataInputDefault.csv")
ghana_rows("supply/pCapexTrajectoriesDefault.csv", out="gha_pCapexTrajectoriesDefault.csv")
ghana_rows("reserve/pPlanningReserveMargin.csv", out="gha_pPlanningReserveMargin.csv")
ghana_rows("reserve/pSpinningReserveReqCountry.csv", out="gha_pSpinningReserveReqCountry.csv")
hs, rs = read("supply/pStorageDataInput.csv")
st_wapp = [list(r) for r in rs if r[1] == "Ghana"]
st_base = [list(r) for r in st_wapp]
ib, ic = hs.index("BuildLimitperYear"), hs.index("Capacity")
for r in st_base:
    if r[hs.index("Status")] == "3":
        r[ib] = r[ic]                                   # as solar: the yearly limit at the total potential
write("gha_pStorageDataInput.csv", hs, st_base)
write("gha_build_wapp_pStorageDataInput.csv", hs, st_wapp)
# emission cap: the WAPP values are Mt, the equation is in t (base.gms eEmissionsCountry; main.gms: "tons");
# switched off (fApplyCountryCo2Constraint 0) until S1 sets its own path
he, re_ = read("constraint/pEmissionsCountry.csv")
write("gha_pEmissionsCountry.csv", he, [[r[0]] + [v if float(v) > 1e8 else num(float(v) * 1e6) for v in r[1:]]
                                        for r in re_ if r[0] == "Ghana"])
hf, rf = read("supply/pFuelPrice.csv")
yi = {int(c): i for i, c in enumerate(hf) if c.isdigit()}
fp = []
for r in rf:
    if r[0] != "Ghana":
        continue
    r = list(r)
    if r[1] == "Gas":
        for y, i in yi.items():
            r[i] = num(round(wacog(y), 4))
    fp.append(r)
write("gha_pFuelPrice.csv", hf, fp)
hm, rm = read("constraint/pMaxFuellimit.csv")
ym = {int(c): i for i, c in enumerate(hm) if c.isdigit()}
mf = []
for f, fn in (("Gas", gas_cap), ("LNG", lng_cap)):
    r = ["Ghana", f] + [""] * (len(hm) - 2)
    for y, i in ym.items():
        r[i] = num(round(max(fn(y), 1e-7), 4))
    mf.append(r)
write("gha_pMaxFuellimit.csv", hm, mf)

# ---- calibration 2025 ------------------------------------------------------------------------------------------
write("gha_calib2025_y.csv", ["y"], [[2025]])
hd2, rd2 = read("load/pDemandForecast.csv")
cal_dem = []
for r in rd2:
    if r[0] != "Ghana":
        continue
    r = list(r); i25 = hd2.index("2025")
    r[i25] = "4283" if r[1] == "Peak" else "27014"     # Energy Outlook 2026 Figures 1-2: 2025 peak; sum of months
    cal_dem.append(r)
write("gha_calib2025_pDemandForecast.csv", hd2, cal_dem)
hp, rp = read("pSettings.csv")
cal_set = [list(r) for r in rp]
for r in cal_set:
    if len(r) > 1 and r[1] in ("fEnableCapacityExpansion", "fEnableInternalExchange"):
        r[2] = "0"
write("gha_calib2025_pSettings.csv", hp, cal_set)
# 2025 fuel: gas price = 2025 weighted average of the 2025 flows (Jubilee/TEN 2.90, Sankofa column I of 2025,
# N-Gas 8.75); gas cap = 2025 flows less industry, at 1,100 Btu/scf; no LNG
fp25 = [list(r) for r in fp]
for r in fp25:
    if r[1] == "Gas":
        r[hf.index("2025")] = num(round(wacog(2025), 4))
write("gha_calib2025_pFuelPrice.csv", hf, fp25)
# calib2025_gasact: the same 2025 check with the gas for power at its 2025 actual, 143.41 million MMBtu (Energy
# Outlook 2026, PDF pp. 3 and 26), to see the liquid fuels come in as they did (3.09 million barrels)
mf25 = [list(r) for r in mf]
for r in mf25:
    if r[1] == "Gas":
        r[hm.index("2025")] = "143.41"
write("gha_calib2025_gasact_pMaxFuellimit.csv", hm, mf25)

# ---- scenario tables, new files ---------------------------------------------------------------------------------
CAL = [("y", "y_calib2025.csv", "gha_calib2025_y.csv"),
       ("pSettings", "pSettings_calib2025.csv", "gha_calib2025_pSettings.csv"),
       ("pGenDataInput", "supply/pGenDataInput_calib2025.csv", "gha_calib2025_pGenDataInput.csv"),
       ("pDemandForecast", "load/pDemandForecast_calib2025.csv", "gha_calib2025_pDemandForecast.csv"),
       ("pAvailability", "supply/pAvailabilityCustom_calib2025.csv", "gha_calib2025_pAvailabilityCustom.csv"),
       ("pFuelPrice", "supply/pFuelPrice_calib2025.csv", "gha_calib2025_pFuelPrice.csv")]
CAL_GAS = CAL + [("pMaxFuellimit", "constraint/pMaxFuellimit_calib2025_gasact.csv", "gha_calib2025_gasact_pMaxFuellimit.csv")]
VARIANTS = {
    "calib2025_gasact": CAL_GAS,
    "hydro_low": [("pAvailability", "supply/pAvailabilityCustom_hydro_low.csv", "gha_hydro_low_pAvailabilityCustom.csv")],
    "build_wapp": [("pGenDataInput", "supply/pGenDataInput_build_wapp.csv", "gha_build_wapp_pGenDataInput.csv"),
                   ("pStorageDataInput", "supply/pStorageDataInput_build_wapp.csv",
                    "gha_build_wapp_pStorageDataInput.csv")],
}
params = [p_ for p_, _, _ in CAL] + ["pMaxFuellimit", "pStorageDataInput"]
cols = ["calib2025"] + list(VARIANTS)
tab = []
for p_ in params:
    row = [p_, next((path for q, path, _ in CAL if q == p_), "")]
    row += [next((path for q, path, _ in VARIANTS[v] if q == p_), "") for v in VARIANTS]
    tab.append(row)
write("gha_scenarios.csv", ["paramNames"] + cols, tab)
write("gha_scenario_files.csv", ["path", "from", "scenario", "input"],
      [[path, f"extracted/{src}", "calib2025", p_] for p_, path, src in CAL]
      + [[path, f"extracted/{src}", v, p_] for v, items in VARIANTS.items() for p_, path, src in items
         if not (v == "calib2025_gasact" and (p_, path, src) in CAL)])
# the two trade tables that current EPM reads and data_wapp lacks: headers only, as in data_test
write("gha_pContractedTradeFlag.csv", ["zone1", "zone2", "q", "value"], [])
write("gha_pContractedTradeEnergy.csv", ["zone1", "zone2", "q"], [])
write("gha_new_files.csv", ["path", "from"], [["trade/pContractedTradeFlag.csv", "extracted/gha_pContractedTradeFlag.csv"],
                                              ["trade/pContractedTradeEnergy.csv", "extracted/gha_pContractedTradeEnergy.csv"]])
write("gha_zcmap.csv", ["z", "c"], [["Ghana", "Ghana"]])

print("gas 2026/2030/2035/2040: wacog", [round(wacog(y), 2) for y in (2026, 2030, 2035, 2040)],
      "cap", [round(gas_cap(y), 1) for y in (2025, 2026, 2030, 2035, 2040)], "lng", [round(lng_cap(y), 1) for y in (2028, 2040)])
print("PV yield MWh/MW", round(PV_YIELD), "existing PV factor", round(PV_FACTOR, 4),
      "hydro plan CF", {k: round(v, 4) for k, v in PLAN.items()})
print("plants", len(gen_base), "calibration fleet", len(calib), "MW",
      round(sum(float(r[I["Capacity"]] or 0) for r in calib)))
