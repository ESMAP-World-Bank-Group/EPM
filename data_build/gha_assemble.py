# -*- coding: utf-8 -*-
"""Tables of the Ghana model (data_ghana), from the WAPP model (data_wapp) and the sourced changes below.

    python -I data_build/gha_assemble.py STUDY_DIR       (after gha_timeseries.py; STUDY_DIR = ghana_2026)

Writes data_build/extracted/gha_*.csv, read by build_ghana.yaml. Every change from data_wapp is listed here with its
source; everything else is the WAPP model's Ghana rows, unchanged.

Model: Ghana alone, two zones (South-West and the rest) in one country; 12 months x 5 representative days
(gha_timeseries.py); years as data_wapp.
Demand: the WAPP model's Ghana forecast, which is the IPSMP 2023 Reference "Total Ghana" (Vol. 2 Tables 13-14), and
includes exports, VALCO and transmission losses; so external exchange stays off (no double count).

Gas: two pools, West ("Gas": Jubilee/TEN and Sankofa, less industry and the WAGP reverse flow) and East ("LNG": N-Gas,
the Tema LNG terminal, the reverse flow), each capped (GNPC outlook flows, million MMBtu, times the 2025 delivery
factor) and priced at the volume-weighted average of its sources (PURC's WACOG principle, per pool); see pools().
Sankofa's use is read after the run (validation/scripts/sankofa_use.py).
Dual fuel: the plants that can burn LCO, DFO or HFO when gas is short get it as second fuel (fuel2, HeatRate2), read
by main.gms since the change of 18 Dec 2026 (approved by the user); see DUAL below.
Decarbonization runs D1-D3: the CO2 cap of gha_co2_path.py (run it on B1 first; it writes extracted/gha_D_path.csv).
Added 21 Dec 2026 (D. Chattopadhyay's proposals, e-mail of 21 Dec 2026): Sankofa without the upgrade as +80 MMscfd
("noup80"), the CCDR net-zero cap (4 Mt in 2040), nuclear with solar at 1 GW a year.
Model v10 (21 Dec 2026, the user's decision): one zone (ONE_ZONE; the two gas pools stay, tied to the plants) and the
model years MODEL_YEARS (every year to 2035, then every two years to 2050).
Model v11 (22 Dec 2026, after a review of the inputs, the code and the results; the user: "Tout comme recommande"):
solar at 250 MW a year from 2027; batteries at 250 MW a year, 4 hours; spinning reserve on; every year to 2040;
LNG to the western plants by the WAGP (fuel LNGW); hydro candidates later; offshore wind at offshore cost; an open-cycle
candidate; a combined-cycle candidate on western gas; thermal plants retired at 40 years; HHV emission factors; reserve margin 18%; the inputs the team agreed on
21 Dec 2026 in the base (Sankofa without the upgrade, CCDR limits, gas prices, CO2 backstop 300 USD/t); nuclear a
candidate in every run.
"""
import csv, sys
from pathlib import Path
import openpyxl

STUDY = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
REF = HERE.parent / "epm" / "input" / "data_wapp"
OUT = HERE / "extracted"
YEARS = [2025] + list(range(2026, 2051))
# model years (v10; the user, 21 Dec 2026: "run entre 2035 et 45 aussi ... des 2-steps"): every year to 2035, then
# every two years to 2050, so 2040 (the year of the Paris and CCDR caps) and 2042 (the end of the extended GSA and of
# the IDA guarantee) are in; data_wapp had 2026-2035, 2040, 2045, 2050
MODEL_YEARS = list(range(2026, 2041)) + list(range(2042, 2051, 2))
# v11: every year to 2040, the study horizon (with two-year steps, 2038 also stood for 2037 with 2038's gas caps)
# one zone (v10, the user's decision of 21 Dec 2026): in v9 the link between the South-West and the rest never bound
# (B1 with the link at its non-firm limit, or with the reverse flow at 225 MMscfd: the same results to the fourth
# decimal, LOG 21 Dec 2026), so the zones are merged; the two gas pools (West, East) stay, tied to the plants. With
# ONE_ZONE False the code builds the two zones of v9.
ONE_ZONE = True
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
# Sankofa cases: "up" the outlook (with the upgrade); "noup" without the upgrade: nothing above the pre-upgrade
# 270 MMscfd (MoF 2026 Mid-Year Review para 538: exports 270 to 350 with the upgrade) and nothing after the current GSA
# term, 2036 (GNPC price model, rows "CURRENT GSA TERM" 2025-2036), at the contract price without the term-sheet
# discounts (column I); placeholder until GNPC's own profile; "none": no Sankofa gas from 2026
# gas low ("<case>_low", sensitivity): Jubilee/TEN and N-Gas held at their 2025 flows (87 and 89.5 MMscfd, Energy
# Outlook 2026 printed p. 44) wherever GNPC's outlook is above them (2026: 116 and 100); Sankofa and Shell as the case
# Sankofa at its net cost ("<case>_net", sensitivity): GNPC price model column Q, "Weighted Average Final Gas Price Net
# of Royalties and GNPC's share" (7.29 USD/MMBtu in 2026, 8.42 in 2033, 5.38 in 2034; IMF SIP/2026/086 fn 13 puts the
# net cost to Ghana below 4.5); no LNG beyond the Shell contract ("<case>_nolng"): the Tema terminal's room left out;
# no LNG at all ("<case>_notema"): Tema lands no cargo (none received as of March 2026, Citi Newsroom "The Merry
# Alchemists of Tema"), neither the Shell contract nor the room; the East keeps N-Gas only, at its price
# "noup80": the Sankofa table the team agreed on 21 Dec 2026 (D. Chattopadhyay, e-mail "RE: Ghana least cost plan for
# PA check", 21 Dec 2026, table "w/o Sankofa Gye Nyame"; D. Sahai: "I'm okay with the assumptions"): GNPC's outlook
# less 80 MMscfd in 2028-2035 (253, ..., 252, 208, 154), the outlook itself before and after; priced as the upgrade
# case ("up"), so that only the volume differs, as in the team's runs
# gas prices of the base since v11, the inputs the team agreed on 21 Dec 2026 (S. Siggini, e-mail of 21 Dec 2026, from
# B. Sinanan's 'Domestic Gas vs LNG' note; D. Chattopadhyay, same thread: "LNG (unlimited volume ...)"; D. Sahai: "I'm
# okay with the assumptions"): LNG at 10 USD/MMBtu with no volume limit (the Tema room at 2,000 MMscfd from 2028), the
# gas of the WAGP (N-Gas) delivered at 9.70 USD/MMBtu; the prices of v9-v10 (N-Gas 8.75, LNG 11, the room at 400
# MMscfd) as the variant "<case>_v9p"
FLAGS = ("_low", "_net", "_nolng", "_indlow", "_notema", "_v9p")
P_NGAS_TEAM, P_LNG_TEAM, ROOM_TEAM = 9.70, 10.0, 2000.0
def base_case(case):
    for f in FLAGS:
        case = case.replace(f, "")
    return case
def sk_vol(y, case="up"):
    case = base_case(case)
    v = GAS_SUP["sankofa"][min(y, 2040) - 2025]
    if y <= 2025 or case == "up":
        return v
    if case == "none":
        return 0.0
    if case == "noup80":
        return v - 80.0 if 2028 <= y <= 2035 else v
    return min(v, 270.0) if y <= 2036 else 0.0
def sup(src, y, case="up"):
    if src == "sankofa":
        return sk_vol(y, case)
    if src == "lng" and "_notema" in case:
        return 0.0
    v = GAS_SUP[src][min(y, 2040) - 2025]
    return min(v, GAS_SUP[src][0]) if "_low" in case and src in ("jubtem", "ngas") and y >= 2026 else v
# industry low ("<case>_indlow", sensitivity): held at 36 MMscfd from 2026, where the Energy Commission expects it to
# "rise and stabilise" (Energy Outlook 2026 section 5.1.4), instead of GNPC's 11% a year to 173 MMscfd in 2040
def industry(y, case="up"):
    if "_indlow" in case and y >= 2026:
        return 36.0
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
        SK[y] = dict(I=r[8], J=r[9], K=r[10], Q=r[16], P10=bool(r[4]))
assert abs(SK[2026]["J"] - 9.77) < 0.01 and abs(SK[2040]["K"] - 7.9646) < 1e-3, SK[2026]
def p_sankofa(y, case="up"):
    s = SK[min(y, 2042)]
    v = sup("sankofa", y, "up" if base_case(case) == "noup80" else case)   # noup80: the upgrade's price per MMBtu
    if y < 2026:
        return SK[2025]["I"]
    if "_net" in case:
        return SK[min(y, 2042)]["Q"]
    if base_case(case) == "noup":
        return SK[min(y, 2036)]["I"]
    if v <= 0:
        return 0.0
    if y >= 2034:                                   # P10 threshold passed during 2033 (column E); 2033 kept split
        return s["K"]
    return (min(v, 230) * s["J"] + max(v - 230, 0) * s["K"]) / v
def gas_cap_raw(y, case="up"):
    return (sum(sup(k, y, case) for k in GAS_SUP) - industry(y, case)) * MMSCFD_TO_MMMBTU
# delivery factors, from 2025: 143.41 million MMBtu reached the power plants (Energy Outlook 2026, PDF pp. 3 and 26)
# against 152.6 for the 2025 flows less industry at 1,100 Btu/scf (0.94 overall). The East received its N-Gas in
# full (36.51 TBtu delivered, PDF p. 50, against 35.9 at 1,100 Btu/scf): factor 1 for the East, pipeline and LNG. The
# West carries the gap (maintenance at the onshore facility and at Atuabo, what was not taken): the 2025 burn less
# N-Gas over the western flows less industry, 0.921, kept for every year
GAS_2025_BURNED = 143.41
DELIVERY_E = 1.0
DELIVERY = (GAS_2025_BURNED - GAS_SUP["ngas"][0] * MMSCFD_TO_MMMBTU) / (
    (GAS_SUP["jubtem"][0] + GAS_SUP["sankofa"][0] - industry(2025)) * MMSCFD_TO_MMMBTU)
# two zones and two gas pools. Ghana's gas lands in the West and its imports in the East (GRIDCo ESP 2025 sections
# 2.6-2.7: liquids burned "due to the consistent limitation on gas supply to the Eastern enclave"; Western enclave
# "heavy power transfers"; GNGC transport proposal PDF pp. 11-13). The model has two zones, South-West ("Ghana_SW":
# Western, Western North and Central regions, IPSMP 2023 zone South-West) and the rest ("Ghana"), and two pools:
#   West, fuel "Gas": Jubilee/TEN through Atuabo and Sankofa through the ORF, on GNGC's 20-inch line to Aboadze; burned
#     at Aboadze and Sekondi, the mines, and Kumasi (Dawusaso-Kumasi line, so the Kumasi plants of the rest zone too);
#   East, fuel "LNG": N-Gas by the WAGP and the Tema LNG terminal (Shell contract and the room up to its 400 MMscfd,
#     GRIDCo ESP 2025 p. 96; first LNG Q4 2027); burned at Tema and Kpone.
# The WAGP between Takoradi and Tema enters as transfer capacity between the zones (gas sent by pipeline or by wire is
# the same energy; EPM has no gas network): reverse flow 75 MMscfd to the East, the actual reverse-flow demand (GNGC
# transport proposal PDF p. 30: contract 60 at the 2022 review, demand about 75 with extra charges; 2024 about 52, a
# year of curtailment: ESP 2025 Table 2.16, eastern plants 49.8 million MMBtu, N-Gas 72.5 MMscfd); forward flow 128
# MMscfd to the West from 2028, when the terminal lands LNG at Tema (WAGP capacity at Takoradi, IPSMP 2023 Vol. 2
# PDF p. 36). Variant rf_high: reverse flow 225, the physical capacity (same report PDF p. 85).
# Industry: served from the West (Energy Outlook 2026 section 5.1.4: the industrial users are "all located within the
# Western enclave", except the Sentuo refinery in Tema), from the East for what the West cannot cover.
# Price of each pool: the volume-weighted average of its sources (PURC's WACOG principle, per pool): West, Jubilee/TEN
# and Sankofa; East, N-Gas 8.75, Shell and the room at 11 (the room at its full volume, so that imports are not priced
# below their cost). The delivery factor applies to pipeline gas, not to the LNG room.
RF_BASE, RF_HIGH, FF_WEST = 75.0, 225.0, 128.0
def pools(y, case="up"):
    s = {k: sup(k, y, case) for k in GAS_SUP}
    W, E = s["jubtem"] + s["sankofa"], s["ngas"] + s["lng"]
    ind = industry(y, case); iw = min(ind, W); ie = ind - iw
    team = "_v9p" not in case                                 # the team's prices since v11
    room_p = ((ROOM_TEAM if team else 400) - s["lng"]) if y >= 2028 and "_notema" not in case else 0.0  # the price
    room = room_p if "_nolng" not in case else 0.0  # counts the room in every case but "_notema", so "_nolng" changes the volume only
    pw = (s["jubtem"] * P_JUB + s["sankofa"] * p_sankofa(y, case)) / W if W else 0.0
    pn, pl = (P_NGAS_TEAM, P_LNG_TEAM) if team else (P_NGAS, P_LNG)
    pe = (s["ngas"] * pn + (s["lng"] + room_p) * pl) / (s["ngas"] + s["lng"] + room_p)
    # forward flow (v11): LNG landed at Tema sent west by the WAGP, up to its capacity at Takoradi, 128 MMscfd (IPSMP
    # 2023 Vol. 2 PDF p. 36), from 2028, as the fuel "LNGW" of the western gas plants without a liquid second fuel, at
    # the LNG price; taken from the East's imports
    eav = max(E - ie, 0.0) + room
    ff = min(FF_WEST, eav) if y >= 2028 and "_notema" not in case else 0.0
    return dict(W=W, E=E, iw=iw, ie=ie, room=room, pw=pw, pe=pe, ff=ff, pl=pl,
                capW=max(W - iw, 0.0) * MMSCFD_TO_MMMBTU * DELIVERY,
                capE=(eav - ff) * MMSCFD_TO_MMMBTU * DELIVERY_E, capF=ff * MMSCFD_TO_MMMBTU)
GAS_TABLES = (("up", ""), ("noup", "_noup"), ("none", "_none"), ("up_low", "_low"), ("noup80_low", "_noup80_low"),
              ("up_net", "_net"), ("up_nolng", "_nolng"), ("noup80_nolng", "_noup80_nolng"), ("up_indlow", "_indlow"),
              ("up_notema", "_notema"), ("noup80_notema", "_noup80_notema"), ("noup80", "_noup80"),
              ("up_v9p", "_v9p"), ("noup80_v9p", "_noup80_v9p"))
for case, suffix in GAS_TABLES:
    gas_rows = []
    for y in YEARS:
        p = pools(y, case)
        gas_rows.append([y, *(round(sup(k, y, case), 1) for k in GAS_SUP), round(industry(y, case), 1), round(p["iw"], 1),
                         round(p["ie"], 1), round(p["room"], 1), round(p_sankofa(y, case), 3), round(p["pw"], 3),
                         round(p["pe"], 3), round(DELIVERY, 4), round(p["capW"], 2), round(p["capE"], 2),
                         round(p["ff"], 1), round(p["capF"], 2)])
    write(f"gha_gas_supply{suffix}.csv", ["y", "jubilee_ten", "sankofa", "ngas", "shell_lng", "industry", "industry_west",
                                         "industry_east", "lng_room", "price_sankofa", "price_west", "price_east",
                                         "delivery_factor", "cap_west_mmmbtu", "cap_east_mmmbtu", "ff_west",
                                         "cap_ff_mmmbtu"], gas_rows)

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
# KTPP steam turbine, +110 to 330 MW combined cycle, Q1 2028 (ESP 2025): the open cycle retires, a 330 MW CCGT enters.
# EPM keeps an existing plant through its RetrYr when economic retirement is off (main.gms, vCap.fx for RetrYr >= y),
# so the open cycle's last year is 2027 (as AKSA_IPP 2027 and its conversion 2028)
setv("KTPP1_IPP", RetrYr=2027)
# yearly build limit of solar (v11, the user's decision of 21 Dec 2026: "un cap plus realiste ... pas 1GW par an"): the
# WAPP model's 250 MW a year (data_wapp; S. Siggini's single-country run: 225 MW a year plus 130 MW of solar with
# storage; Ghana added about 182 MW in 2025); candidates from 2027 (the committed 416 MW of 2026-28 aside)
WAPP_LIMITS = {"PV_CAND_Ghana": byg["PV_CAND_Ghana"][I["BuildLimitperYear"]]}
setv("PV_CAND_Ghana", BuildLimitperYear=250, StYr=2027)
# v11, after the review of 22 Dec 2026:
# - "OFSHORE_WIND_GHA" carried the onshore cost (1.3 USD m/MW, FOM 40,000): the WAPP model's own OffshoreWind default
#   (data_wapp pGenDataInputDefault: 3.0 USD m/MW, FOM 70,000)
setv("OFSHORE_WIND_GHA", Capex=3.0, FOMperMW=70000)
# - hydro candidates: none under construction in 2026 (Pwalugu, Juale, Hemang; the generic 604 MW): the named sites from
#   2033, the generic from 2035 (6-8 years of construction; data_wapp had 2027-2030)
for g_h, yh in (("Pwalugu", 2033), ("Juale", 2033), ("Hemang", 2033), ("HYD_CAND_GHA", 2035)):
    setv(g_h, StYr=yh)
# - an open-cycle candidate on LNG (data_wapp GT_Ghana: WAPP generic costs, 0.8 USD m/MW, heat rate 9.0, from 2030; it
#   had no capacity): up to 500 MW a year, as the combined-cycle candidate, 5,000 MW in all
setv("GT_Ghana", Capacity=5000, BuildLimitperYear=500)
# - existing thermal plants retire at 40 years at the latest (TAPCO 1997: 2037 instead of 2047; TT1PP 2009: 2049)
for g_t, r_t in byg.items():
    if r_t[I["Status"]] == "1" and r_t[I["tech"]] in ("CCGT", "OCGT", "ICE") and r_t[I["StYr"]] and r_t[I["RetrYr"]]:
        r_t[I["RetrYr"]] = num(min(int(float(r_t[I["RetrYr"]])), int(float(r_t[I["StYr"]])) + 40))
# second fuels (EPM fuel2 = the FuelIndex of resources/pTechFuel.csv for the plant's technology; the mapping of fuel2
# is enabled in main.gms since 18 Dec 2026, the user's approval): GRIDCo ESP 2025 PDF p. 44: "TAPCO, TICO, TT1PP,
# Sunon Asogli, Cenpower and Twin City can run on Natural gas, Light Crude Oil and DFO whilst KTPP runs on DFO and
# Natural Gas"; World Bank 2022 dispatch model (pGenDataExcel fuel2, HeatRate2): Karpowership on HFO, and the heat
# rates on the second fuel; where that model has none, the heat rate plus 0.5, the step of each of its pairs.
# LCO and DFO enter EPM as LFO (CCGT 21, OCGT 22) and Diesel (OCGT 12), HFO as HFO (OCGT 7). The WAPP model's fuel2 =
# LNG on Ghana's combined cycles (inactive until now) is cleared: one second fuel a plant, liquids being the fallback
# the study needs; more LNG reaches the system through the new gas plants.
for g in byg:
    byg[g][I["fuel2"]] = ""
    byg[g][I["HeatRate2"]] = ""
DUAL = {"TAPCO_IPP": (21, 8.82), "TICO": (21, 8.82), "SUNSONASOGLI_IPP": (21, 9.70), "SUNSONASOGLI2_IPP": (21, 8.70),
        "CENPOWER_IPP": (21, 8.80), "Amandi_IPP": (21, 8.72), "TT1PP": (22, 12.70), "KTPP1_IPP": (12, 11.70),
        "KARPOWERIII_IPP": (7, 9.00)}
for g, (idx, hr2) in DUAL.items():
    setv(g, fuel2=idx, HeatRate2=hr2)
# the plants of the Eastern enclave (Tema, Kpone; ESP 2025 Table 2.14 and PDF p. 70) and the new generic gas plants
# (at the Tema terminal) burn the East pool, fuel "LNG"; the others the West pool, fuel "Gas"
EAST = ["SUNSONASOGLI_IPP", "SUNSONASOGLI2_IPP", "CENPOWER_IPP", "CENPOWER2_IPP", "EarlyPower_U1_IPP", "EarlyPower_U2_IPP", "KTPP1_IPP",
        "TT1PP", "TT2PP", "CENIT_IPP", "AKSA_IPP_Conv", "CC_GAS_LNG_GHA", "GT_Ghana"]
for g in EAST:
    setv(g, fuel="LNG")

def newrow(g, tech, fuel, status, styr, retr, cap, hr, like, fuel2=None):
    r = list(byg[like]); r[I["g"]] = g; r[I["tech"]] = tech; r[I["fuel"]] = fuel; r[I["Status"]] = str(status)
    r[I["fuel2"]], r[I["HeatRate2"]] = (num(fuel2[0]), num(round(fuel2[1], 2))) if fuel2 else ("", "")
    r[I["StYr"]] = str(styr); r[I["RetrYr"]] = str(retr); r[I["Capacity"]] = num(float(cap))
    r[I["BuildLimitperYear"]] = num(float(cap)); r[I["HeatRate"]] = num(float(hr)) if hr else ""
    return r
CC_HR, OC_HR = 6.4, 9.0                                         # WAPP generic heat rates
added = [
    # ESP 2025 Table 6.4 and section 6.2.3 (printed pp. 94-95); Energy Outlook 2026 printed p. 29
    newrow("KTPP_CC", "CCGT", "LNG", 2, 2028, 2058, 330, CC_HR, "TAPCO_IPP", fuel2=(21, CC_HR + 0.5)),   # Tema: East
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
# forward flow (v11): the western gas plants without a liquid second fuel can burn LNG sent west by the WAGP, the fuel
# "LNGW" (FuelIndex 36 for combined cycles, 37 for open cycles in the data_ghana copy of pTechFuel), at their heat rate
LNGW_IDX = {"CCGT": 36, "OCGT": 37}
for r in gen_base:
    if r[I["fuel"]] == "Gas" and not r[I["fuel2"]] and r[I["tech"]] in LNGW_IDX and r[I["Status"]] in ("1", "2"):
        r[I["fuel2"]], r[I["HeatRate2"]] = num(LNGW_IDX[r[I["tech"]]]), r[I["HeatRate"]]
# a combined-cycle candidate in the West (v11, 22 Dec 2026): the generic candidate CC_GAS_LNG_GHA burns only the East
# pool, so on a CO2 path the model could replace the western plants (heat rate 8.3-8.5) only by new plants on LNG and
# Sankofa's gas looked stranded (run D1 before this candidate: 43% of the take-or-pay in 2032). New gas plants are sited
# where the gas lands (Rotan, 600 MW at Aboadze, committed for 2028; the Karpowership moved to Takoradi in 2019): the
# same generic plant on the West pool, LNG sent west as its second fuel; 500 MW a year as the LNG candidate, 3,000 MW in
# all (about what the West pool and the forward flow can feed at heat rate 6.4)
cc_west = newrow("CC_GAS_WEST_GHA", "CCGT", "Gas", 3, 2030, 2060, 3000, CC_HR, "CC_GAS_LNG_GHA",
                 fuel2=(LNGW_IDX["CCGT"], CC_HR))
cc_west[I["BuildLimitperYear"]] = byg["CC_GAS_LNG_GHA"][I["BuildLimitperYear"]]
gen_base.append(cc_west)
# nuclear (v11: a candidate in every run; the team agreed to include it if the CO2 limits cannot be met otherwise, D.
# Sahai and D. Chattopadhyay, 21 Dec 2026): one candidate (IPSMP 2023 Vol. 2 section 6.4.2: Strategy V, 2,688 MW in the
# mid-2030s, the bound used here), from 2036 (CCDR energy annex: nuclear "commissioned after 2035"), 1,000 MW a year at
# most; costs of IPSMP 2023 Vol. 2 Table 21 (printed p. 73) in 2016 dollars: capital cost with interest during
# construction 6,233 USD/kW, fixed O&M 100 USD/kW a year, variable O&M 2.3 USD/MWh, heat rate 10,300 Btu/kWh, life 40
# years (Table 11); fuel 1.28 USD/MMBtu (section 5.7.5); all times 1.307, US CPI-U 2016 to 2024 (240.0 to 313.7)
CPI_16_24 = 313.689 / 240.007
nuc = newrow("NUC_CAND_GHA", "Nuclear", "Uranium", 3, 2036, 2075, 2688, 10.3, "CC_GAS_LNG_GHA")
for k, v_ in (("z", "Ghana"), ("BuildLimitperYear", "1000"), ("Life", "40"), ("Capex", num(round(6.233 * CPI_16_24, 4))),
              ("FOMperMW", num(round(100e3 * CPI_16_24))), ("VOM", num(round(2.3 * CPI_16_24, 2))),
              ("RampUpRate", "0.15"), ("RampDnRate", "0.15"), ("ResLimShare", "0"), ("UnitSize", "")):
    nuc[I[k]] = v_
gen_base_nonuc = [list(r) for r in gen_base]
gen_base = gen_base + [nuc]
# zones: the South-West ("Ghana_SW", IPSMP 2023 zone South-West: Western, Western North, Central regions) holds the
# Aboadze and Takoradi plants, the Karpowership at Sekondi, Genser's mine plants (Tarkwa, Damang, Edikan, Wassa,
# Chirano; ESP 2025 Table 4.1), Rotan at Aboadze, and the Winneba and Gomoa solar plants; everything else is in the
# rest ("Ghana"). The solar candidate is split between the zones as the IPSMP 2023 limits on new solar by zone (Table
# 25: South-West 845 of 3,462.5 MW), the battery candidate the same way.
ZONE, ZONE_SW = "Ghana", ("Ghana" if ONE_ZONE else "Ghana_SW")
SW_PLANTS = {"TAPCO_IPP", "TAPCO_T3", "TICO", "Amandi_IPP", "KARPOWERIII_IPP", "Genser", "Rotan_Aboadze", "CC_GAS_WEST_GHA",
             "Winneba (BXC solar)_IPP", "Meinenergy_IPP"}
assert SW_PLANTS <= {r[I["g"]] for r in gen_base}, SW_PLANTS - {r[I["g"]] for r in gen_base}
SW_SOLAR = 845 / (1440 + 960 + 845 + 217.5)
def split_candidate(r, g_col, z_col, cols, sw_name):
    sw = list(r); sw[g_col] = sw_name; sw[z_col] = ZONE_SW; r = list(r)
    for c in cols:
        v = float(r[c] or 0)
        sw[c] = num(round(v * SW_SOLAR, 1)); r[c] = num(round(v * (1 - SW_SOLAR), 1))
    return [r, sw]
def write_gen(name, rows):
    out = []
    for r in rows:
        r = list(r)
        if r[I["g"]] in SW_PLANTS:
            r[I["z"]] = ZONE_SW
        out += (split_candidate(r, I["g"], I["z"], (I["Capacity"], I["BuildLimitperYear"]), "PV_CAND_SW")
                if r[I["g"]] == "PV_CAND_Ghana" and not ONE_ZONE else [r])
    write(name, h, out)
write_gen("gha_pGenDataInput.csv", gen_base)
gen_wapp = [list(r) for r in gen_base]
for r in gen_wapp:
    if r[I["g"]] in WAPP_LIMITS:
        r[I["BuildLimitperYear"]] = WAPP_LIMITS[r[I["g"]]]
write_gen("gha_build_wapp_pGenDataInput.csv", gen_wapp)
# renewable floor (sensitivity B1_refloor; gha_re_floor.py, Mission 300 Compact PDF pp. 7-8): the solar that takes
# solar and wind to 10% of the 2030 installed capacity of B1, committed in 2030 at the candidate's costs
RE_FLOOR = {r[0]: float(r[1]) for r in csv.reader(open(OUT / "gha_RE_floor.csv", encoding="utf-8")) if r[0] != "item"}
gen_ref = [list(r) for r in gen_base] + ([newrow("PV_Compact_2030", "PV", "Solar", 2, 2030, 2055,
                                                 round(RE_FLOOR["solar_to_add_mw"], 1), None, "PV_CAND_Ghana")]
                                         if RE_FLOOR["solar_to_add_mw"] > 0 else [])   # none when B1 meets the 10%
write_gen("gha_refloor_pGenDataInput.csv", gen_ref)
# solar without the WAPP model's total of 30,000 MW (no source given; D1 reaches it in 2040): 100,000 MW
gen_pvx = [list(r) for r in gen_base]
for r in gen_pvx:
    if r[I["g"]] == "PV_CAND_Ghana":
        r[I["Capacity"]] = r[I["BuildLimitperYear"]] = num(100000.0)
write_gen("gha_pvx_pGenDataInput.csv", gen_pvx)
# no new gas plants (sensitivity on D1): the generic gas candidates cannot be built; committed plants stay
gen_nng = [list(r) for r in gen_base]
for r in gen_nng:
    if r[I["g"]] in ("CC_GAS_LNG_GHA", "CC_GAS_WEST_GHA", "GT_Ghana", "AKSA_IPP_Conv"):
        r[I["Capacity"]] = r[I["BuildLimitperYear"]] = "0"
write_gen("gha_nonewgas_pGenDataInput.csv", gen_nng)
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
write_gen("gha_calib2025_pGenDataInput.csv", calib)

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
# calibration with the two 2025 outages of the Energy Outlook 2026 (diagnostic, calib2025_outages): Amandi "only used
# gas in January, June, July, September, October and December due to technical problems" (PDF p. 27) and TAPCO
# "underperformed considerably" (PDF p. 24): their availability set at their 2025 output (149 and 1,017 GWh, Figure 8,
# PDF p. 24) over 8,760 hours at their capacity (210 and 330 MW)
OUTAGES_2025 = {"Amandi_IPP": 149 / (210 * 8.76), "TAPCO_IPP": 1017 / (330 * 8.76)}
write("gha_calib2025_outages_pAvailabilityCustom.csv", ["g"] + MONTHS,
      [[r[0]] + [round(OUTAGES_2025[r[0]], 4)] * 12 if r[0] in OUTAGES_2025 else r for r in cal_av])
hd, rows_d = read("supply/pAvailabilityDefault.csv")
avd = [r[:3] + [r[3] if m in DRY else r[4] for m in range(1, 13)] for r in rows_d if r[0] == "Ghana"]
write("gha_pAvailabilityDefault.csv", hd[:3] + MONTHS, avd + ([] if ONE_ZONE else [[ZONE_SW] + r[1:] for r in avd]))

# ---- zone rows, fuels, caps, emissions -------------------------------------------------------------------------
def ghana_rows(rel, col=0, out=None, fix=None, both_zones=False):
    hh, rr = read(rel)
    sel = [r for r in rr if r[col] == "Ghana"]
    if fix:
        sel = [fix(hh, r) for r in sel]
    write(out, hh, sel + ([[ZONE_SW if i == col else v for i, v in enumerate(r)] for r in sel]
                          if both_zones and not ONE_ZONE else []))
    return hh, sel
# demand by zone: South-West 23.1% of the demand in 2025: 23.6% of domestic demand (IPSMP 2018 assumptions book,
# sheet DemandProjections_RefCase row 16, 2017 generation requirement by zone, without exports) and the exports to
# Cote d'Ivoire, which leave from the West (17.8% of exports in 2024, ESP 2025 Table 2.7; exports 2,451 of 27,015 GWh in
# 2025, Energy Statistics 2026 Table 3.8); then moved each year as the same book's South-West forecast over its
# national forecast without VALCO (4,618.7 GWh a year from 2023, the book's assumption), held after 2040; the same
# hourly shape in both zones (the IPSMP had one: "current available data did not allow ... LDCs at a zonal level")
wbz = openpyxl.load_workbook(STUDY / "Context/sources_inbox/ghana_power/zonal_demand/ec_ipsmp_2018_ipm_assumptions_book/"
                             "IPSMP_GH-IPM_v1.2018_Assumptions_Book.xlsx", data_only=True, read_only=True)
Z18 = {int(r[8]): (float(r[12]), float(r[13])) for r in wbz["DemandProjections_RefCase"].iter_rows(
    min_row=16, max_row=39, values_only=True) if isinstance(r[8], (int, float))}
assert abs(Z18[2017][0] - 3374.65) < 0.1 and abs(Z18[2040][1] - 43975.97) < 0.1
SW_2025 = (Z18[2017][0] / Z18[2017][1] * (27015 - 2451) + 376.8 / 2112.9 * 2451) / 27015
VALCO_18 = 4618.7
def sw_share(y):
    y = min(max(y, 2025), 2040)
    return SW_2025 * (Z18[y][0] / Z18[2025][0]) / ((Z18[y][1] - VALCO_18) / (Z18[2025][1] - VALCO_18))
def split_demand(hh, rows):
    if ONE_ZONE:
        return [[ZONE] + list(r)[1:] for r in rows]
    out = []
    for zone, f in ((ZONE, lambda y: 1 - sw_share(y)), (ZONE_SW, sw_share)):
        for r in rows:
            r = list(r); r[0] = zone
            for i, c in enumerate(hh):
                if c.isdigit() and r[i]:
                    r[i] = num(round(float(r[i]) * f(int(c)), 3))
            out.append(r)
    return out
hd_, dem_ = ghana_rows("load/pDemandForecast.csv", out="gha_pDemandForecast.csv")
write("gha_pDemandForecast.csv", hd_, split_demand(hd_, dem_))
# demand high and low (sensitivities): the Energy Outlook 2026 High and Low cases over its Base case for 2026 (PDF
# p. ii and p. 24: energy 31,267 and 26,984 over 28,992 GWh; peak 5,017 and 4,251 over 4,581 MW; the model's 2026 is
# 1.7% below that Base), applied to every year from 2026
for tag, (fe, fk) in {"high": (31267 / 28992, 5017 / 4581), "low": (26984 / 28992, 4251 / 4581)}.items():
    rows_ = []
    for r in dem_:
        r = list(r)
        for i, c in enumerate(hd_):
            if c.isdigit() and int(c) >= 2026 and r[i]:
                r[i] = num(round(float(r[i]) * (fk if r[1] == "Peak" else fe), 3))
        rows_.append(r)
    write(f"gha_dem{tag}_pDemandForecast.csv", hd_, split_demand(hd_, rows_))
ghana_rows("supply/pGenDataInputDefault.csv", out="gha_pGenDataInputDefault.csv", both_zones=True)
ghana_rows("supply/pCapexTrajectoriesDefault.csv", out="gha_pCapexTrajectoriesDefault.csv", both_zones=True)
# v11: GRIDCo's adequacy criterion, 18% (ESP 2025 Table 4.3), in the base (data_wapp: 10%)
write("gha_pPlanningReserveMargin.csv", ["c", "value"], [["Ghana", "0.18"]])
# planning reserve 18% (sensitivity): GRIDCo's adequacy criterion, "Reserve Capacity required for Supply Adequacy (18%
# of A)" (ESP 2025 Table 4.3); the WAPP model's 10% in the base
write("gha_res18_pPlanningReserveMargin.csv", ["c", "value"], [["Ghana", "0.18"]])
ghana_rows("reserve/pSpinningReserveReqCountry.csv", out="gha_pSpinningReserveReqCountry.csv")
hs, rs = read("supply/pStorageDataInput.csv")
st_wapp = [list(r) for r in rs if r[1] == "Ghana"]
st_base = [list(r) for r in st_wapp]
ib, ic = hs.index("BuildLimitperYear"), hs.index("Capacity")
i_dur = next(i for i, c in enumerate(hs) if c.strip() == "StorageDuration")
for r in st_base:                                   # v11: the WAPP model's yearly limit (250 MW) kept; 4 hours fixed
    if r[hs.index("Status")] == "3":                # (EPM: vCapStor = vCap x StorageDuration; CapacityMWh left empty)
        r[i_dur], r[hs.index("CapacityMWh")] = "4", ""
def write_st(name, rows):
    out = []
    for r in rows:
        out += (split_candidate(r, 0, 1, (hs.index("Capacity"), hs.index("BuildLimitperYear"), hs.index("CapacityMWh")),
                                "Storage_CAND_SW") if r[0].startswith("Storage_CAND") and not ONE_ZONE else [list(r)])
    write(name, hs, out)
write_st("gha_pStorageDataInput.csv", st_base)
write_st("gha_build_wapp_pStorageDataInput.csv", st_wapp)
st_ref = [list(r) for r in st_base]
bess = list(next(r for r in st_base if r[0].startswith("Storage_CAND")))
for k, v in (("g", "BESS_Compact_2030"), ("Status", "2"), ("StYr", "2030"), ("RetrYr", "2050"), ("Capacity", num(RE_FLOOR["battery_mw"])),
             ("BuildLimitperYear", num(RE_FLOOR["battery_mw"])), ("CapacityMWh", num(RE_FLOOR["battery_mwh"]))):
    bess[hs.index(k)] = v
bess[i_dur] = ""                                    # a committed battery with its MWh (EPM: not both)
st_ref.append(bess)
write_st("gha_refloor_pStorageDataInput.csv", st_ref)
# emission cap: the WAPP values are Mt, the equation is in t (base.gms eEmissionsCountry; main.gms: "tons");
# switched off (fApplyCountryCo2Constraint 0) until S1 sets its own path
he0, re_ = read("constraint/pEmissionsCountry.csv")
he = ["c"] + [str(y) for y in range(2026, 2051)]          # every year (v10): the data_wapp header holds 13 years
def _interp(hh, r, y):                                    # data_wapp's value of year y, linear between its years
    pts = sorted((int(c), float(v)) for c, v in zip(hh[1:], r[1:]))
    lo = max((p_ for p_ in pts if p_[0] <= y), default=pts[0]); hi = min((p_ for p_ in pts if p_[0] >= y), default=pts[-1])
    if lo[1] > 1e8 or hi[1] > 1e8:                        # 999999999: no cap
        return 999999999.0 if lo[1] > 1e8 and (y < hi[0] or hi[1] > 1e8) else hi[1]
    return lo[1] if hi[0] == lo[0] else lo[1] + (hi[1] - lo[1]) * (y - lo[0]) / (hi[0] - lo[0])
write("gha_pEmissionsCountry.csv", he, [[r[0]] + [(lambda v: "999999999" if v > 1e8 else num(round(v * 1e6)))(_interp(he0, r, int(c)))
                                                  for c in he[1:]] for r in re_ if r[0] == "Ghana"])
# liquid fuels: LCO and DFO at USD 100 a barrel, the Energy Commission's cost of the liquid fuel that replaces gas
# in 2026 (Energy Outlook 2026, Table 7, PDF p. 45: "DFO or LCO"), at 5.8 MMBtu a barrel: 17.24 USD/MMBtu, held;
# HFO: USD 95.30 a barrel delivered (Energy Outlook 2026 section 3.3.2, the 2026 assumption; GRIDCo ESP 2025 PDF
# p. 61: USD 605 a tonne) at 6.287 MMBtu a barrel (US EIA, heat content of residual fuel oil): 15.16 USD/MMBtu, held
LIQ = 100 / 5.8
HFO_PRICE = 95.30 / 6.287
hf, rf = read("supply/pFuelPrice.csv")
yi = {int(c): i for i, c in enumerate(hf) if c.isdigit()}
hm, rm = read("constraint/pMaxFuellimit.csv")
ym = {int(c): i for i, c in enumerate(hm) if c.isdigit()}
def fuel_tables(case):
    fp = []
    for r in rf:
        if r[0] != "Ghana":
            continue
        r = list(r)
        if r[1] in ("Gas", "LNG"):
            for y, i in yi.items():
                r[i] = num(round(pools(y, case)["pw" if r[1] == "Gas" else "pe"], 4))
        if r[1] == "HFO":
            for y, i in yi.items():
                r[i] = num(round(HFO_PRICE, 4))
        if r[1] == "Diesel":
            for y, i in yi.items():
                r[i] = num(round(LIQ, 4))
        fp.append(r)
    fp.append(["Ghana", "LFO"] + [""] * (len(hf) - 2))
    for y, i in yi.items():
        fp[-1][i] = num(round(LIQ, 4))
    fp.append(["Ghana", "LNGW"] + [""] * (len(hf) - 2))          # v11: LNG sent west by the WAGP, at the LNG price
    for y, i in yi.items():
        fp[-1][i] = num(round(pools(y, case)["pl"], 4))
    fp.append(["Ghana", "Uranium"] + [""] * (len(hf) - 2))       # v11: nuclear a candidate in every run
    for y, i in yi.items():
        fp[-1][i] = num(round(1.28 * 313.689 / 240.007, 4))
    mf = []
    for f, fn in (("Gas", lambda y: pools(y, case)["capW"]), ("LNG", lambda y: pools(y, case)["capE"]),
                  ("LNGW", lambda y: pools(y, case)["capF"])):
        r = ["Ghana", f] + [""] * (len(hm) - 2)
        for y, i in ym.items():                         # a zero would read as no limit (base.gms eFuelLimit)
            r[i] = num(max(round(fn(y), 4), 1e-6))
        mf.append(r)
    return fp, mf
fp, mf = fuel_tables("up")
write("gha_pFuelPrice.csv", hf, fp)
write("gha_pMaxFuellimit.csv", hm, mf)
for case, tag in (("noup", "B2"), ("none", "B3"), ("up_low", "GL1"), ("noup80_low", "GL2"), ("up_net", "SKN"),
                  ("up_nolng", "NOLNG"), ("noup80_nolng", "NOLNG2"), ("up_indlow", "INDLOW"),
                  ("up_notema", "NOTEMA"), ("noup80_notema", "NOTEMA2"), ("noup80", "NOUP80"),
                  ("up_v9p", "V9P"), ("noup80_v9p", "V9P2")):
    f_, m_ = fuel_tables(case)
    write(f"gha_{tag}_pFuelPrice.csv", hf, f_)
    write(f"gha_{tag}_pMaxFuellimit.csv", hm, m_)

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
write("gha_calib2025_pDemandForecast.csv", hd2, split_demand(hd2, cal_dem))
hp, rp = read("pSettings.csv")
INTX = () if ONE_ZONE else ("fEnableInternalExchange",)  # one zone: no exchange between internal zones
for r in rp:
    if ONE_ZONE and len(r) > 1 and r[1] == "fEnableInternalExchange":
        r[2] = "0"
# v11 (build_ghana.yaml sets the same in the base pSettings): the CO2 backstop of the team, 300 USD/t (D.
# Chattopadhyay, e-mail of 21 Dec 2026); the country spinning reserve on (GRIDCo requirement of data_wapp, plus 15% of
# the solar and wind output, sVREForecastErrorPct); the reserve margin of GRIDCo, 18% (ESP 2025 Table 4.3)
V11_SET = {"CO2backstop": "300", "fApplyCountrySpinReserveConstraint": "1", "sReserveMarginPct": "0.18"}
for r in rp:
    if len(r) > 2 and r[1] in V11_SET:
        r[2] = V11_SET[r[1]]
assert all(any(len(r) > 1 and r[1] == k for r in rp) for k in V11_SET)
cal_set = [list(r) for r in rp]
for r in cal_set:
    if len(r) > 1 and r[1] in ("fEnableCapacityExpansion",):
        r[2] = "0"
write("gha_calib2025_pSettings.csv", hp, cal_set)
# 2025 fuel: the base tables hold 2025 (the 2025 flows: Jubilee/TEN 87, Sankofa 239.7 at column I, N-Gas 89.5, no
# LNG; caps of the two pools sum to the 143.41 million MMBtu burned); the file is kept for the scenario's structure
write("gha_calib2025_pFuelPrice.csv", hf, [list(r) for r in fp])
# decarbonization runs D1-D3: the CO2 cap of gha_co2_path.py (from B1's emissions; PRIME-Gas PAD, PDF p. 55), in t;
# no cap to 2030 (the value data_wapp uses for "none"); the country constraint on, its backstop at 300 USD/t since v11
dpath = {int(r[0]): r[2] for r in csv.reader(open(OUT / "gha_D_path.csv", encoding="utf-8")) if r[0] != "y"}
# v11: -80% (PRIME-Gas) as a sensitivity
write("gha_Dm80_pEmissionsCountry.csv", he, [["Ghana"] + [num(round(float(dpath[int(y)]) * 1e6)) if dpath.get(int(y)) else "999999999"
                                                       for y in he[1:]]])
d_set = [list(r) for r in rp]                          # the base settings (build_ghana.yaml) with the CO2 cap on
for r in d_set:
    if len(r) > 1 and r[1] in ("fApplyCountryCo2Constraint",) + INTX:
        r[2] = "1"
write("gha_D_pSettings.csv", hp, d_set)
# ETIP path (sensitivity): Ghana's Energy Transition and Investment Plan (Sept 2023) has emissions "peak around mid
# 2030s and begin a rapid decline thereafter" to net zero by 2060 (executive summary); its power-sector path is given
# only as a chart: no cap to 2035, then a straight line from B1's 2035 emissions to zero in 2060 (gha_co2_path.py)
epath = {int(r[0]): (r[3] if len(r) > 3 else "") for r in csv.reader(open(OUT / "gha_D_path.csv", encoding="utf-8")) if r[0] != "y"}
write("gha_Detip_pEmissionsCountry.csv", he, [["Ghana"] + [num(round(float(epath[int(y)]) * 1e6)) if epath.get(int(y)) else "999999999"
                                                           for y in he[1:]]])
# CCDR path: the limits the team agreed on 21 Dec 2026, derived from the Ghana CCDR (gha_co2_path.py); the base since v11
kpath = {int(r[0]): (r[4] if len(r) > 4 else "") for r in csv.reader(open(OUT / "gha_D_path.csv", encoding="utf-8")) if r[0] != "y"}
# v11: the CCDR limits of the team, the Paris path of the base
write("gha_D_pEmissionsCountry.csv", he, [["Ghana"] + [num(round(float(kpath[int(y)]) * 1e6)) if kpath.get(int(y)) else "999999999"
                                                            for y in he[1:]]])
# ETIP plan (sensitivity, 22 Dec 2026; S. Pandey, e-mail "Re: Ghana least cost plan for PA check", 22 Dec 2026: the
# path through 2045 consistent with the ETIP, net zero by 2060): the CCDR limits to 2045, then a straight line from the
# 2045 limit to zero in 2060 (ETIP printed p. 4: power emissions negative by 2060)
k45 = float(kpath[2045])
write("gha_Detipplan_pEmissionsCountry.csv", he, [["Ghana"] + [
    num(round((k45 * (2060 - int(y)) / 15 if int(y) > 2045 else float(kpath[int(y)])) * 1e6)) if kpath.get(int(y)) else "999999999"
    for y in he[1:]]])
# shadow price of carbon (sensitivity on B1): the WAPP model's low and high paths (EPM resources pCarbonPrice_low and
# _high: World Bank 2017 guidance, 50 and 100 USD/t in 2030 in 2017 dollars, times 1.30), carbon price switched on
for tag in ("low", "high"):
    with open(HERE.parent / "epm" / "resources" / f"pCarbonPrice_{tag}.csv", encoding="utf-8-sig", newline="") as fh:
        cp = list(csv.reader(fh))
    write(f"gha_spc{tag}_pCarbonPrice.csv", cp[0], cp[1:])
spc_set = [list(r) for r in rp]
for r in spc_set:
    if len(r) > 1 and r[1] in ("fEnableCarbonPrice",) + INTX:
        r[2] = "1"
write("gha_spc_pSettings.csv", hp, spc_set)
# ---- sensitivities added on 18 Dec 2026 (ROADMAP phase 5, "not run" items) -------------------------------------
# solar pace: a yearly build limit on the solar candidate (split between the zones as its potential), between the
# WAPP model's 250 MW (build_wapp) and the pace D1 needs (about 2 GW a year in 2031-35, 4 GW in 2036-40)
for lim in (1000, 2000):
    g_ = [list(r) for r in gen_base]
    for r in g_:
        if r[I["g"]] == "PV_CAND_Ghana":
            r[I["BuildLimitperYear"]] = num(float(lim))
    write_gen(f"gha_pv{lim}_pGenDataInput.csv", g_)
# ETIP plan (sensitivity, 22 Dec 2026): Ghana's ETIP 2023 (printed p. 7) deploys solar "to reach 26 GW by 2040", then
# "at 5GW/yr in average to reach 146 GW by 2060". The Renewable Energy Master Plan 2026-2030 (Ministry of Energy and
# Green Transition, Aug 2026, Table E1, printed p. xi: 852 MWp utility and 214 MWp distributed solar) is about the base's
# 250 MW a year to 2030, which is kept. Two more candidates, same costs and profile as the base one: from 2031 at the
# pace that reaches 26 GW in 2040 (on top of the committed solar and the base candidate at 250 MW a year), and from
# 2041 at what takes the pace to 5 GW a year. No total limit on them. Batteries without a yearly limit (below).
pv0 = byg["PV_CAND_Ghana"]
pv_fixed_2040 = sum(float(r[I["Capacity"]] or 0) for r in gen_base if r[I["tech"]] == "PV" and r[I["Status"]] in ("1", "2")
                    and (not r[I["RetrYr"]] or int(float(r[I["RetrYr"]])) > 2040))
pv_base_2040 = float(pv0[I["BuildLimitperYear"]]) * (2040 - int(float(pv0[I["StYr"]])) + 1)
ETIP_PACE_2031 = round((26000.0 - pv_fixed_2040 - pv_base_2040) / 10, -1)
ETIP_PACE_2041 = 5000.0 - float(pv0[I["BuildLimitperYear"]]) - ETIP_PACE_2031
g_etip = [list(r) for r in gen_base]
for g_name, sy, pace in (("PV_ETIP_2031", 2031, ETIP_PACE_2031), ("PV_ETIP_2041", 2041, ETIP_PACE_2041)):
    r = newrow(g_name, "PV", "Solar", 3, sy, pv0[I["RetrYr"]], 100000.0, None, "PV_CAND_Ghana")
    r[I["BuildLimitperYear"]] = num(pace)
    g_etip.append(r)
write_gen("gha_etipplan_pGenDataInput.csv", g_etip)
# cheaper storage: the battery candidate's capex (per MW and per MWh) halved, which puts a 4-hour system in 2026 at
# about 120 USD/kWh against 240 at the WAPP model's costs; BNEF's 2025 survey: global average turnkey battery system
# 117 USD/kWh, four-hour systems 110 (Energy-Storage.news, "Battery storage system prices continue to fall sharply,
# BNEF and Ember reports find")
st_cheap = [list(r) for r in st_base]
for r in st_cheap:
    if r[0].startswith("Storage_CAND"):
        for k in ("Capex", "CapexMWh"):
            r[hs.index(k)] = num(round(float(r[hs.index(k)]) * 0.5, 6))
write_st("gha_stcheap_pStorageDataInput.csv", st_cheap)
# ETIP plan: the battery candidate without a yearly or total limit (100,000 MW), at the base costs
st_etip = [list(r) for r in st_base]
for r in st_etip:
    if r[0].startswith("Storage_CAND"):
        r[hs.index("Capacity")] = r[hs.index("BuildLimitperYear")] = num(100000.0)
write_st("gha_etipplan_pStorageDataInput.csv", st_etip)
# nuclear: one candidate in the South-West (IPSMP 2023 Vol. 2 section 6.4.2: Strategy II, 1,000 MW in SouthWestGH;
# Strategy V adds 2,688 MW in the mid-2030s, the bound used here), from 2034 (7 years of construction, Table 21, from
# 2027); costs of IPSMP 2023 Vol. 2 Table 21 (printed p. 73) in 2016 dollars: capital cost with interest during
# construction 6,233 USD/kW, fixed O&M 100 USD/kW a year, variable O&M 2.3 USD/MWh, heat rate 10,300 Btu/kWh, life
# 40 years (Table 11); fuel 1.28 USD/MMBtu (section 5.7.5); all times 1.307, US CPI-U 2016 to 2024 (240.0 to 313.7)
# nuclear: in gen_base since v11 (above); the sensitivity without it
write_gen("gha_nonuc_pGenDataInput.csv", gen_base_nonuc)
# trade with the neighbours: Cote d'Ivoire (from the South-West, Prestea-Abobo), Togo and Burkina Faso (from the
# rest) as external zones. Prices: the WAPP baseline of January 2026 (2026_NewFramework/Results/baseline,
# pHourlyPrice), mean of its representative days weighted by data_wapp pHours, its wet season (154 days) on June to
# October, its years interpolated and held after 2040; capped at 155 USD/MWh, LCO or DFO (17.24 USD/MMBtu) in the
# WAPP generic open cycle (9.0 MMBtu/MWh), the neighbours' costliest own supply (higher prices in the WAPP run are its
# unserved energy). Limits: the WAPP model's lines (pTransferLimit_100_2028: Cote d'Ivoire 117 MW, 569 from 2029; Togo 200;
# Burkina 220); exports less the 2024 contracted exports already in Ghana's demand (ESP 2025 Table 2.7: CIE 376.8,
# CEB 586.9, SONABEL 1,149.2 GWh, as mean MW). Annual trade share uncapped (1). Imports carry no CO2 in Ghana's cap.
EXT = {"IvoryCoast": (ZONE_SW, 376.8), "Togo": (ZONE, 586.9), "Burkina": (ZONE, 1149.2)}
P_CAP = round(LIQ * OC_HR, 1)
WAPP_RES = STUDY / "Context" / "sources_inbox" / "sharepoint_wapp" / "WAPP" / "2026_NewFramework" / "Results" / "baseline"
hh, rh = read("pHours.csv")
wday = {(r[0], r[1]): float(r[2]) for r in rh}
acc = {}
with open(WAPP_RES / "output_csv" / "pHourlyPrice.csv", encoding="utf-8-sig", newline="") as fh:
    for r in csv.DictReader(fh):
        if r["z"] in EXT:
            try:
                val = float(r["value"])
            except ValueError:                              # GAMS EPS: zero
                val = 0.0
            k = (r["z"], r["q"], int(r["y"]), r["t"])
            a = acc.setdefault(k, [0.0, 0.0]); w_ = wday[(r["q"], r["d"])]
            a[0] += min(val, P_CAP) * w_; a[1] += w_
WY = sorted({k[2] for k in acc})
def wapp_price(z, season, y, t):
    y = min(max(y, WY[0]), WY[-1])
    lo = max(x for x in WY if x <= y); hi = min(x for x in WY if x >= y)
    p = lambda yy: acc[(z, season, yy, t)][0] / acc[(z, season, yy, t)][1]
    return p(lo) if lo == hi else p(lo) + (p(hi) - p(lo)) * (y - lo) / (hi - lo)
HOURS = [f"t{h:02d}" for h in range(1, 25)]
with open(OUT / "gha_pHours.csv", encoding="utf-8", newline="") as fh:   # data_ghana's days (gha_timeseries.py)
    GHA_DAYS = sorted({r[1] for r in list(csv.reader(fh))[1:]}, key=int)
tp = []
for z in EXT:
    for m in range(1, 13):
        season = "wet" if 6 <= m <= 10 else "dry"
        for d in GHA_DAYS:
            for y in YEARS:
                tp.append([z, f"Q{m}", d, str(y)] + [num(round(wapp_price(z, season, y, t), 2)) for t in HOURS])
write("gha_trade_pTradePrice.csv", ["zext", "q", "d", "y"] + HOURS, tp)
lim = {"IvoryCoast": lambda y: 117 if y <= 2028 else 569, "Togo": lambda y: 200, "Burkina": lambda y: 220}
el = []
for z, (zi, gwh) in EXT.items():
    for m in MONTHS:
        for io in ("Import", "Export"):
            el.append([zi, z, m, io] + [num(round(lim[z](y) - (gwh / 8.76 if io == "Export" else 0.0), 1)) for y in YEARS])
write("gha_trade_pExtTransferLimit.csv", ["Internal zone", "External zone", "Seasons", "Import-Export"]
      + [str(y) for y in YEARS], el)
write("gha_trade_zext.csv", ["z"], [[z] for z in EXT])
write("gha_trade_pMaxAnnualExternalTradeShare.csv", ["y", "Ghana"], [[str(y), "1"] for y in YEARS])
for tag, base in (("trade", rp), ("Dtrade", d_set)):
    s_ = [list(r) for r in base]
    for r in s_:
        if len(r) > 1 and r[1] in ("fEnableExternalExchange",) + INTX:
            r[2] = "1"
    write(f"gha_{tag}_pSettings.csv", hp, s_)
# ---- scenario tables, new files ---------------------------------------------------------------------------------
CAL = [("y", "y_calib2025.csv", "gha_calib2025_y.csv"),
       ("pSettings", "pSettings_calib2025.csv", "gha_calib2025_pSettings.csv"),
       ("pGenDataInput", "supply/pGenDataInput_calib2025.csv", "gha_calib2025_pGenDataInput.csv"),
       ("pDemandForecast", "load/pDemandForecast_calib2025.csv", "gha_calib2025_pDemandForecast.csv"),
       ("pAvailability", "supply/pAvailabilityCustom_calib2025.csv", "gha_calib2025_pAvailabilityCustom.csv"),
       ("pFuelPrice", "supply/pFuelPrice_calib2025.csv", "gha_calib2025_pFuelPrice.csv")]
# v11 (22 Dec 2026): the core cases on the inputs the team agreed on 21 Dec 2026. "No upgrade" is the team's Sankofa
# table (noup80, GNPC's outlook less 80 MMscfd in 2028-35); the Paris path is the CCDR limits of the team (D_CAP);
# nuclear is a candidate in every run. Sensitivities: v9's no-upgrade case (270 MMscfd to 2036, contract price; B2_270),
# the -80% path of PRIME-Gas (m80), v9's gas prices (v9p), no nuclear on the path (nonuc), and those of v9-v10.
def fuel_files(tag, name):
    return [("pFuelPrice", f"supply/pFuelPrice_{name}.csv", f"gha_{tag}_pFuelPrice.csv"),
            ("pMaxFuellimit", f"constraint/pMaxFuellimit_{name}.csv", f"gha_{tag}_pMaxFuellimit.csv")]
SANKOFA_CASES = {"B2_noupgrade": fuel_files("NOUP80", "B2_noupgrade"), "B3_nosankofa": fuel_files("B3", "B3_nosankofa")}
D_CAP = [("pEmissionsCountry", "constraint/pEmissionsCountry_D.csv", "gha_D_pEmissionsCountry.csv"),
         ("pSettings", "pSettings_D.csv", "gha_D_pSettings.csv")]
D_M80 = [("pEmissionsCountry", "constraint/pEmissionsCountry_Dm80.csv", "gha_Dm80_pEmissionsCountry.csv"),
         ("pSettings", "pSettings_D.csv", "gha_D_pSettings.csv")]
D_ETIP = [("pEmissionsCountry", "constraint/pEmissionsCountry_Detip.csv", "gha_Detip_pEmissionsCountry.csv"),
          ("pSettings", "pSettings_D.csv", "gha_D_pSettings.csv")]
ETIP_PLAN = [("pEmissionsCountry", "constraint/pEmissionsCountry_Detipplan.csv", "gha_Detipplan_pEmissionsCountry.csv"),
             ("pSettings", "pSettings_D.csv", "gha_D_pSettings.csv"),
             ("pGenDataInput", "supply/pGenDataInput_etipplan.csv", "gha_etipplan_pGenDataInput.csv"),
             ("pStorageDataInput", "supply/pStorageDataInput_etipplan.csv", "gha_etipplan_pStorageDataInput.csv")]
HYDRO_LOW = [("pAvailability", "supply/pAvailabilityCustom_hydro_low.csv", "gha_hydro_low_pAvailabilityCustom.csv")]
DEM = {t: [("pDemandForecast", f"load/pDemandForecast_dem{t}.csv", f"gha_dem{t}_pDemandForecast.csv")] for t in ("high", "low")}
SPC = {t: [("pCarbonPrice", f"constraint/pCarbonPrice_spc{t}.csv", f"gha_spc{t}_pCarbonPrice.csv"),
           ("pSettings", "pSettings_spc.csv", "gha_spc_pSettings.csv")] for t in ("low", "high")}
PV_PACE = {k: [("pGenDataInput", f"supply/pGenDataInput_pv{k}.csv", f"gha_pv{k}_pGenDataInput.csv")] for k in (1000, 2000)}
ST_CHEAP = [("pStorageDataInput", "supply/pStorageDataInput_stcheap.csv", "gha_stcheap_pStorageDataInput.csv")]
NONUC = [("pGenDataInput", "supply/pGenDataInput_nonuc.csv", "gha_nonuc_pGenDataInput.csv")]
TRADE = [("zext", "trade/zext_trade.csv", "gha_trade_zext.csv"),
         ("pExtTransferLimit", "trade/pExtTransferLimit_trade.csv", "gha_trade_pExtTransferLimit.csv"),
         ("pTradePrice", "trade/pTradePrice_trade.csv", "gha_trade_pTradePrice.csv"),
         ("pMaxAnnualExternalTradeShare", "trade/pMaxAnnualExternalTradeShare_trade.csv",
          "gha_trade_pMaxAnnualExternalTradeShare.csv")]
B2F = SANKOFA_CASES["B2_noupgrade"]
SENS = {
    # Sankofa
    "B2_270": fuel_files("B2", "B2_270"), "D2_270": D_CAP + fuel_files("B2", "B2_270"),
    "B1_sknet": fuel_files("SKN", "sknet"),
    # gas
    "B1_gaslow": fuel_files("GL1", "gaslow"), "B2_gaslow": fuel_files("GL2", "B2_gaslow"),
    "D1_gaslow": D_CAP + fuel_files("GL1", "gaslow"),
    "B1_nolng": fuel_files("NOLNG", "nolng"), "B2_nolng": fuel_files("NOLNG2", "B2_nolng"),
    "B1_notema": fuel_files("NOTEMA", "notema"), "B2_notema": fuel_files("NOTEMA2", "B2_notema"),
    "D1_notema": D_CAP + fuel_files("NOTEMA", "notema"), "D2_notema": D_CAP + fuel_files("NOTEMA2", "B2_notema"),
    "B1_indlow": fuel_files("INDLOW", "indlow"), "D1_indlow": D_CAP + fuel_files("INDLOW", "indlow"),
    "B1_v9p": fuel_files("V9P", "v9p"), "B2_v9p": fuel_files("V9P2", "B2_v9p"),
    # demand and hydro
    "B1_demhigh": DEM["high"], "B1_demlow": DEM["low"], "D1_demlow": D_CAP + DEM["low"],
    "hydro_low": HYDRO_LOW, "D1_hydrolow": D_CAP + HYDRO_LOW,
    # solar, storage, nuclear, gas plants
    "B1_pv1000": PV_PACE[1000], "D1_pv1000": D_CAP + PV_PACE[1000], "D2_pv1000": D_CAP + B2F + PV_PACE[1000],
    "D1_pv2000": D_CAP + PV_PACE[2000],
    "B1_stcheap": ST_CHEAP, "D1_stcheap": D_CAP + ST_CHEAP, "D1_nonuc": D_CAP + NONUC,
    "B1_refloor": [("pGenDataInput", "supply/pGenDataInput_refloor.csv", "gha_refloor_pGenDataInput.csv"),
                   ("pStorageDataInput", "supply/pStorageDataInput_refloor.csv", "gha_refloor_pStorageDataInput.csv")],
    "D1_nonewgas": D_CAP + [("pGenDataInput", "supply/pGenDataInput_nonewgas.csv", "gha_nonewgas_pGenDataInput.csv")],
    # CO2 paths and prices
    "D1_m80": D_M80, "D2_m80": D_M80 + B2F, "D1_etip": D_ETIP, "D2_etip": D_ETIP + B2F,
    "D1_etipplan": ETIP_PLAN, "D2_etipplan": ETIP_PLAN + B2F,
    "B1_spclow": SPC["low"], "B1_spchigh": SPC["high"],
    # trade
    "B1_trade": TRADE + [("pSettings", "pSettings_trade.csv", "gha_trade_pSettings.csv")],
    "B2_trade": TRADE + [("pSettings", "pSettings_trade.csv", "gha_trade_pSettings.csv")] + B2F,
    "D1_trade": D_CAP[:1] + TRADE + [("pSettings", "pSettings_Dtrade.csv", "gha_Dtrade_pSettings.csv")],
}
VARIANTS = {**SANKOFA_CASES,
    "D1": D_CAP, "D2_noupgrade": D_CAP + B2F, "D3_nosankofa": D_CAP + SANKOFA_CASES["B3_nosankofa"],
    **SENS,
    "calib2025_outages": [x for x in CAL if x[0] != "pAvailability"]
                         + [("pAvailability", "supply/pAvailabilityCustom_calib2025_outages.csv",
                             "gha_calib2025_outages_pAvailabilityCustom.csv")],
}
params = list(dict.fromkeys([p_ for p_, _, _ in CAL] + [p_ for items in VARIANTS.values() for p_, _, _ in items]))
cols = ["calib2025"] + list(VARIANTS)
tab = []
for p_ in params:
    row = [p_, next((path for q, path, _ in CAL if q == p_), "")]
    row += [next((path for q, path, _ in VARIANTS[v] if q == p_), "") for v in VARIANTS]
    tab.append(row)
write("gha_scenarios.csv", ["paramNames"] + cols, tab)
def _first_use(seen, variants):                      # a file shared by several variants is written once
    for v, items in variants.items():
        for p_, path, src in items:
            seen.setdefault(path, [path, f"extracted/{src}", v, p_])
    return seen
write("gha_scenario_files.csv", ["path", "from", "scenario", "input"],
      list(_first_use({path: [path, f"extracted/{src}", "calib2025", p_] for p_, path, src in CAL}, VARIANTS).values()))
# v11: emission factors on the higher heating value, as the model's MMBtu (gas at 1,100 Btu/scf; heat rates checked
# against the fuel burned in 2025, Energy Outlook 2026): US EPA, GHG Emission Factors Hub (2024), Table 1, kg CO2 per
# MMBtu: natural gas 53.06, residual fuel oil No. 6 75.10, crude oil 74.54 (LFO: light crude oil and DFO), distillate
# No. 2 73.96 (Diesel); the EPM resource had the IPCC net-calorific values (gas 0.0592), about 11% higher. LNGW, the LNG
# sent west, as gas. Read through config.csv (input_readers.gms: pFuelCarbonContent, pTechFuel), not the resources
RES = HERE.parent / "epm" / "resources"
with open(RES / "pFuelCarbonContent.csv", encoding="utf-8-sig", newline="") as fh:
    fc = list(csv.reader(fh))
EF = {"Gas": 0.05306, "LNG": 0.05306, "HFO": 0.07510, "LFO": 0.07454, "Diesel": 0.07396}
fc_out = [[r[0], num(EF[r[0]]) if r[0] in EF else r[1]] for r in fc[1:] if r]
fc_out.append(["LNGW", num(EF["LNG"])])
write("gha_pFuelCarbonContent.csv", fc[0], fc_out)
with open(RES / "pTechFuel.csv", encoding="utf-8-sig", newline="") as fh:
    tf = list(csv.reader(fh))
assert not any(r and r[0] in ("CCGT", "OCGT") and r[1] == "LNGW" for r in tf)
assert max(int(float(r[4])) for r in tf[1:] if r and r[4]) < min(LNGW_IDX.values())
write("gha_pTechFuel.csv", tf[0], [r for r in tf[1:] if r] + [["CCGT", "LNGW", "0", "0", str(LNGW_IDX["CCGT"])],
                                                             ["OCGT", "LNGW", "0", "0", str(LNGW_IDX["OCGT"])]])
hc, rc = read("config.csv")
write("gha_config.csv", hc, [list(r) for r in rc] + [
    ["Fuel CO2 content, HHV (Unit: tCO2/MMBtu)", "pFuelCarbonContent", "supply/pFuelCarbonContent.csv"],
    ["Technology-fuel map with LNGW (Unit: index)", "pTechFuel", "supply/pTechFuel.csv"]])
# the two trade tables that current EPM reads and data_wapp lacks: headers only, as in data_test
write("gha_pContractedTradeFlag.csv", ["zone1", "zone2", "q", "value"], [])
write("gha_pContractedTradeEnergy.csv", ["zone1", "zone2", "q"], [])
write("gha_new_files.csv", ["path", "from"], [["trade/pContractedTradeFlag.csv", "extracted/gha_pContractedTradeFlag.csv"],
                                              ["trade/pContractedTradeEnergy.csv", "extracted/gha_pContractedTradeEnergy.csv"],
                                              ["supply/pFuelCarbonContent.csv", "extracted/gha_pFuelCarbonContent.csv"],
                                              ["supply/pTechFuel.csv", "extracted/gha_pTechFuel.csv"]])
write("gha_zcmap.csv", ["z", "c"], [[ZONE, "Ghana"]] + ([] if ONE_ZONE else [[ZONE_SW, "Ghana"]]))
write("gha_y.csv", ["y"], [[y] for y in MODEL_YEARS])
# hourly shapes of gha_timeseries.py for both zones
for name in ("pDemandProfile", "pVREProfile"):
    with open(OUT / f"gha_{name}.csv", encoding="utf-8", newline="") as fh:
        pr = list(csv.reader(fh))
    write(f"gha_z_{name}.csv", pr[0], pr[1:] + ([] if ONE_ZONE else [[ZONE_SW] + r[1:] for r in pr[1:] if r[0] == ZONE]))
# transfer limits between the zones, MW: IPSMP 2023 Table 29 (Vol. 2 PDF p. 90), firm (N-1) transfer capability
# between the South-West and the other zones, 2023-25 and 2026-40, held after; plus the gas pipeline as power: the
# reverse flow (to the rest) and, from 2028, the forward flow (to the South-West) at the heat rate of the eastern
# combined cycles. Variant linkN: the non-firm (N) values; variant rf_high: reverse flow at 225 MMscfd.
TTC = {"firm": {"out": (614, 1084), "in": (527, 891)}, "N": {"out": (2049, 2461), "in": (1731, 2007)}}
east_cc = [r for r in gen_base if r[I["g"]] in EAST and r[I["tech"]] == "CCGT" and r[I["Status"]] == "1"]
HR_LINK = sum(float(r[I["HeatRate"]]) * float(r[I["Capacity"]]) for r in east_cc) / sum(float(r[I["Capacity"]]) for r in east_cc)
MW_PER_MMSCFD = 1100 / 24 * DELIVERY / HR_LINK          # western gas: MMBtu an hour per MMscfd, delivered, over MMBtu/MWh
def links(ttc="firm", rf=RF_BASE, ff=FF_WEST):
    rows_ = []
    for z, z2, d in ((ZONE_SW, ZONE, "out"), (ZONE, ZONE_SW, "in")):
        for q in MONTHS:
            vals = []
            for y in YEARS:
                v = TTC[ttc][d][0 if y <= 2025 else 1]
                v += rf * MW_PER_MMSCFD if d == "out" else (ff * MW_PER_MMSCFD * DELIVERY_E / DELIVERY
                                                            if y >= 2028 else 0.0)
                vals.append(num(round(v, 1)))
            rows_.append([z, z2, q] + vals)
    return rows_
if not ONE_ZONE:                                          # v9: two zones (with one zone, no link: build_ghana.yaml)
    write("gha_pTransferLimit.csv", ["z", "z2", "q"] + [str(y) for y in YEARS], links())
    write("gha_linkN_pTransferLimit.csv", ["z", "z2", "q"] + [str(y) for y in YEARS], links("N"))
    write("gha_rfhigh_pTransferLimit.csv", ["z", "z2", "q"] + [str(y) for y in YEARS], links(rf=RF_HIGH))
    # no LNG at all ("_notema"): no forward flow to the West from 2028 either (it carries Tema's LNG), as in 2026-27
    write("gha_notema_pTransferLimit.csv", ["z", "z2", "q"] + [str(y) for y in YEARS], links(ff=0.0))
    # losses on the transfers: 1%, small because the demand already holds the transmission losses (4.0% in 2025,
    # Energy Statistics 2026 Table 3.10); EPM needs a positive value when the zones exchange
    write("gha_pLossFactorInternal.csv", ["z", "z2", "2018", "2050"], [[ZONE_SW, ZONE, "0.01", "0.01"],
                                                                         [ZONE, ZONE_SW, "0.01", "0.01"]])

for y in (2025, 2026, 2028, 2030, 2035, 2040):
    p = pools(y)
    print(y, "west cap %.1f price %.2f | east cap %.1f price %.2f | LNG room %.0f | South-West demand %.1f%%" % (
        p["capW"], p["pw"], p["capE"], p["pe"], p["room"], 100 * sw_share(y)))
print("one zone" if ONE_ZONE else "link: %.2f MW per MMscfd (eastern combined cycles at %.2f MMBtu/MWh)" % (
    MW_PER_MMSCFD, HR_LINK), "| model years", MODEL_YEARS)
print("gas delivery factor", round(DELIVERY, 4))
print("PV yield MWh/MW", round(PV_YIELD), "existing PV factor", round(PV_FACTOR, 4),
      "hydro plan CF", {k: round(v, 4) for k, v in PLAN.items()})
print("plants", len(gen_base), "calibration fleet", len(calib), "MW",
      round(sum(float(r[I["Capacity"]] or 0) for r in calib)))
