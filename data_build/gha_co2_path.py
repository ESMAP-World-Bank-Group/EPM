"""CO2 cap of the decarbonization runs D1-D3, from the emissions of the baseline run B1.

Rule (World Bank, PRIME-Gas PAD, P515614, June 2026, Annex 4 para 2, PDF p. 55): "an 80 percent reduction in GHG
emissions by 2040 vis-a-vis a reference scenario without any GHG emission constraints, [...] and a net zero emissions
target by 2060". Applied to Ghana:
  - to 2030: no cap (the plan to 2030 is committed; the NDC targets 2030);
  - 2031-2040: straight line from B1's 2030 emissions to 20% of B1's 2040 emissions;
  - 2041-2060: straight line from there to zero in 2060 (2045: 15%, 2050: 10% of B1's 2040 emissions).
The same cap for D1, D2 and D3: the path belongs to the country, not to the gas case.
Variant ETIP (Energy Transition and Investment Plan, Sept 2023, executive summary: emissions "peak around mid 2030s
and begin a rapid decline thereafter", net zero by 2060; its power path is only a chart): no cap to 2035, then a
straight line from B1's 2035 emissions to zero in 2060.
Variant CCDR: the limits the team agreed on 21 Dec 2026 (S. Siggini, e-mail "Re: Ghana least cost plan for PA
check", 21 Dec 2026, "derived from the CCDR note"; confirmed by S. Pandey and D. Sahai, same thread): 5.62 Mt in 2031
to 4 Mt in 2040 and 3.77 Mt in 2045 (CCDR energy annex: "4 Mton CO2eq in 2040", Table 1, PDF p. 3); no cap to 2030;
after 2045 held at the 2045 value (placeholder: the team's runs stop in 2045). It replaces the straight line of the
first CCDR run (21 Dec 2026, B1's 2030 emissions to 4 Mt in 2040).

Usage (epm_env): python -I gha_co2_path.py B1_RUN_DIR   ->  extracted/gha_D_path.csv (y, b1_mt, cap_mt, etip_mt, ccdr_mt)
"""
import csv, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import gams.transfer as gt

run = Path(sys.argv[1])
e = gt.Container(str(run / "epmresults.gdx"))["pEmissionsZone"].records
b1 = {}
for _, r in e.iterrows():                                # Mt, summed over the zones of Ghana
    if str(r.iloc[0]).startswith("Ghana"):
        b1[int(r.iloc[1])] = b1.get(int(r.iloc[1]), 0.0) + float(r.iloc[-1])
e30, e40 = b1[2030], b1[2040]
end40 = 0.2 * e40


def cap(y):
    if y <= 2030:
        return None
    if y <= 2040:
        return e30 + (end40 - e30) * (y - 2030) / 10
    return end40 * max(0.0, (2060 - y) / 20)


def etip(y):
    return None if y <= 2035 else b1[2035] * max(0.0, (2060 - y) / 25)


CCDR_TEAM = {2031: 5.624503906, 2032: 5.409226842, 2033: 5.272776906, 2034: 5.102383471, 2035: 4.940320479,
             2036: 4.742382764, 2037: 4.556155942, 2038: 4.332469307, 2039: 4.182194187, 2040: 4.0,
             2041: 3.991613106, 2042: 3.966198508, 2043: 3.921750961, 2044: 3.85609037, 2045: 3.766848439}


def ccdr(y):
    if y <= 2030:
        return None
    return CCDR_TEAM.get(y, CCDR_TEAM[2045])


out = Path(__file__).parent / "extracted" / "gha_D_path.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["y", "b1_mt", "cap_mt", "etip_mt", "ccdr_mt"])
    for y in range(2025, 2051):                          # every year (v10): the rules are formulas of B1's years
        cy, ey, ky = cap(y), etip(y), ccdr(y)
        w.writerow([y, round(b1[y], 4) if y in b1 else "", "" if cy is None else round(cy, 4),
                    "" if ey is None else round(ey, 4), "" if ky is None else round(ky, 4)])
print(f"B1 run {run.parent.name}/{run.name}: 2030 {e30:.3f} Mt, 2040 {e40:.3f} Mt; cap 2035 {cap(2035):.3f}, "
      f"2040 {cap(2040):.3f}, 2045 {cap(2045):.3f}, 2050 {cap(2050):.3f} Mt; ETIP 2040 {etip(2040):.3f}, 2050 "
      f"{etip(2050):.3f} Mt; CCDR 2035 {ccdr(2035):.3f}, 2040 {ccdr(2040):.3f} Mt -> {out.name}")
