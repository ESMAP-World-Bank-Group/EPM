# -*- coding: utf-8 -*-
"""Hourly series of Ghana for 2025 and the representative days of the Ghana model (12 months x 5 days).

    python -I data_build/gha_timeseries.py STUDY_DIR      (STUDY_DIR = ghana_2026, holding Context/)

Needs numpy and gams.transfer (epm_env or gams_env). Writes in data_build/extracted/:
  gha_hourly_2025.csv        8,760 hours: month, day, hour, load_mw, pv, wind
  gha_repdays_selection.csv  per month: the 5 days kept, their kind, weight, and the search error
  gha_pHours.csv, gha_pDemandProfile.csv, gha_pVREProfile.csv    EPM tables
  gha_repdays_quality.csv    duration-curve and mean-day checks against the 8,760 hours

Sources (every number below is read from these files, nothing typed):
- Load shape: hourly system load of 2022, 8,760 h, from the World Bank's 2022 Ghana dispatch model
  (T. Nikolakakis; sharepoint Country models/Ghana/2022 runs/1.UpdatedPPAs (27Mar)/WB_EPM_8_5.gdx, pDemandData;
  peak 3,469 MW = Energy Commission system peak 2022, Energy Statistics 2026 Table 3.9).
- 2025 level, month by month: Energy Commission, Energy Outlook for Ghana 2026, Figure 1 (actual peak 2025 by month,
  PDF p. 16) and Figure 2 (actual consumption 2025 by month, incl. losses, PDF p. 17). The 2022 hours of each month
  are moved by one affine map, a x + b, so that the month's highest hour and its energy equal 2025's. Calendar:
  2025 day d takes 2022 day d (both years have 365 days; weekdays are not aligned).
- PV and wind: Renewables.ninja, MERRA-2, 2022, hourly UTC (= Ghana time), capacity 1
  (Context/sources_inbox/vre/ninja_2022; fetch_vre_ninja.py gives sites and settings). PV is the mean of four sites
  weighted by the IPSMP 2023 reference PV limit of their zone (Vol. 2 Table 25, printed p. 78): North 1,440 MW,
  South-East 960, South-West 845, Ashanti 217.5. Wind: Anloga, the IPSMP's wind zone (Table 24).

Method (as cameroon_2026 select_repdays.py, Poncelet et al. 2017, months each on their own):
- special days, kept as observed with weight 1: the day of the month's highest hourly load; the day of the lowest
  daily PV (the next lowest if it is the peak day);
- 3 more days chosen among the others (D candidates) with integer weights >= 1 summing to D, by exact search over
  all day sets and weight sets, minimising the gap between the duration curves of the candidates and of the weighted
  days: load, PV, wind, and the three products of deviations (load-PV, load-wind, PV-wind), 40 bins each, hours
  strictly above each bin; ties: the smaller energy gap, then the earlier days;
- the 3 selected days of each series are scaled by one factor so that the weighted days give the month's energy,
  capped at the month's highest hour (special days unchanged);
- pDemandProfile: load over the 2025 highest hour; pVREProfile: output per MW; pHours: the day's weight per hour.
"""
import csv, itertools, json, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

STUDY = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
OUT = HERE / "extracted"; OUT.mkdir(exist_ok=True)
GDX = STUDY / "Context/sources_inbox/sharepoint_country_models/Ghana/2022 runs/1.UpdatedPPAs (27Mar)/WB_EPM_8_5.gdx"
NINJA = STUDY / "Context/sources_inbox/vre/ninja_2022"
# Energy Outlook 2026, Figures 1 and 2 (PDF pp. 16-17): 2025 actual, January to December
PEAK_2025 = [4044, 4007, 4073, 3967, 4044, 3955, 3722, 3664, 3900, 4095, 4102, 4283]          # MW
ENERGY_2025 = [2370, 2131, 2432, 2307, 2353, 2159, 2101, 2012, 2098, 2249, 2336, 2466]        # GWh
PV_W = {"north": 1440.0, "southeast": 960.0, "southwest": 845.0, "ashanti": 217.5}           # IPSMP Table 25
N_SEL, N_BINS = 3, 40

# ---- hourly series -------------------------------------------------------------------------------------------
import warnings; warnings.filterwarnings("ignore")
import gams.transfer as gt
rec = gt.Container(str(GDX))["pDemandData"].records
load22 = rec.iloc[:, -1].to_numpy(float)
assert load22.size == 8760 and abs(load22.max() - 3469) < 1, (load22.size, load22.max())

def ninja(name):
    js = json.loads((NINJA / f"{name}_2022.json").read_text(encoding="utf-8"))
    keys = sorted(js["data"], key=int)                       # epoch milliseconds, UTC
    assert len(keys) == 8760 and int(keys[0]) == 1640995200000   # 2022-01-01 00:00 UTC
    return np.array([js["data"][k]["electricity"] for k in keys], float)

pv = sum(w * ninja(f"pv_{k}") for k, w in PV_W.items()) / sum(PV_W.values())
wind = ninja("wind_anloga")
days = [date(2025, 1, 1) + timedelta(d) for d in range(365)]
month_of_day = np.array([d.month for d in days])
month_h = np.repeat(month_of_day, 24)
load = np.empty(8760)
for m in range(1, 13):
    k = month_h == m
    x = load22[k]
    A = np.array([[x.max(), 1.0], [x.sum(), k.sum()]]); bvec = np.array([PEAK_2025[m - 1], ENERGY_2025[m - 1] * 1e3])
    a, b = np.linalg.solve(A, bvec)
    load[k] = a * x + b
    assert load[k].min() > 0, m
assert abs(load.sum() / 1e3 - sum(ENERGY_2025)) < 1 and abs(load.max() - max(PEAK_2025)) < 1e-6

with open(OUT / "gha_hourly_2025.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n"); w.writerow(["month", "day", "hour", "load_mw", "pv", "wind"])
    for i in range(8760):
        d = days[i // 24]
        w.writerow([d.month, d.day, i % 24, round(load[i], 3), round(pv[i], 5), round(wind[i], 5)])

# ---- selection -----------------------------------------------------------------------------------------------
L, P, W = (s.reshape(365, 24) for s in (load, pv, wind))

def above(curve_days, lo, hi):
    """hours strictly above each of N_BINS bins (evenly spaced from lo to hi), per day: (days, bins)"""
    bins = np.linspace(lo, hi, N_BINS)
    return (curve_days[:, :, None] > bins[None, None, :]).sum(1)

sel_rows, ph_rows, dp_rows, vre_rows = [], [], [], []
quality = []
for m in range(1, 13):
    idx = np.where(month_of_day == m)[0]
    peak_day = idx[np.argmax(L[idx].max(1))]
    order = idx[np.argsort(P[idx].sum(1), kind="stable")]
    minpv_day = next(d for d in order if d != peak_day)
    special = sorted([peak_day, minpv_day])
    cand = np.array([d for d in idx if d not in special])
    D = cand.size
    series = [L[cand], P[cand], W[cand]]
    means = [s.mean() for s in series]
    dev = [s - mu for s, mu in zip(series, means)]
    curves = series + [dev[0] * dev[1], dev[0] * dev[2], dev[1] * dev[2]]
    H = np.concatenate([above(c, c.min(), c.max()) for c in curves], axis=1).astype(float)   # (D, 6*N_BINS)
    target = H.sum(0)
    weights = np.array([c for c in itertools.product(range(1, D - 1), repeat=N_SEL) if sum(c) == D], float)
    e_tot = np.array([s.sum() for s in series[:3]])
    best = None
    for combo in itertools.combinations(range(D), N_SEL):
        hs = H[list(combo)]                                     # (3, B)
        err = np.abs(target[None, :] - weights @ hs).sum(1)     # (nw,)
        j = int(np.argmin(err))
        e = err[j]
        if best is None or e < best[0] - 1e-9 or (abs(e - best[0]) <= 1e-9):
            en = np.array([(weights[j][:, None] * s[list(combo)]).sum() for s in series[:3]])
            egap = float(np.abs(en / e_tot - 1).sum())
            if best is None or e < best[0] - 1e-9 or egap < best[2] - 1e-12:
                best = (e, combo, egap, weights[j])
    err, combo, egap, wsel = best
    chosen = [int(cand[c]) for c in combo]
    # rescale, capped: the selected days of each series give the month's energy with the special days as observed
    sc = {}
    for name, S in (("load", L), ("pv", P), ("wind", W)):
        month_e = S[idx].sum()
        fixed = S[special].sum()
        sel = S[chosen] * wsel[:, None]
        cap = S[idx].max()
        f = (month_e - fixed) / sel.sum()
        for _ in range(50):                                     # raise the factor on the hours under the cap
            v = np.minimum(S[chosen] * f, cap)
            got = (v * wsel[:, None]).sum()
            if abs(got - (month_e - fixed)) < 1e-6 * month_e:
                break
            f *= (month_e - fixed) / got
        sc[name] = np.minimum(S[chosen] * f, cap)
    kept = [(special[0], "special", 1.0), (special[1], "special", 1.0)] + [(c, "selected", wv) for c, wv in zip(chosen, wsel)]
    kept.sort(key=lambda t: t[0])
    for k, (dd, kind, wt) in enumerate(kept, 1):
        role = ("peak_load" if dd == peak_day else "min_pv") if kind == "special" else "selected"
        sel_rows.append([m, k, days[dd].isoformat(), role, int(wt), round(err / (24 * D * len(curves)), 5), round(egap, 5)])
        q, dlab = f"Q{m}", str(k)
        if kind == "special":
            lv, pvv, wv_ = L[dd], P[dd], W[dd]
        else:
            j = chosen.index(dd)
            lv, pvv, wv_ = sc["load"][j], sc["pv"][j], sc["wind"][j]
        ph_rows.append([q, dlab] + [int(wt)] * 24)
        dp_rows.append(["Ghana", q, dlab] + [round(v / load.max(), 6) for v in lv])
        vre_rows.append(["Ghana", "PV", q, dlab] + [round(v, 5) for v in pvv])
        vre_rows.append(["Ghana", "OnshoreWind", q, dlab] + [round(v, 5) for v in wv_])
assert sum(sum(r[2:]) for r in ph_rows) == 8760, sum(sum(r[2:]) for r in ph_rows)

T = [f"t{h:02d}" for h in range(1, 25)]
def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(header); w.writerows(rows)
write("gha_repdays_selection.csv", ["month", "d", "date_2025", "kind", "weight", "curve_error_share", "energy_gap"], sel_rows)
write("gha_pHours.csv", ["q", "d"] + T, ph_rows)
write("gha_pDemandProfile.csv", ["z", "q", "d"] + T, dp_rows)
write("gha_pVREProfile.csv", ["z", "tech", "q", "d"] + T, vre_rows)

# ---- quality: the weighted days against the 8,760 hours -------------------------------------------------------
wts = np.array([v for r in ph_rows for v in r[2:]], float)   # one per hour of the representative days
rep = {"load": np.array([v for r in dp_rows for v in r[3:]]) * load.max(),
       "pv": np.array([v for r in vre_rows if r[1] == "PV" for v in r[4:]]),
       "wind": np.array([v for r in vre_rows if r[1] == "OnshoreWind" for v in r[4:]])}
full = {"load": load, "pv": pv, "wind": wind}
for k in full:
    x = np.sort(full[k])[::-1]
    r = np.repeat(rep[k], wts.astype(int)); r = np.sort(r)[::-1]
    dc = float(np.sqrt(np.mean((x - r) ** 2)) / (x.max() - x.min()))
    en = float((rep[k] * wts).sum() / full[k].sum() - 1)
    quality.append([k, round(dc, 5), round(en, 6), round(float(r.max() / x.max() - 1), 5)])
write("gha_repdays_quality.csv", ["series", "duration_curve_rmse_over_range", "energy_gap", "max_gap"], quality)
for q in quality:
    print(q)
print("months done; hours", sum(sum(r[2:]) for r in ph_rows), "peak", round(load.max(), 1), "energy GWh", round(load.sum() / 1e3, 1))
