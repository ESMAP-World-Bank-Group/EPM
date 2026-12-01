"""Representative weeks for Greater Malé: 1 or 2 weeks per season, 168 hours each, from 00:00.

    C:\\GAMS\\52\\GMSPython\\python.exe make_repweeks.py 1      -> outputs_week1/
    C:\\GAMS\\52\\GMSPython\\python.exe make_repweeks.py 2      -> outputs_week2/

Why weeks: EPM (planning mode) starts each representative block with an empty battery and
carries the charge hour by hour to the end of the block. With a 168-hour block the battery
can move energy between days (only the first night of each week starts with an empty battery).

Input: outputs/1_prepare/timeseries_clean.csv (step 1 of the rep-day workflow, same data as
the 10 rep days). Candidate weeks: every 7 x 24 hours from START_HOUR on any day, all hours in one
season and in calendar order (no week crosses 31 Dec -> 1 Jan, which is not consecutive).

Selection: every candidate (1 week) or pair of non-overlapping candidates (2 weeks) is scored
with the Poncelet objective: for each of the 7 series of the rep-day MILP and 30 bins, the
difference between the share of the season's hours above the bin and the weighted share of
the chosen hours above it, summed. With 2 weeks the weights (whole days, each week at least
7 days, adding up to the season's days) are chosen in the same search. All candidates are
scored, so the result is the exact optimum and the same on every run.

Output (outputs_week<N>/): repweeks.csv, energy_check.csv, energy_check_by_season.csv,
compare_with_repdays.csv, and the EPM files pHours.csv, load/pDemandProfile.csv,
supply/pVREProfile.csv with hours t001..t168 (weights in pHours = days / 7 per hour, see block_weights).
"""
import sys

import numpy as np
import pandas as pd

import config as cfg
from step1_prepare_input import profile_columns

N_WEEKS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
OUT = cfg.ROOT / f"outputs_week{N_WEEKS}"
START_HOUR = 1          # hour 1 = 00:00-01:00 (agreed 15 Nov 2026; 06:00 = hour 7 was the first test)
WEEK_H = 168
MIN_DAYS = 7            # 2 weeks: each week stands for at least 7 days
LABELS = [f"t{h:03d}" for h in range(1, WEEK_H + 1)]
SERIES = list(cfg.PONCELET_SERIES) + list(cfg.CORR_SERIES)  # the 7 MILP series


def candidates(ts, season):
    """Start row of every 168-hour block from START_HOUR whose hours are all in the season, in order."""
    in_season = (ts["season"] == season).to_numpy()
    starts = []
    for i in np.flatnonzero(in_season & (ts["hour"] == START_HOUR).to_numpy()):
        if i + WEEK_H <= len(ts) and in_season[i:i + WEEK_H].all():
            starts.append(i)
    return np.array(starts)


def exceed_shares(ts, season, starts):
    """L (season share above each bin) and A (each candidate's share above it), as in the MILP."""
    s = ts[ts["season"] == season]
    L, A = [], []
    for c in SERIES:
        x = s[c].to_numpy()
        bins = x.min() + (x.max() - x.min()) / (cfg.N_BINS + 1) * np.arange(1, cfg.N_BINS + 1)
        L.append((x[:, None] > bins).mean(axis=0))
        v = ts[c].to_numpy()
        blocks = np.stack([v[i:i + WEEK_H] for i in starts])          # (n_cand, 168)
        A.append((blocks[:, :, None] > bins).mean(axis=1))           # (n_cand, bins)
    return np.concatenate(L), np.concatenate(A, axis=1)


def select(ts, season):
    starts = candidates(ts, season)
    days = int((ts["season"] == season).sum() / 24)
    L, A = exceed_shares(ts, season, starts)
    if N_WEEKS == 1:
        err = np.abs(A - L).sum(axis=1)
        k = int(err.argmin())
        return [(starts[k], days)], err[k], len(starts)

    # 2 weeks: all non-overlapping pairs, all whole-day weights w1 (w2 = days - w1)
    w1 = np.arange(MIN_DAYS, days - MIN_DAYS + 1)
    f = w1 / days                                                     # share of the first week
    best = (np.inf, None)
    for a in range(len(starts)):
        b = np.arange(a + 1, len(starts))
        b = b[starts[b] - starts[a] >= WEEK_H]
        if not len(b):
            continue
        mix = f[None, :, None] * A[a][None, None, :] + (1 - f)[None, :, None] * A[b][:, None, :]
        err = np.abs(mix - L).sum(axis=2)                             # (n_b, n_w)
        j, k = np.unravel_index(err.argmin(), err.shape)
        if err[j, k] < best[0]:
            best = (err[j, k], [(starts[a], int(w1[k])), (starts[b[j]], int(days - w1[k]))])
    n_pairs = sum(int((starts[a + 1:] - starts[a] >= WEEK_H).sum()) for a in range(len(starts)))
    return best[1], best[0], n_pairs


def block_weights(wdays):
    """168 hourly weights adding up to wdays x 24 exactly in floating point (EPM checks sum == 8760):
    wdays / 7 rounded to 1/1024 h (exact in binary), the remainder on the block's last hour."""
    a = round(wdays / 7 * 1024) / 1024
    return [a] * (WEEK_H - 1) + [wdays * 24 - a * (WEEK_H - 1)]


def hour_weights(ts, picks):
    """Weight of each of the 8,760 hours: days / 7 on the chosen hours, 0 elsewhere."""
    w = np.zeros(len(ts))
    for season, blocks in picks.items():
        for start, wdays in blocks:
            w[start:start + WEEK_H] = block_weights(wdays)
    return w


def validate(ts, w):
    """Energy error per year and season, and duration-curve NRMSE, for weighted hours."""
    m = w > 0
    energy, seasonal = [], []
    for s in profile_columns():
        x = ts[s].to_numpy()
        rep_mean = np.average(x[m], weights=w[m])
        dc_o = np.sort(x)[::-1]
        order = np.argsort(-x[m])
        cum = np.cumsum(w[m][order]) - w[m][order] / 2                  # rank midpoints of each hour
        dc_r = np.interp(np.arange(len(x)) + 0.5, cum, x[m][order])
        energy.append({"series": s, "mean_original": x.mean(), "mean_rep": rep_mean,
                       "energy_error_pct": 100 * (rep_mean / x.mean() - 1),
                       "dc_nrmse_pct": 100 * np.sqrt(np.mean((dc_o - dc_r) ** 2)) / (x.max() - x.min())})
        for season in sorted(ts["season"].unique()):
            q = (ts["season"] == season).to_numpy()
            r = np.average(x[q & m], weights=w[q & m])
            seasonal.append({"series": s, "q": f"Q{season}", "mean_original": x[q].mean(), "mean_rep": r,
                             "energy_error_pct": 100 * (r / x[q].mean() - 1)})
    return pd.DataFrame(energy), pd.DataFrame(seasonal)


def daily_pv_check(ts, w):
    """Battery-relevant: spread of daily PV energy (cloudy days) in the year vs the weighted rep days."""
    day = ts.assign(w=w).groupby("day_of_year").agg(pv=("Male_PV", "mean"), w=("w", "sum"))
    full = np.sort(day["pv"].to_numpy())
    rep = day[day["w"] > 0]
    order = np.argsort(rep["pv"].to_numpy())
    cum = np.cumsum(rep["w"].to_numpy()[order]) / 24
    return {f"daily_PV_p{p}": (np.percentile(full, p),
                               np.interp(p / 100 * 365, cum - cum[0] / 2, rep["pv"].to_numpy()[order]))
            for p in (5, 25, 50)}


def write_epm(ts, picks):
    (OUT / "load").mkdir(parents=True, exist_ok=True)
    (OUT / "supply").mkdir(parents=True, exist_ok=True)
    ph, dem, vre = [], [], []
    for season, blocks in picks.items():
        for n, (start, wdays) in enumerate(blocks, 1):
            q, d = f"Q{season}", f"d{n}"
            sl = slice(start, start + WEEK_H)
            ph.append([q, d] + block_weights(wdays))
            for zone, ez in cfg.EPM_ZONES.items():
                dem.append([ez, q, d] + list(ts[f"Load_{zone}"].to_numpy()[sl].round(cfg.EPM_DECIMALS)))
                for et, tech in cfg.EPM_TECHS.items():
                    vre.append([ez, et, q, d] + list(ts[f"{zone}_{tech}"].to_numpy()[sl].round(cfg.EPM_DECIMALS)))
    pd.DataFrame(ph, columns=["q", "d"] + LABELS).to_csv(OUT / "pHours.csv", index=False)
    pd.DataFrame(dem, columns=["z", "q", "d"] + LABELS).sort_values(["z", "q", "d"], kind="stable") \
        .to_csv(OUT / "load" / "pDemandProfile.csv", index=False)
    pd.DataFrame(vre, columns=["z", "tech", "q", "d"] + LABELS).to_csv(OUT / "supply" / "pVREProfile.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    ts = pd.read_csv(cfg.DIR_PREPARE / "timeseries_clean.csv").sort_values(["day_of_year", "hour"]).reset_index(drop=True)
    assert len(ts) == 8760

    picks, rows = {}, []
    for season in sorted(ts["season"].unique()):
        blocks, err, n = select(ts, season)
        picks[season] = sorted(blocks)
        for k, (start, wdays) in enumerate(picks[season], 1):
            rows.append({"q": f"Q{season}", "d": f"d{k}", "start": f"{ts.at[start, 'date']} {START_HOUR - 1:02d}:00",
                         "end": f"{ts.at[start + WEEK_H - 1, 'date']} {(START_HOUR - 2) % 24:02d}:00", "weight_days": wdays,
                         "weight_per_hour": round(wdays / 7, 6), "objective": round(err, 4), "n_searched": n})
        print(f"[weeks] Q{season}: searched {n} options, objective {err:.4f}")
    rep = pd.DataFrame(rows)

    # checks, as in step 3
    days_in = ts.groupby("season").size() / 24
    for season, blocks in picks.items():
        assert sum(wd for _, wd in blocks) == days_in[season], f"Q{season} weights"
    w = hour_weights(ts, picks)
    assert w.sum() == 8760, w.sum()

    energy, seasonal = validate(ts, w)
    # same metrics for the 10 rep days, computed the same way
    rd = pd.read_csv(cfg.DIR_REPDAYS / "repdays.csv")
    w10 = ts["day_of_year"].map(rd.set_index("day_of_year")["weight"]).fillna(0).to_numpy()
    e10, s10 = validate(ts, w10)
    comp = energy[["series", "energy_error_pct", "dc_nrmse_pct"]].merge(
        e10[["series", "energy_error_pct", "dc_nrmse_pct"]], on="series", suffixes=("_weeks", "_10days"))
    pv = pd.DataFrame([{"check": k, "year": a, "weeks": b} for k, (a, b) in daily_pv_check(ts, w).items()])
    pv["10days"] = [v[1] for v in daily_pv_check(ts, w10).values()]

    rep.to_csv(OUT / "repweeks.csv", index=False)
    energy.to_csv(OUT / "energy_check.csv", index=False)
    seasonal.merge(s10[["series", "q", "energy_error_pct"]], on=["series", "q"], suffixes=("", "_10days")) \
        .to_csv(OUT / "energy_check_by_season.csv", index=False)
    comp.to_csv(OUT / "compare_with_repdays.csv", index=False)
    pv.to_csv(OUT / "daily_pv_check.csv", index=False)
    write_epm(ts, picks)

    print(rep.to_string(index=False))
    print(comp.round(2).to_string(index=False))
    print(pv.round(3).to_string(index=False))
    print(f"[weeks] wrote {OUT}")


if __name__ == "__main__":
    main()
