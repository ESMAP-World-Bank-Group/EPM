"""Full-year 2023 hourly wind and solar series for the v6.6 rerun of the representative days (step 3a).

The representative days are selected on these series, and the model profiles of the new days are read from them, so
the corrections approved on 24 December 2026 (rerun table, block "Rerun of the representative days (step 3a)") are
applied to the whole year BEFORE the selection.

    python series_v66.py            build the series (fetches two Renewables Ninja points once, then cached)

Onshore wind, one capacity factor series per zone, UTC
  Shape
    Türkiye, nine zones: observed hourly output of the licensed plants (EPIAS real-time generation per plant,
      Data/Turkey/epias_plants), summed by model zone and divided by the capacity of the plants already producing at
      that hour (a plant counts from its first hour of output in 2023; one that produces in the first week counts
      from 1 January). A zone needs at least MIN_TR_ZONE_MW of producing capacity on average, otherwise it keeps the
      Renewables Ninja series of its centroid (as today).
    Romania, Bulgaria, Hungary: observed hourly output (ENTSO-E, Data/resources/atlas_region/entsoe_wind); the fleets
      were stable over 2023, so the output itself is the shape.
    Georgia: Renewables Ninja at the Kartli wind farm (Gori) instead of the country centre, same settings as the
      original fetch (MERRA-2, Gamesa G114 2 MW, 100 m, UTC). The Georgian centroid is fetched again with the same
      settings to check that they reproduce the original series.
    Azerbaijan: Renewables Ninja at the centroid, unchanged. The Khizi-Absheron farm point was fetched and set
      aside: its seasons (lowest in summer) contradict the observed output of that farm in 2026 (highest in July
      and August), which the centroid series follows.
    Armenia and Nakhchivan: Renewables Ninja at the centroid, unchanged (no wind area defined).
  Level and seasons
    Türkiye: the v6.6 yearly target of the zone (deck_generators/8611614f/wind_dig/rerun_values.json, "annual",
      the observed 2025 zone level raised to the 2019 to 2025 national mean), split between the quarters in the
      proportions of the observed 2019 to 2025 quarterly capacity factors of the zone (EPIAS plants, computed
      here). The "q" values of that file are not used: they hold the seasons of the Ninja profile.
    Romania, Bulgaria, Hungary: the observed 2019 to 2025 quarterly capacity factors of session B
      (deck_generators/9c712bd7/wind_topo/out/obs_quarter_cf.csv). Their flat availability rows (0.685, 0.685,
      0.733) go to 1 in the companion availability file, so the level is not corrected twice.
    Georgia: the v6.6 yearly level, quarterly proportions of the observed Kartli farm 2019 to 2025 (same file).
    Armenia, Azerbaijan, Nakhchivan: the v6.6 yearly level of the zone (profile mean on the current days),
      seasons of the shape series.
  Each quarter is scaled to its target with hours capped at 1 and the quarterly energy kept.

Offshore wind: the Renewables Ninja onshore series of the zone centroid (the shape v6.6 uses), scaled to the v6.6
yearly level of the zone's offshore profile. No method change.

Solar PV, one capacity factor series per zone, UTC
  Renewables Ninja 2023 at the zone centroid (Hungary: the Ninja file of the Hungarian cache), then
  1. seasons: each month scaled so that its share of the yearly energy equals the target: the zone's quarterly
     shares of the v6.6 profile (the Global Solar Atlas shares at the plants, rerun table line 38 reopened), split
     between the three months of the quarter in proportion to the country's Global Solar Atlas monthly yield at the
     fleet (deck_generators/9c712bd7/solar_topo/out/gsa_monthly_fleet.csv);
  2. daily width (Türkiye, Romania, Bulgaria, Hungary): every day stretched in time around its own centroid by the
     month's ratio k = observed spread / Ninja spread of the national curve (spread = standard deviation in hours
     of the mean daily curve of the month), daily energy kept, hours capped at 1. Observed: EPIAS licensed plants
     (Türkiye, national), ENTSO-E (Romania, Bulgaria, Hungary). The Turkish Ninja curve is the zone series weighted
     by the observed zone output. Caucasus zones: no observed curve, unchanged;
  3. level: the v6.6 yearly level of the zone's PV profile.

Files (Data/repdays_v66/series): wind_onshore_2023.parquet, wind_offshore_2023.parquet, pv_2023.parquet (8,760 UTC
hours x zones, capacity factors), series_meta.json (rule, source, targets and factors by zone), series_qa.md.
Nothing in the repository or in epm/input is written.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EPM = HERE.parents[3]
BS = EPM.parent
DATA = EPM / "epm" / "input" / "data_blacksea"
OUT = BS / "Data" / "repdays_v66" / "series"
RES = BS / "Data" / "resources" / "atlas_region"
DG = BS / "deck_generators"
NINJA1 = EPM / "pre-analysis" / "output_workflow" / "blacksea_run1" / "ninja"
HU_NINJA = BS / "Data" / "EU" / "cache_entso_e" / "ninja_hungary"
TR_PLANTS = BS / "Data" / "Turkey" / "epias_plants"
RERUN_VALUES = DG / "8611614f" / "wind_dig" / "rerun_values.json"
OBS_Q_CF = DG / "9c712bd7" / "wind_topo" / "out" / "obs_quarter_cf.csv"
GSA_MONTHLY = DG / "9c712bd7" / "solar_topo" / "out" / "gsa_monthly_fleet.csv"
SITES_DIR = OUT / "ninja_sites"

YEAR = 2023
IDX = pd.date_range("%d-01-01" % YEAR, periods=8760, freq="h", tz="UTC")
Q = ((IDX.month - 1) // 3 + 1).to_numpy()
M = IDX.month.to_numpy()
QH = np.array([(Q == q).sum() for q in (1, 2, 3, 4)], dtype=float)  # hours per quarter, 2023
HOURS = ["t%02d" % i for i in range(1, 25)]
TR = ["Trakia", "NorthWest", "WestAna", "WestMed", "CenterAna", "CenterBlack", "EastMed", "SouthEast", "EastAna"]
ZONES = TR + ["Romania", "Bulgaria", "Hungary", "Georgia", "Armenia", "AzerbaijanMain", "Nakhchivan"]
COUNTRY = {**{z: "TR" for z in TR}, "Romania": "RO", "Bulgaria": "BG", "Hungary": "HU", "Georgia": "GE",
           "Armenia": "AM", "AzerbaijanMain": "AZ", "Nakhchivan": "AZ"}
ENTSOE_ISO = {"Romania": "RO", "Bulgaria": "BG", "Hungary": "HU"}
MIN_TR_ZONE_MW = 100.0
FIRST_WEEK = pd.Timestamp("%d-01-08" % YEAR, tz="UTC")

# Renewables Ninja, settings of the original fetch (vre_pipeline.get_renewables_ninja defaults)
NINJA_WIND = dict(dataset="merra2", capacity=1, height=100, turbine="Gamesa+G114+2000", local_time="false")
SITES = {  # (lat, lon); farms of the Global Energy Monitor wind register used by session B
    "Georgia_centroid_check": (42.3, 43.4),     # NEW_ZONE_CENTROIDS of run_blacksea_data.py, to check the settings
    "Georgia_Kartli": (42.0270, 44.0460),        # Kartli wind farm, in service (Ruisi 206 MW planned next to it)
    "AzerbaijanMain_KhiziAbsheron": (40.5557, 49.4929),  # Khizi-Absheron wind farm, 240 MW, in service since 2026
}
SITE_OF_ZONE = {"Georgia": "Georgia_Kartli"}  # Khizi-Absheron fetched for the record, not used (see top)


def fail(msg):
    sys.exit("series_v66: " + msg)


# ------------------------------------------------------------------------------------------------ helpers
def scale_capped(x, target, cap=1.0, tol=1e-10):
    """x scaled so that its mean equals target, hours capped at cap, energy of the capped hours given to the rest."""
    x = np.asarray(x, dtype=float)
    if target <= 0 or x.mean() <= 0:
        fail("cannot scale a series with mean %.4f to %.4f" % (x.mean(), target))
    y = x * (target / x.mean())
    for _ in range(100):
        over = y > cap
        if not over.any():
            break
        y[over] = cap
        free = ~over & (y > 0)
        missing = target * len(y) - y.sum()
        if missing <= tol * len(y) or not free.any():
            break
        y[free] *= 1 + missing / y[free].sum()
    if abs(y.mean() - target) > 1e-6 or y.max() > cap + 1e-9:
        fail("capped scaling did not converge (mean %.6f against %.6f)" % (y.mean(), target))
    return y


def scale_quarters(x, targets):
    """Each calendar quarter of x scaled to its target mean, capped at 1."""
    y = np.empty_like(np.asarray(x, dtype=float))
    for q in (1, 2, 3, 4):
        m = Q == q
        y[m] = scale_capped(np.asarray(x)[m], targets[q - 1])
    return y


def fill_gaps(s):
    """Short gaps interpolated; gaps above 6 h take the mean of the same hour a week before and after."""
    v = s.to_numpy(dtype=float).copy()
    na = np.isnan(v)
    if not na.any():
        return s
    run = pd.Series(na).ne(pd.Series(na).shift()).cumsum()
    size = pd.Series(na).groupby(run).transform("size").to_numpy()
    for i in np.where(na & (size > 6))[0]:
        sides = [v[j] for j in (i - 168, i + 168) if 0 <= j < len(v) and not np.isnan(v[j])]
        if sides:
            v[i] = np.mean(sides)
    return pd.Series(v, index=s.index).interpolate(limit_direction="both")


def ninja_run1(tech):
    """Renewables Ninja 2023 of the original fetch: DataFrame 8,760 UTC hours x zones."""
    df = pd.read_csv(NINJA1 / ("vre_rninja_blacksea_%s.csv" % tech), usecols=["zone", "month", "day", "hour", str(YEAR)])
    out = {}
    df = df[~((df["month"] == 2) & (df["day"] == 29))]  # the file holds leap years too; 2023 has no 29 February
    for z, g in df.groupby("zone"):
        if len(g) != 8760:
            fail("Ninja %s %s: %d rows" % (tech, z, len(g)))
        t = pd.to_datetime(dict(year=YEAR, month=g["month"], day=g["day"], hour=g["hour"]), utc=True)
        s = pd.Series(g[str(YEAR)].to_numpy(float), index=t).sort_index()
        if not s.index.equals(IDX):
            fail("Ninja %s %s: hours are not the UTC hours of %d" % (tech, z, YEAR))
        out[z] = s.to_numpy()
    if tech == "solar":
        hu = pd.read_csv(HU_NINJA / "vre_rninja_hungary_solar.csv")
        if list(hu.columns) != ["zone", "month", "day", "hour", str(YEAR)] or len(hu) != 8760:
            fail("Hungarian Ninja solar file: unexpected layout")
        if not ((hu["month"].to_numpy() == IDX.month) & (hu["day"].to_numpy() == IDX.day)
                & (hu["hour"].to_numpy() == IDX.hour)).all():
            fail("Hungarian Ninja solar file: rows are not the hours of %d in order" % YEAR)
        out["Hungary"] = hu[str(YEAR)].to_numpy(float)
    return pd.DataFrame(out, index=IDX)


def v66_profiles():
    """v6.6 profile file and current day weights: {(zone, tech): (profile rows indexed by q,d, weights)}."""
    ph = pd.read_csv(DATA / "pHours.csv").set_index(["q", "d"])[HOURS]
    vp = pd.read_csv(DATA / "supply" / "pVREProfile_v66.csv")
    out = {}
    for (z, t), g in vp.groupby(["zone", "tech"]):
        g = g.set_index(["season", "daytype"])[HOURS]
        out[(z, t)] = (g, ph.loc[g.index])
    return out


def level(prof):
    g, w = prof
    return float((g.to_numpy() * w.to_numpy()).sum() / w.to_numpy().sum())


def quarter_shares(prof):
    g, w = prof
    e = (g.to_numpy() * w.to_numpy()).sum(axis=1)
    qs = np.array([e[np.array([i[0] == "Q%d" % q for i in g.index])].sum() for q in (1, 2, 3, 4)])
    return qs / qs.sum()


# ------------------------------------------------------------------------------------------------ Ninja sites
def ninja_sites():
    """Renewables Ninja 2023 wind at SITES, fetched once (token of pre-analysis/config/api_tokens.ini), cached."""
    SITES_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (lat, lon) in SITES.items():
        p = SITES_DIR / ("wind_%s_%d.csv" % (name, YEAR))
        if not p.exists():
            import requests
            sys.path.insert(0, str(EPM / "pre-analysis" / "pipelines"))
            from vre_pipeline import load_api_token  # noqa: E402
            token = load_api_token("renewables_ninja")
            url = ("https://www.renewables.ninja/api/data/wind?lat=%s&lon=%s&date_from=%d-01-01&date_to=%d-12-31"
                   "&dataset=%s&capacity=%s&height=%s&turbine=%s&local_time=%s&format=json"
                   % (lat, lon, YEAR, YEAR, NINJA_WIND["dataset"], NINJA_WIND["capacity"], NINJA_WIND["height"],
                      NINJA_WIND["turbine"], NINJA_WIND["local_time"]))
            r = requests.get(url, headers={"Authorization": "Token %s" % token}, timeout=120)
            if r.status_code != 200:
                fail("Renewables Ninja %s: HTTP %d" % (name, r.status_code))
            data = r.json()["data"]
            t = pd.to_datetime([int(k) for k in data], unit="ms", utc=True)
            v = [d["electricity"] for d in data.values()]
            pd.DataFrame({"time_utc": t, "cf": v}).sort_values("time_utc").to_csv(p, index=False)
            print("fetched Ninja wind at %s" % name)
            time.sleep(12)
        d = pd.read_csv(p, parse_dates=["time_utc"])
        s = pd.Series(d["cf"].to_numpy(float), index=pd.DatetimeIndex(d["time_utc"]).tz_convert("UTC"))
        s = s.reindex(IDX)
        if s.isna().any():
            fail("Ninja site %s: %d hours missing" % (name, int(s.isna().sum())))
        out[name] = s.to_numpy()
    return out


# ------------------------------------------------------------------------------------------------ wind
def tr_wind_observed():
    """Turkish licensed wind by zone 2023: (capacity factor shape DataFrame, producing capacity DataFrame)."""
    reg = pd.read_csv(TR_PLANTS / "register.csv", usecols=["id", "zone", "mw"])
    reg = reg.dropna(subset=["id"]).astype({"id": int})
    zone_of, mw_of = dict(zip(reg["id"], reg["zone"].fillna("unknown"))), dict(zip(reg["id"], reg["mw"]))
    files = sorted(p for p in (TR_PLANTS / "raw").glob("*.csv.gz") if p.name[:4] == str(YEAR))
    if len(files) < 365:
        fail("EPIAS raw files of %d: %d found, 365 expected" % (YEAR, len(files)))
    parts = []
    for p in files:
        d = pd.read_csv(p, usecols=["date", "powerPlantName", "wind"])
        d = d[d["wind"] > 0]
        if len(d):
            d["id"] = d["powerPlantName"].str.rsplit("-", n=1).str[-1].astype(int)
            parts.append(d[["date", "id", "wind"]])
    d = pd.concat(parts)
    d["t"] = pd.to_datetime(d["date"], utc=True)
    d = d[(d["t"] >= IDX[0]) & (d["t"] <= IDX[-1])]
    d["zone"] = d["id"].map(zone_of).fillna("unknown")
    d["mw"] = d["id"].map(mw_of)
    if d.loc[d["zone"] != "unknown", "mw"].isna().any():
        fail("EPIAS wind plants without capacity in the register")
    start = d.groupby("id")["t"].min()
    start[start < FIRST_WEEK] = IDX[0]
    out = d[d["zone"].isin(TR)].groupby(["t", "zone"])["wind"].sum().unstack("zone").reindex(index=IDX, columns=TR)
    out = out.fillna(0.0)
    cap = pd.DataFrame(0.0, index=IDX, columns=TR)
    plants = d[d["zone"].isin(TR)].drop_duplicates("id")[["id", "zone", "mw"]]
    for _, r in plants.iterrows():
        cap.loc[cap.index >= start[r["id"]], r["zone"]] += r["mw"]
    shape = out / cap.where(cap > 0)
    return shape, cap, out


def tr_wind_quarter_cf():
    """Observed quarterly capacity factor by Turkish zone, mean of 2019 to 2025 (each year counts once).

    Hourly licensed output by plant (EPIAS raw files), a plant counting from its first hour of output (from the
    first hour of 2019 if it produces in the first week of 2019), capacity of the register. Cached in OUT.
    """
    cache = OUT / "tr_wind_quarter_cf_2019_2025.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0)
    reg = pd.read_csv(TR_PLANTS / "register.csv", usecols=["id", "zone", "mw"]).dropna(subset=["id"]).astype({"id": int})
    zone_of, mw_of = dict(zip(reg["id"], reg["zone"].fillna("unknown"))), dict(zip(reg["id"], reg["mw"]))
    files = sorted(p for p in (TR_PLANTS / "raw").glob("*.csv.gz") if "2019" <= p.name[:4] <= "2025")
    parts = []
    for p in files:
        d = pd.read_csv(p, usecols=["date", "powerPlantName", "wind"])
        d = d[d["wind"] > 0]
        if len(d):
            d["id"] = d["powerPlantName"].str.rsplit("-", n=1).str[-1].astype(int)
            parts.append(d[["date", "id", "wind"]])
    d = pd.concat(parts)
    d["t"] = pd.to_datetime(d["date"], utc=True)
    d["zone"] = d["id"].map(zone_of).fillna("unknown")
    d = d[d["zone"].isin(TR)]
    d["mw"] = d["id"].map(mw_of)
    idx = pd.date_range("2019-01-01", "2025-12-31 23:00", freq="h", tz="UTC")
    d = d[(d["t"] >= idx[0]) & (d["t"] <= idx[-1])]
    start = d.groupby("id")["t"].min()
    start[start < idx[0] + pd.Timedelta(days=7)] = idx[0]
    out = d.groupby(["t", "zone"])["wind"].sum().unstack("zone").reindex(index=idx, columns=TR).fillna(0.0)
    cap = pd.DataFrame(0.0, index=idx, columns=TR)
    for _, r in d.drop_duplicates("id")[["id", "zone", "mw"]].iterrows():
        cap.loc[cap.index >= start[r["id"]], r["zone"]] += r["mw"]
    cf = out / cap.where(cap > 0)
    key = pd.DataFrame({"y": idx.year, "q": (idx.month - 1) // 3 + 1}, index=idx)
    byq = cf.groupby([key["y"], key["q"]]).mean()
    res = byq.groupby(level="q").mean()
    res.index = ["Q%d" % q for q in res.index]
    res = res.T
    res["years"] = byq.groupby(level="y").size().size
    res.to_csv(cache)
    return res


def wind_onshore(meta):
    nin = ninja_run1("wind")
    sites = ninja_sites()
    chk = np.corrcoef(sites["Georgia_centroid_check"], nin["Georgia"])[0, 1]
    meta["ninja_settings_check"] = {"corr_with_original_georgia_centroid": round(float(chk), 4),
                                    "mean_new": round(float(sites["Georgia_centroid_check"].mean()), 4),
                                    "mean_original": round(float(nin["Georgia"].mean()), 4)}
    if chk < 0.98:
        fail("the refetched Georgian centroid does not match the original series (corr %.3f): settings differ" % chk)
    rv = json.load(open(RERUN_VALUES, encoding="utf-8"))["zones"]
    obs_q = pd.read_csv(OBS_Q_CF).set_index("Date")
    prof = v66_profiles()
    shape_tr, cap_tr, mw_tr = tr_wind_observed()
    trq = tr_wind_quarter_cf()
    meta["tr_wind_observed_quarter_cf_2019_2025"] = trq.round(4).to_dict(orient="index")
    series, rules = {}, {}
    for z in ZONES:
        if z in TR:
            mean_cap = float(cap_tr[z].mean())
            if mean_cap >= MIN_TR_ZONE_MW:
                base, src = shape_tr[z].fillna(0.0).to_numpy(), "EPIAS observed, licensed plants (%.0f MW producing on average)" % mean_cap
            else:
                base, src = nin[z].to_numpy(), "Renewables Ninja centroid (observed fleet %.0f MW, under %d)" % (mean_cap, MIN_TR_ZONE_MW)
            cfq = np.array([trq.loc[z, "Q%d" % q] for q in (1, 2, 3, 4)])
            tq = list(cfq * rv[z]["annual"] / ((cfq * QH).sum() / QH.sum()))
            tsrc = ("v6.6 yearly target %.4f (rerun_values.json), observed EPIAS seasons 2019 to 2025 %s"
                    % (rv[z]["annual"], [round(v, 3) for v in cfq]))
        elif z == "Georgia":
            base, src = sites["Georgia_Kartli"], "Renewables Ninja at the Kartli wind farm"
            cfq = np.array([float(obs_q.loc[q, "GE"]) for q in (1, 2, 3, 4)])
            lv = level(prof[(z, "OnshoreWind")])
            tq = list(cfq * lv / ((cfq * QH).sum() / QH.sum()))
            tsrc = "v6.6 yearly level %.4f, observed seasons of the Kartli farm 2019 to 2025 %s" % (lv, [round(v, 3) for v in cfq])
        elif z in ENTSOE_ISO:
            s = pd.read_parquet(RES / "entsoe_wind" / ("wind_%s_%d.parquet" % (ENTSOE_ISO[z], YEAR)))["MW"]
            s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
            s = fill_gaps(s.reindex(IDX))
            base, src = s.to_numpy(), "ENTSO-E observed output"
            tq = [float(obs_q.loc[q, ENTSOE_ISO[z]]) for q in (1, 2, 3, 4)]
            tsrc = "observed 2019 to 2025 quarterly CF (obs_quarter_cf.csv)"
        else:
            base, src = nin[z].to_numpy(), "Renewables Ninja centroid (unchanged)"
            lv = level(prof[(z, "OnshoreWind")])
            qs = np.array([base[Q == q].mean() for q in (1, 2, 3, 4)])
            tq = list(qs * lv / base.mean())  # seasons of the shape, yearly level of v6.6
            tsrc = "v6.6 yearly level %.4f, seasons of the shape" % lv
        y = scale_quarters(base, tq)
        series[z] = y
        rules[z] = {"shape": src, "level": tsrc, "quarter_targets": [round(v, 4) for v in tq],
                    "yearly_cf": round(float(y.mean()), 4), "max": round(float(y.max()), 4)}
    meta["wind_onshore"] = rules
    meta["tr_wind_capacity_mw"] = {z: [round(float(cap_tr[z].iloc[0]), 1), round(float(cap_tr[z].iloc[-1]), 1)] for z in TR}
    return pd.DataFrame(series, index=IDX), nin


def wind_offshore(meta, nin):
    prof = v66_profiles()
    series, rules = {}, {}
    zones = sorted({z for (z, t) in prof if t == "OffshoreWind" and z in ZONES})
    for z in zones:
        lv = level(prof[(z, "OffshoreWind")])
        y = scale_capped(nin[z].to_numpy(), lv)
        series[z] = y
        rules[z] = {"shape": "Renewables Ninja centroid (as v6.6)", "yearly_cf": round(lv, 4)}
    meta["wind_offshore"] = rules
    return pd.DataFrame(series, index=IDX)


# ------------------------------------------------------------------------------------------------ solar
def spread_hours(mean_curve):
    """Standard deviation in hours of a mean daily curve (24 values, hour h centred at h + 0.5)."""
    t = np.arange(24) + 0.5
    p = np.asarray(mean_curve, dtype=float)
    c = (t * p).sum() / p.sum()
    return float(np.sqrt((((t - c) ** 2) * p).sum() / p.sum()))


def monthly_spread(x):
    """{month: spread} of an hourly series on IDX."""
    a = np.asarray(x, dtype=float).reshape(365, 24)
    months = IDX.month.to_numpy().reshape(365, 24)[:, 0]
    return {m: spread_hours(a[months == m].mean(axis=0)) for m in range(1, 13)}


def stretch_day(p, k):
    """One day of hourly values stretched in time by k around its centroid, daily energy kept, capped at 1."""
    if p.sum() <= 0 or abs(k - 1) < 1e-9:
        return p.copy()
    t = np.arange(24) + 0.5
    nz = np.where(p > 0)[0]
    tt = np.concatenate([[nz[0]], t[nz[0]:nz[-1] + 1], [nz[-1] + 1.0]])
    pp = np.concatenate([[0.0], p[nz[0]:nz[-1] + 1], [0.0]])
    c = (t * p).sum() / p.sum()
    q = np.interp(c + (t - c) / k, tt, pp, left=0.0, right=0.0)
    q *= p.sum() / q.sum()
    if q.max() > 1:
        q = scale_capped(q, q.mean())
    return q


def observed_pv(country):
    """Observed national PV output 2023, UTC hourly (MW, shape only)."""
    if country == "TR":
        s = pd.read_parquet(RES / "epias_solar" / "tr_solar_hourly_2019_2025.parquet")
        s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
        zones = s.reindex(IDX)[TR].fillna(0.0)
        return s["TR"].reindex(IDX).fillna(0.0).to_numpy(), zones
    s = pd.read_parquet(RES / "entsoe_solar" / ("solar_%s_%d.parquet" % (country, YEAR)))["MW"]
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
    return fill_gaps(s.reindex(IDX)).to_numpy(), None


def pv(meta):
    nin = ninja_run1("solar")
    prof = v66_profiles()
    gsa = pd.read_csv(GSA_MONTHLY).set_index(["c", "month"])["fleet"]
    series, rules, width = {}, {}, {}
    # 1. seasons
    seasoned = {}
    for z in ZONES:
        x = nin[z].to_numpy().copy()
        sq = quarter_shares(prof[(z, "PV")])
        c = COUNTRY[z]
        tgt = np.zeros(12)
        for q in (1, 2, 3, 4):
            ms = [3 * q - 2, 3 * q - 1, 3 * q]
            g = np.array([gsa.loc[(c, m)] for m in ms])
            tgt[[m - 1 for m in ms]] = sq[q - 1] * g / g.sum()
        e = np.array([x[M == m].sum() for m in range(1, 13)])
        f = tgt * e.sum() / e
        for m in range(1, 13):
            x[M == m] *= f[m - 1]
        if x.max() > 1:
            x = np.minimum(x, 1.0)
        seasoned[z] = x
        rules[z] = {"monthly_factors": [round(v, 4) for v in f], "quarter_shares_target": [round(v, 4) for v in sq]}
    # 2. daily width
    for c in ("TR", "RO", "BG", "HU"):
        obs, obs_zones = observed_pv(c)
        zs = [z for z in ZONES if COUNTRY[z] == c]
        if c == "TR":
            wz = obs_zones.sum()
            wz = wz / wz.sum()
            nat = sum(seasoned[z] * wz[z] for z in zs)
        else:
            nat = seasoned[zs[0]]
        so, sn = monthly_spread(obs), monthly_spread(nat)
        k = {m: so[m] / sn[m] for m in range(1, 13)}
        for z in zs:
            a = seasoned[z].reshape(365, 24).copy()
            months = IDX.month.to_numpy().reshape(365, 24)[:, 0]
            for i in range(365):
                a[i] = stretch_day(a[i], k[months[i]])
            seasoned[z] = a.reshape(-1)
        nat_after = sum(seasoned[z] * wz[z] for z in zs) if c == "TR" else seasoned[zs[0]]
        sa = monthly_spread(nat_after)
        width[c] = {"observed": {m: round(so[m], 3) for m in so}, "ninja": {m: round(sn[m], 3) for m in sn},
                    "k": {m: round(k[m], 3) for m in k}, "after": {m: round(sa[m], 3) for m in sa}}
    # 3. level
    for z in ZONES:
        lv = level(prof[(z, "PV")])
        y = scale_capped(seasoned[z], lv)
        series[z] = y
        e = np.array([y[Q == q].sum() for q in (1, 2, 3, 4)])
        rules[z].update({"yearly_cf": round(lv, 4), "quarter_shares": [round(v, 4) for v in e / e.sum()],
                         "width_corrected": COUNTRY[z] in ("TR", "RO", "BG", "HU"), "max": round(float(y.max()), 4)})
    meta["pv"] = rules
    meta["pv_width"] = width
    return pd.DataFrame(series, index=IDX)


# ------------------------------------------------------------------------------------------------ main
def qa(meta, won, woff, sol):
    L = ["# Series for the step 3a day selection: checks", ""]
    L.append("Renewables Ninja settings check (Georgian centroid refetched against the original file): %s"
             % meta["ninja_settings_check"])
    L += ["", "## Onshore wind", "", "| zone | shape | yearly CF | Q1 | Q2 | Q3 | Q4 | max |", "|---|---|---|---|---|---|---|---|"]
    for z, r in meta["wind_onshore"].items():
        qcf = [won[z].to_numpy()[Q == q].mean() for q in (1, 2, 3, 4)]
        L.append("| %s | %s | %.3f | %s | %.3f |" % (z, r["shape"], r["yearly_cf"], " | ".join("%.3f" % v for v in qcf), r["max"]))
    L += ["", "## Solar PV", "", "| zone | yearly CF | quarter shares | width corrected | max |", "|---|---|---|---|---|"]
    for z, r in meta["pv"].items():
        L.append("| %s | %.3f | %s | %s | %.3f |" % (z, r["yearly_cf"], " / ".join("%.3f" % v for v in r["quarter_shares"]),
                                                    r["width_corrected"], r["max"]))
    L += ["", "## Solar daily spread (hours, national curve, by month)", ""]
    for c, w in meta["pv_width"].items():
        L.append("- %s observed %s" % (c, [w["observed"][m] for m in range(1, 13)]))
        L.append("- %s Ninja    %s" % (c, [w["ninja"][m] for m in range(1, 13)]))
        L.append("- %s after    %s" % (c, [w["after"][m] for m in range(1, 13)]))
    (OUT / "series_qa.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"year": YEAR, "built": time.strftime("%Y-%m-%d %H:%M"), "zones": ZONES}
    won, nin = wind_onshore(meta)
    woff = wind_offshore(meta, nin)
    sol = pv(meta)
    for name, df in (("wind_onshore", won), ("wind_offshore", woff), ("pv", sol)):
        if df.isna().any().any() or (df.to_numpy() < 0).any() or (df.to_numpy() > 1 + 1e-9).any():
            fail("%s: values outside 0 to 1 or missing" % name)
        df.to_parquet(OUT / ("%s_%d.parquet" % (name, YEAR)))
    with open(OUT / "series_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=float)
    qa(meta, won, woff, sol)
    print("written to", OUT)


if __name__ == "__main__":
    main()
