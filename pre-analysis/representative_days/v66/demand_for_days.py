"""
Demand profile of the Black Sea model for any set of representative days, built as the profile of the v6.6 runs.

    python demand_for_days.py --days DIR --out FILE [--compare FILE] [--two-zone-romania]
    python demand_for_days.py --series FILE

DIR holds repr_days.csv (season, day, weight, rule, daytype; season Q1 to Q4, day = day within the calendar quarter of
2023, daytype d1, d2, ...) and pHours.csv (q, d, t01 to t24: the weight of each day in days, the same in every hour;
the weights of a quarter add up to its days). FILE gets the layout of epm/input/data_blacksea/load/
pDemandProfile_v65_amhourly.csv, the file the v6.6 runs read: columns zone, season, daytype, t01 to t24 (t01 is hour 0
UTC); for each day type in calendar order the fifteen zones of the representative days pipeline in alphabetical
order, then the iran_swap rows, then the Hungary rows; each number in the shortest form that reads back to the same
double; Windows line ends, no byte order mark. --two-zone-romania adds the Dobrogea rows of the Dobrogea runs (layout
of load/pDemandProfile_v65_amhourly_2z.csv). --compare prints the largest difference per zone with another profile.
--series writes full_year_shapes() to a parquet file.

How the current file was built (every step replayed at the byte level on 25 December 2026)
  1. Romania, Bulgaria, Georgia, AzerbaijanMain, Nakhchivan: the representative days pipeline and its deploy of
     20 September 2026. Hourly load of 2023 in pre-analysis/representative_days/input/Load_2023.csv (UTC, normalized
     series whose 2023 maximum is below 1 except in Bulgaria, gaps filled by run_blacksea_repdays.py; AzerbaijanMain
     and Nakhchivan carry the national Turkish series, Armenia the Georgian one). The pipeline writes the season file
     at four decimals (prepare_input_timeseries, "%.4f") and reads the days from it (format_epm_demandprofile). The
     pipeline ran on 16 July 2026, when the gaps were straight lines; on 20 September 2026
     run_blacksea_repdays.patch_gaps filled the long gaps with the adjacent weeks and rebuilt the rows of the days it
     moved by more than 1e-4 with pandas round(4), which differs from "%.4f" where a filled value ends in 5 at the
     fifth decimal. The days it rebuilds, replayed on every day of 2023, are PATCHED_DAYS (Georgian days of August);
     they take round(4) here. Every other day takes the season file, as in the July run and in a fresh run.
     deploy_repdays.py divides each zone by its 2023 maximum when that is below 0.999 (rescale_to_annual_peak: every
     zone but Bulgaria), then raises the AzerbaijanMain shape, peak unchanged, to the exponent that brings its load
     factor on the days, weighted by pHours, to the mean load factor of the forecast (check_load_factor, deployed with
     --adjust-shape Armenia AzerbaijanMain; the Armenia rows were replaced in step 5). Result: load/pDemandProfile.csv.
  2. iran_swap: rows older than the pipeline, carried over by the deploy. One row per quarter, the same for every day
     type, so a new day set takes the row of its quarter.
  3. Hungary: pre-analysis/pipelines/build_robg_v6.py, edit 4 (21 November 2026). ENTSO-E load of 2023 (cache of
     fetch_hungary_v6.py, hourly mean in UTC, spikes removed) plus the solar output missing from the metered series
     (Ember less ENTSO-E) on the Renewables Ninja solar shape, divided by its annual maximum. Appended to the rows
     above: load/pDemandProfile_v6.csv.
  4. Nine Turkish zones: tools/build_v63_trzonal.py (4 December 2026), share method. The national 2023 series of
     Load_2023.csv times the share of the zone in the 2025 zonal workbook (by month, day type and local hour), divided
     by its own maximum. That builder read load/pDemandProfile_v6.csv with pandas and wrote it back, so every other
     row passed once through the default float parser of pandas, which moves some values by one unit in the last
     place. The same pass is applied here. Result: load/pDemandProfile_v63_trzonal.csv.
  5. Armenia: tools/build_v65.py (8 December 2026). Hourly load of 2024 of the country team workbook, moved to UTC,
     each 2023 day taking the 2024 day 52 weeks later, divided by its annual maximum, no exponent. Result:
     load/pDemandProfile_v65_amhourly.csv.
  6. Dobrogea (Romania in two zones): tools/build_v64_dobrogea.py, then tools/build_v65.py. The Romania rows copied as
     Dobrogea right after the last Romania row. Result: load/pDemandProfile_v65_amhourly_2z.csv.

Corrections of 25 December 2026 (v6.6 step 3a, on MB's go), on by default, off with --as-installed:
  7. Romania gross of the solar output the TSO does not meter (rooftop and other prosumer plants), the method of the
     Hungarian rows (step 3): Ember solar of 2023 less the ENTSO-E solar output of 2023, spread on the Renewables Ninja
     solar shape of Romania (the July pipeline input), added to the load in MW (the step 1 series times the 2023
     maximum of the ENTSO-E load, same source), the sum divided by its maximum. Why: the ENTSO-E load misses that
     output since the prosumer growth of 2023 (summer weekday midday over daily mean 1.11 from 2019 to 2022, 1.06 in
     2023, 1.01 in 2024; ENTSO-E load below the Ember demand by 0.5 TWh in 2023 and 1.4 in 2024), while the model
     counts rooftop solar as supply (Romania_Rooftop_PV). Bulgaria shows no such trace and is left as it is.
  8. Bulgaria: the two hours of the daylight saving night of 29 October 2023 where the ENTSO-E load is near zero
     (01:00 and 03:00 UTC), each the mean of the hour before and the hour after, as in the series the days were
     selected on.
  Both are applied after the replay checks below, which run on the rows as replayed.

What depends on the day weights: only the exponent of AzerbaijanMain, and whether it applies at all (the deploy
adjusts a zone only when its load factor gap is above 0.05). Every other row is the full-year series returned by
full_year_shapes() read on the 24 hours of the day (to one unit in the last place for the rows of the pandas pass of
step 4), iran_swap aside. The exponent is computed against --forecast, by default
load/pDemandForecast_v63_trzonal.csv, the forecast of the v6.6 runs. Its AzerbaijanMain rows hold the same values as
load/pDemandForecast.csv, the file the deploy read, so the exponent is the same.

Every run checks itself and stops on any difference: the rows of the five zones of step 1 against a replay of the
pipeline and of the deploy on the same days (format_epm_demandprofile on the patched table, rescale_to_annual_peak),
the Turkish rows against build_v63_trzonal.build_profile, and PATCHED_DAYS against the rule of patch_gaps replayed on
the July table of the pipeline (output/blacksea/df_energy.csv, skipped with a note once that file is rewritten). The
functions of the original builders are imported, not rewritten. Pieces with no function to import are copied line
for line: the lines of build_robg_v6.edit4_hungary that make the Hungarian series, the share lookup of
build_v63_trzonal.build_profile over the full year, and the row rule of patch_gaps.

Inputs, each checked against a sha256: Load_2023.csv (pinned here); the Turkish workbook (Official Use Only, pinned
here, --tr-workbook); the Armenian workbook (Official Use Only, pinned by build_robg_v6.py, --am-workbook); the
Hungarian cache and the Ember release (pinned by build_robg_v6.py). The iran_swap rows come from --current. The two
workbooks are read in place, never copied, and nothing is printed in MW or MWh: shares, load factors and normalized
values only. Nothing is written in the repository or in epm/input.
"""
import argparse
import contextlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
REP = HERE.parents[1]  # pre-analysis/representative_days
EPM = HERE.parents[3]
for _path in (REP, EPM / "pre-analysis" / "pipelines", EPM / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
os.environ.setdefault("MPLBACKEND", "Agg")  # the pipeline module imports pyplot: no window on a headless run

import representativedays_pipeline as P  # noqa: E402
import run_blacksea_repdays as R  # noqa: E402
import deploy_repdays as D  # noqa: E402
import build_v63_trzonal as T  # noqa: E402
import build_v65 as A  # noqa: E402
import build_robg_v6 as H  # noqa: E402

DATA = EPM / "epm" / "input" / "data_blacksea"
YEAR = 2023
LOAD_2023 = R.INPUT_DIR / ("Load_%d.csv" % YEAR)
LOAD_2023_SHA256 = "21de542df92a557a079f9a90fe0f561a186bd4236a0fa5a000c167750bf25a98"
# Days whose rows run_blacksea_repdays.patch_gaps rebuilds (20 September 2026): row of the July table against round(4)
# of the gaps filled with the adjacent weeks, more than 1e-4 apart. Replayed on every day of 2023 (check_patched_days).
PATCHED_DAYS = {"Georgia": ("2023-08-10", "2023-08-15", "2023-08-16", "2023-08-17", "2023-08-18", "2023-08-19",
                            "2023-08-20", "2023-08-21", "2023-08-22")}
PATCH_MOVE = 1e-4  # patch_gaps rebuilds a row that moves by more than this
JULY_TABLE = R.OUTPUT_DIR / "df_energy.csv"  # full-year table of the pipeline run of 16 July 2026, before the patch
JULY_TABLE_SHA256 = "06c2f96a61e806e6cde619834f4bb01cf349f65a81dabc61136dd026f2fc177a"
CURRENT = DATA / "load" / "pDemandProfile_v65_amhourly.csv"  # profile of the v6.6 runs: source of the iran_swap rows
FORECAST = DATA / "load" / "pDemandForecast_v63_trzonal.csv"  # forecast of the v6.6 runs: target of the exponent
# Local copy of the e-mail attachment (Official Use Only, outside git and DVC). It rebuilds the Turkish rows of the
# current file exactly; another copy must hold the same bytes.
TR_WORKBOOK = Path(r"C:\Users\wb590892\AppData\Local\Temp\claude\56f684d6326b69d3\d2e16de5-6e7d-4c90-b2f8-17f3180b5d56"
                   r"\scratchpad\ozgur_eml\Turkiye_2025_Zonal_Hourly_Load.xlsx")
TR_WORKBOOK_SHA256 = "a1694eb94e1ffff58916e8e2845bae63cb34a7ae6e37d1bcf36552a7b15701e5"
AM_WORKBOOK = H.AM_BOOK  # Data/Armenia/country_team/Arm.EPM data.xlsx (Official Use Only), pinned by H.AM_BOOK_SHA256

BASE = ("AzerbaijanMain", "Bulgaria", "Georgia", "Nakhchivan", "Romania")  # step 1 rows kept in the current file
ADJUST_SHAPE = ("AzerbaijanMain",)  # step 1 exponent; the Armenia rows it also adjusted were replaced in step 5
TR = tuple(T.TR)
ARMENIA, HUNGARY, SWAP = A.ZONE, H.HU_ZONE, "iran_swap"
HOST, DOBROGEA = "Romania", "Dobrogea"
PIPELINE_ZONES = tuple(sorted(BASE + TR + (ARMENIA,)))  # zones of Load_2023.csv, in the order of the pipeline
# columns of full_year_shapes(), in the order of the v6.6 wind and solar series (series_v66.py)
SHAPE_ZONES = TR + ("Romania", "Bulgaria", HUNGARY, "Georgia", ARMENIA, "AzerbaijanMain", "Nakhchivan")
CARRIED = tuple(z for z in PIPELINE_ZONES if z not in TR + (ARMENIA,)) + (SWAP, HUNGARY)  # rows read back in step 4
RESCALE_BELOW = 0.999  # deploy_repdays.rescale_to_annual_peak divides a zone whose annual maximum is below this
# corrections 7 and 8 (25 December 2026)
RO_ZONE, RO_ISO3, BG_ZONE = "Romania", "ROU", "Bulgaria"
RO_LOAD_ENTSOE = REP.parent / "output_workflow" / "blacksea_run1" / "entsoe" / "load" / "entsoe_load_ro_20180101_20241231.csv"
RO_SOLAR_METERED = EPM.parent / "Data" / "resources" / "atlas_region" / "entsoe_solar" / ("solar_RO_%d.parquet" % YEAR)
RO_NINJA_PV = REP / "input" / ("PV_%d.csv" % YEAR)
BG_BROKEN_HOURS = ("2023-10-29 01:00", "2023-10-29 03:00")  # UTC
BG_BROKEN_BELOW = 0.05  # the broken hours hold a normalized load near zero; the repair stops if they do not
TOLERANCE = 1e-6  # --compare: largest difference accepted
TC = ["t%02d" % i for i in range(1, 25)]
KEYS = ["zone", "season", "daytype"]
HOURS = pd.date_range("%d-01-01" % YEAR, periods=8760, freq="h", tz="UTC")
QUARTERS = ("Q1", "Q2", "Q3", "Q4")
QUARTER_OF_HOUR = np.asarray(HOURS.quarter)
QSTART = {q: int(np.flatnonzero(QUARTER_OF_HOUR == k)[0]) for k, q in enumerate(QUARTERS, 1)}  # first hour
QDAYS = {q: int((QUARTER_OF_HOUR == k).sum()) // 24 for k, q in enumerate(QUARTERS, 1)}  # 90, 91, 92, 92
DAY_OF_QUARTER = (np.arange(8760) - np.array([QSTART[QUARTERS[k - 1]] for k in QUARTER_OF_HOUR])) // 24 + 1


def stop(msg):
    sys.exit("STOP: " + msg)


def pinned(path, sha, what, hint=""):
    path = Path(path)
    if not path.exists():
        stop("%s not found at %s%s" % (what, path, hint))
    if H.sha256_of(path) != sha:
        stop("%s at %s is not the file the current profile was built from (sha256 differs)%s" % (what, path, hint))
    return path


@contextlib.contextmanager
def quiet():
    """Silence a replayed function of the pipeline or the deploy (paths of temporary files, notes for the zones whose
    rows are replaced later)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@contextlib.contextmanager
def deploy_folders(src, data=None):
    """Run deploy_repdays with `src` as its pipeline output folder and `data` as its data folder (its module globals
    SRC and DATA, restored on exit)."""
    old = D.SRC, D.DATA
    D.SRC = Path(src)
    if data is not None:
        D.DATA = Path(data)
    try:
        yield
    finally:
        D.SRC, D.DATA = old


@contextlib.contextmanager
def pipeline_folder():
    """Steps 1 and 2 of the representative days pipeline on Load_2023.csv, in a temporary folder: the season file at
    four decimals (prepare_input_timeseries) and the full-year table read back from it (prepare_energy_profiles)."""
    pinned(LOAD_2023, LOAD_2023_SHA256, "Load_2023.csv")
    for other in (T.LOAD_2023, A.LOAD_2023):
        if Path(other).resolve() != LOAD_2023.resolve():
            stop("the builders do not read the same Load_2023.csv (%s)" % other)
    with tempfile.TemporaryDirectory(prefix="demand_for_days_") as tmp:
        with quiet():
            path, _ = P.prepare_input_timeseries(LOAD_2023, R.SEASONS_MAP, tmp, zones_to_exclude=R.EXCLUDE_ZONES,
                                                 year_label=YEAR, verbose=False)
            energy = P.prepare_energy_profiles({"Load": str(path)}, verbose=False).dropna(axis=1, how="all")
        yield Path(tmp), energy


# ---------------------------------------------------------------- day set
def read_days(folder):
    """repr_days.csv and pHours.csv of `folder`, checked against each other and against the calendar of 2023."""
    folder = Path(folder)
    rd = pd.read_csv(folder / "repr_days.csv")
    missing = {"season", "day", "weight", "daytype"} - set(rd.columns)
    if missing:
        stop("repr_days.csv: no column %s" % ", ".join(sorted(missing)))
    if not rd["season"].isin(QUARTERS).all():
        stop("repr_days.csv: a season other than Q1 to Q4")
    if not rd["daytype"].astype(str).str.fullmatch(r"d[1-9][0-9]*").all():
        stop("repr_days.csv: a daytype other than d1, d2, ...")
    day = pd.to_numeric(rd["day"], errors="coerce")
    if day.isna().any() or (day % 1 != 0).any():
        stop("repr_days.csv: a day that is not a whole number")
    rd["day"] = day.astype(int)
    if ((rd["day"] < 1) | (rd["day"] > rd["season"].map(QDAYS))).any():
        stop("repr_days.csv: a day outside its quarter (Q1 90 days, Q2 91, Q3 92, Q4 92)")
    if rd.duplicated(["season", "daytype"]).any() or rd.duplicated(["season", "day"]).any():
        stop("repr_days.csv: a daytype or a day twice in a quarter")
    rd["weight"] = rd["weight"].astype(float)
    if not (rd["weight"] > 0).all():
        stop("repr_days.csv: a weight that is not positive")
    ph = pd.read_csv(folder / "pHours.csv")
    if list(ph.columns) != ["q", "d"] + TC:
        stop("pHours.csv: header %s, expected q, d, t01 to t24" % list(ph.columns)[:4])
    if ph.duplicated(["q", "d"]).any() or set(zip(ph["q"], ph["d"])) != set(zip(rd["season"], rd["daytype"])):
        stop("pHours.csv and repr_days.csv do not hold the same days")
    w = ph.set_index(["q", "d"])[TC].astype(float)
    if not np.allclose(w.to_numpy(), w[["t01"]].to_numpy(), rtol=0, atol=1e-9):
        stop("pHours.csv: a day weight changes within the day")
    if not np.allclose(w.loc[list(zip(rd["season"], rd["daytype"])), "t01"].to_numpy(), rd["weight"].to_numpy(),
                       rtol=0, atol=1e-9):
        stop("pHours.csv and repr_days.csv disagree on the day weights")
    per_quarter = rd.groupby("season")["weight"].sum()
    for q in QUARTERS:
        if q not in per_quarter or abs(per_quarter[q] - QDAYS[q]) > 1e-9:
            stop("the weights of %s add up to %s, expected its %d days" % (q, per_quarter.get(q, 0), QDAYS[q]))
    return rd, ph


def day_hours(season, day):
    """Positions of the 24 hours of a day (day within the calendar quarter) in the 8,760 UTC hours of 2023."""
    first = QSTART[season] + 24 * (int(day) - 1)
    return np.arange(first, first + 24)


def calendar_order(keys):
    """(season, daytype) keys in calendar order: Q1 to Q4, then d1, d2, ..."""
    return sorted(keys, key=lambda k: (QUARTERS.index(k[0]), int(k[1][1:])))


# ---------------------------------------------------------------- full-year series
def table_hours(table):
    """Positions in the 8,760 UTC hours of 2023 of the rows of a pipeline table (season 1 to 4, day, hour)."""
    pos = (np.array([QSTART[QUARTERS[s - 1]] for s in table["season"]]) + 24 * (table["day"].to_numpy() - 1)
           + table["hour"].to_numpy())
    if not np.array_equal(np.sort(pos), np.arange(8760)):
        stop("pipeline table: its rows are not the 8,760 hours of 2023")
    return pos


def zone_series(table, zone, pos):
    """Column Load_<zone> of a pipeline table as 8,760 values in time order."""
    x = np.empty(8760)
    x[pos] = table["Load_" + zone].to_numpy(float)
    return x


def date_hours(date):
    """Positions of the 24 hours of a calendar date of 2023 in the 8,760 UTC hours of the year."""
    first = 24 * (pd.Timestamp(date) - pd.Timestamp("%d-01-01" % YEAR)).days
    return np.arange(first, first + 24)


def load_2023_exact():
    """Load_2023.csv read with an exact float parser, zone by zone in time order: the values filled on 20 September
    2026, as patch_gaps held them in memory."""
    ld = pd.read_csv(LOAD_2023, float_precision="round_trip")
    out = {}
    for z, g in ld.groupby("zone"):
        utc = pd.to_datetime(dict(year=YEAR, month=g["month"], day=g["day"], hour=g["hour"]))
        if not np.array_equal(utc.to_numpy(), HOURS.tz_localize(None).to_numpy()):
            stop("Load_2023.csv: the %s rows are not the hours of 2023 in order" % z)
        out[z] = g["value"].to_numpy(float)
    return out


def check_patched_days(exact):
    """PATCHED_DAYS against the rule of run_blacksea_repdays.patch_gaps replayed on every day of 2023, while the July
    table of the pipeline is still on disk: a day is rebuilt when its row moves by more than PATCH_MOVE."""
    if not JULY_TABLE.exists() or H.sha256_of(JULY_TABLE) != JULY_TABLE_SHA256:
        print("  note: %s no longer holds the table of 16 July 2026, PATCHED_DAYS not checked again" % JULY_TABLE)
        return
    july = pd.read_csv(JULY_TABLE)
    pos = table_hours(july)
    dates = HOURS[::24].strftime("%Y-%m-%d")
    for z in BASE:
        moved = np.abs(zone_series(july, z, pos) - np.round(exact[z], 4)).reshape(-1, 24).max(axis=1) > PATCH_MOVE
        if tuple(dates[moved]) != PATCHED_DAYS.get(z, ()):
            stop("patch_gaps rebuilds %s on %s, PATCHED_DAYS holds %s"
                 % (z, list(dates[moved]), list(PATCHED_DAYS.get(z, ()))))
    print("  check: PATCHED_DAYS are the days patch_gaps rebuilds (July table of the pipeline against the fill of "
          "20 September)")


def base_shapes(folder, energy):
    """Step 1 over the full year. Four decimals as the deployed rows hold them: the season file of the pipeline, and
    round(4) of the filled values on PATCHED_DAYS (row rule of patch_gaps). Each zone is then divided by its 2023
    maximum when that is below 0.999 (deploy_repdays.rescale_to_annual_peak, maxima of deploy_repdays.annual_load_max).
    Returns the series, the pipeline table with the patch, and the hours where the patch moves the season file."""
    zones = tuple(sorted(c[len("Load_"):] for c in energy.columns if c.startswith("Load_")))
    if zones != PIPELINE_ZONES:
        stop("Load_2023.csv holds the zones %s, expected %s" % (zones, PIPELINE_ZONES))
    pos = table_hours(energy)
    exact = load_2023_exact()
    check_patched_days(exact)
    with deploy_folders(folder):
        peak = D.annual_load_max()
    patched, moved, out = energy.copy(), {}, {}
    for z in BASE:
        season_file = zone_series(energy, z, pos)
        x = season_file.copy()
        for date in PATCHED_DAYS.get(z, ()):
            h = date_hours(date)
            x[h] = np.round(exact[z][h], 4)
        if peak[z] != exact[z].max():
            stop("%s: the 2023 maximum of the season file differs from that of the filled values" % z)
        patched["Load_" + z] = x[pos]
        moved[z] = np.flatnonzero(x != season_file)
        out[z] = x / peak[z] if peak[z] < RESCALE_BELOW else x
    return out, patched, moved


def turkish_shapes(workbook):
    """Step 4 over the full year, the lookup of build_v63_trzonal.build_profile: national 2023 series x share of the
    zone at the Turkish local time of the hour, divided by its maximum. Also returns the inputs of build_profile."""
    pinned(workbook, TR_WORKBOOK_SHA256, "Turkish zonal workbook", "; pass --tr-workbook")
    table, _, mae, national_lf = T.workbook(workbook)
    t = T.national_2023()
    if not np.array_equal(t["utc"].to_numpy(), HOURS.tz_localize(None).to_numpy()):
        stop("build_v63_trzonal.national_2023: the rows are not the hours of 2023 in order")
    local = t.utc + T.UTC_OFFSET
    key = pd.MultiIndex.from_arrays([local.dt.month, T.day_type(local), local.dt.hour])
    out = {}
    for z in TR:
        x = t.value.to_numpy() * table[z].reindex(key).to_numpy()
        if np.isnan(x).any():
            stop("share lookup failed for %s" % z)
        out[z] = x / x.max()
    print("  Turkish workbook: national load factor %.3f, the share table rebuilds every zone within %.1f %% per hour"
          % (national_lf, 100 * mae.max()))
    return out, (table, t)


def armenian_shape(workbook):
    """Step 5 over the full year: build_v65.series_2023."""
    pinned(workbook, H.AM_BOOK_SHA256, "Armenian country team workbook", "; pass --am-workbook")
    v, q, dq, wb, _ = A.series_2023(workbook)
    if not (np.array_equal(q, QUARTER_OF_HOUR) and np.array_equal(dq, DAY_OF_QUARTER)):
        stop("build_v65.series_2023: the rows are not the hours of 2023 in order")
    print("  Armenian workbook: load factor of 2024 %.3f" % wb["lf_2024"])
    return np.asarray(v, float)


def hungarian_shape():
    """Step 3 over the full year: the lines of build_robg_v6.edit4_hungary (H4) that make the series."""
    if H.HU_SHAPE_YEAR != YEAR:
        stop("build_robg_v6.HU_SHAPE_YEAR is %d, not %d" % (H.HU_SHAPE_YEAR, YEAR))
    ember = H.ember_reader(H.HU_ISO3)
    load, _ = H.utc_hourly(H.hu_cache("fleet/load_HU_%d.csv" % YEAR), "Actual Load", YEAR)
    load, _ = H.despiked(load)
    metered, _ = H.utc_hourly(H.hu_cache("fleet/gen_HU_hourly_%d.csv" % YEAR), "Solar", YEAR)
    solar = H.ninja_profile("solar")
    hidden = ember(YEAR, "Electricity generation", "Fuel", "Solar", "TWh") * 1e6 - float(metered.sum())
    if hidden < 0:
        stop("the ENTSO-E solar output of %d exceeds the Ember value" % YEAR)
    gross = load.to_numpy() + hidden * solar / solar.sum()
    if not load.index.equals(HOURS):
        stop("Hungarian load: the rows are not the hours of 2023 in order")
    return gross / float(gross.max())


def romanian_gross_shape(net):
    """Correction 7 over the full year: the Romanian load gross of the solar output the TSO does not meter."""
    ember = H.ember_reader(RO_ISO3)
    raw = pd.read_csv(RO_LOAD_ENTSOE)
    load = pd.Series(raw["Actual Load"].to_numpy(float), index=pd.to_datetime(raw["timestamp"], utc=True))
    load = load.resample("h").mean().reindex(HOURS)
    if int(load.isna().sum()) > 2:
        stop("Romanian ENTSO-E load: %d hours of %d without a value" % (int(load.isna().sum()), YEAR))
    load = load.ffill().bfill().to_numpy()
    corr = float(np.corrcoef(net, load)[0, 1])
    if corr < 0.999:
        stop("Romania: the step 1 series and the ENTSO-E load of %d differ (correlation %.4f)" % (YEAR, corr))
    metered = pd.read_parquet(RO_SOLAR_METERED)["MW"]
    if len(metered) != 8760 or metered.isna().any():
        stop("%s: expected the 8,760 hours of %d without a gap" % (RO_SOLAR_METERED.name, YEAR))
    pv = pd.read_csv(RO_NINJA_PV)
    pv = pv[(pv["zone"] == RO_ZONE) & ~((pv["month"] == 2) & (pv["day"] == 29))]
    if len(pv) != 8760 or not ((pv["month"].to_numpy() == HOURS.month) & (pv["day"].to_numpy() == HOURS.day)
                               & (pv["hour"].to_numpy() == HOURS.hour)).all():
        stop("%s: the Romanian rows are not the hours of %d in order" % (RO_NINJA_PV.name, YEAR))
    solar = pv["value"].to_numpy(float)
    ember_solar = ember(YEAR, "Electricity generation", "Fuel", "Solar", "TWh") * 1e6
    hidden = ember_solar - float(metered.sum())
    if hidden < 0:
        stop("the Romanian ENTSO-E solar output of %d exceeds the Ember value" % YEAR)
    gross = net * float(load.max()) + hidden * solar / solar.sum()
    out = gross / float(gross.max())
    print("  correction 7, Romania gross of unmetered solar: %.2f TWh added (Ember %.2f less ENTSO-E %.2f), load factor "
          "%.4f to %.4f, 2023 maximum on %s UTC" % (hidden / 1e6, ember_solar / 1e6, float(metered.sum()) / 1e6,
                                                   net.mean() / net.max(), out.mean(), HOURS[int(out.argmax())]))
    return out


def bulgarian_repaired(x):
    """Correction 8: the two broken Bulgarian hours of 29 October 2023, each the mean of its neighbours."""
    y = np.asarray(x, float).copy()
    for t in BG_BROKEN_HOURS:
        i = HOURS.get_loc(pd.Timestamp(t, tz="UTC"))
        if y[i] >= BG_BROKEN_BELOW:
            stop("Bulgaria %s: normalized load %.4f, not the broken hour this repair is for" % (t, y[i]))
        y[i] = (y[i - 1] + y[i + 1]) / 2
    print("  correction 8, Bulgaria: %s UTC repaired (mean of the neighbouring hours)" % " and ".join(BG_BROKEN_HOURS))
    return y


def swap_rows(current):
    """Step 2: the iran_swap row of each quarter in `current`; the rows of a quarter must be identical."""
    cur = pd.read_csv(current, float_precision="round_trip")
    rows = cur[cur["zone"] == SWAP]
    out = {}
    for q in QUARTERS:
        distinct = rows.loc[rows["season"] == q, TC].drop_duplicates()
        if len(distinct) != 1:
            stop("%s: %d distinct iran_swap rows in %s, expected one" % (Path(current).name, len(distinct), q))
        out[q] = distinct.to_numpy(float)[0]
    return out


def _shapes(folder, energy, tr_workbook, am_workbook, corrections=True):
    """full_year_shapes() and what the checks of a profile need: the pipeline table with the patch, the hours the
    patch moves, the inputs of build_v63_trzonal.build_profile, the Romanian and Bulgarian series as replayed."""
    cols, patched, moved = base_shapes(folder, energy)
    as_replayed = {z: np.asarray(cols[z], float).copy() for z in (RO_ZONE, BG_ZONE)}
    turkish, tr_inputs = turkish_shapes(tr_workbook)
    cols.update(turkish)
    cols[ARMENIA] = armenian_shape(am_workbook)
    cols[HUNGARY] = hungarian_shape()
    if corrections:
        cols[RO_ZONE] = romanian_gross_shape(np.asarray(cols[RO_ZONE], float))
        cols[BG_ZONE] = bulgarian_repaired(cols[BG_ZONE])
    shapes = pd.DataFrame({z: cols[z] for z in SHAPE_ZONES}, index=HOURS)
    return shapes, {"patched": patched, "moved": moved, "tr_inputs": tr_inputs, "as_replayed": as_replayed}


def full_year_shapes(tr_workbook=TR_WORKBOOK, am_workbook=AM_WORKBOOK, corrections=True):
    """Full-year 2023 hourly normalized load of every zone, the series the profile rows are read from.

    DataFrame indexed by the 8,760 UTC hours of 2023, one column per zone (the sixteen load zones, in the column order
    of the v6.6 wind and solar series). Every transformation that does not depend on the day weights is applied:
    four decimals with the patch of 20 September 2026 and division by the 2023 maximum (step 1), solar behind the
    meter (step 3), share lookup (step 4), calendar mapping (step 5). Reading a column on the 24 hours of a
    representative day gives its profile row (to one unit in the last place for the zones whose rows pass through
    pandas in step 4), except AzerbaijanMain, whose rows are then raised to the exponent of
    deploy_repdays.check_load_factor, which depends on the day weights. Not included: iran_swap (one row per quarter,
    not a load series) and Dobrogea (the Romania rows). Shares and normalized values only, no MW.
    """
    with pipeline_folder() as (folder, energy):
        shapes, _ = _shapes(folder, energy, tr_workbook, am_workbook, corrections)
    return shapes


# ---------------------------------------------------------------- profile rows
def check_pipeline(folder, energy, rd, rows):
    """The rows of step 1 against a replay of the pipeline (on its table with the patch) and of the deploy rescale on
    the same days."""
    with quiet():
        P.format_epm_demandprofile(energy, rd[["season", "day", "weight", "daytype"]], str(folder))
        prof = pd.read_csv(folder / "pDemandProfile.csv").rename(columns=D.TMAP)
        with deploy_folders(folder):
            prof = D.rescale_to_annual_peak(prof, TC)
    prof = prof.set_index(KEYS)
    keys = list(zip(rd["season"], rd["daytype"]))
    worst = max(float(np.abs(prof.loc[(z,) + k, TC].to_numpy(float) - rows[z][k]).max()) for z in BASE for k in keys)
    if worst != 0:
        stop("rows of step 1: the full-year series differ from the pipeline replay by up to %.3g" % worst)
    print("  check: %s equal a replay of format_epm_demandprofile and rescale_to_annual_peak" % ", ".join(BASE))


def check_turkish(tr_inputs, rd, rows):
    """The Turkish rows against build_v63_trzonal.build_profile on the same days."""
    table, t = tr_inputs
    built = T.build_profile(table, t, rd[["season", "day", "daytype"]])[0].set_index(KEYS)
    keys = list(zip(rd["season"], rd["daytype"]))
    worst = max(float(np.abs(built.loc[(z,) + k, TC].to_numpy(float) - rows[z][k]).max()) for z in TR for k in keys)
    if worst != 0:
        stop("Turkish rows: the full-year series differ from build_v63_trzonal.build_profile by up to %.3g" % worst)
    print("  check: the nine Turkish zones equal build_v63_trzonal.build_profile")


def adjust_shapes(folder, rd, rows, forecast):
    """deploy_repdays.check_load_factor on the rows of step 1, with the weights of the day set (pHours.csv written by
    the pipeline function format_epm_phours) and the forecast: the exponent of the ADJUST_SHAPE zones."""
    data = folder / "data"
    (data / "load").mkdir(parents=True)
    shutil.copyfile(forecast, data / "load" / "pDemandForecast.csv")
    with quiet():
        P.format_epm_phours(rd[["season", "day", "weight", "daytype"]], str(folder))
    keys = list(zip(rd["season"], rd["daytype"]))  # the order of repr_days.csv, as in the pipeline output
    df = pd.DataFrame([[z, s, d] + list(rows[z][(s, d)]) for s, d in keys for z in BASE], columns=KEYS + TC)
    print("  deploy_repdays.check_load_factor against %s, shape adjusted for %s:"
          % (Path(forecast).name, ", ".join(ADJUST_SHAPE)))
    with deploy_folders(folder, data):
        df = D.check_load_factor(df, TC, ADJUST_SHAPE)
    return {z: {k: df.loc[(df["zone"] == z) & (df["season"] == k[0]) & (df["daytype"] == k[1]), TC].to_numpy(float)[0]
                for k in keys} for z in BASE}


def through_pandas(df):
    """`df` written by pandas and read back with its default float parser: the pass of step 4."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def demand_profile(days, two_zone_romania=False, tr_workbook=TR_WORKBOOK, am_workbook=AM_WORKBOOK, forecast=FORECAST,
                   current=CURRENT, corrections=True):
    """Profile rows of the day set in folder `days`, in the layout of the current file. Returns (profile, shapes)."""
    rd, _ = read_days(days)
    keys = list(zip(rd["season"], rd["daytype"]))
    swap = swap_rows(current)
    with pipeline_folder() as (folder, energy):
        shapes, ctx = _shapes(folder, energy, tr_workbook, am_workbook, corrections)
        hours = {(s, d): day_hours(s, day) for s, day, d in zip(rd["season"], rd["day"], rd["daytype"])}
        rows = {z: {k: x[h] for k, h in hours.items()} for z, x in ((z, shapes[z].to_numpy()) for z in shapes.columns)}
        replayed = dict(rows)  # the replay checks run on the rows before corrections 7 and 8
        for z, x in ctx["as_replayed"].items():
            replayed[z] = {k: x[h] for k, h in hours.items()}
        for z, moved in ctx["moved"].items():
            for k, h in hours.items():
                n = int(np.isin(h, moved).sum())
                if n:
                    print("  patch of 20 September 2026: %s %s %s takes round(4) of the filled values (%d hours differ "
                          "from the season file)" % (z, k[0], k[1], n))
        check_pipeline(folder, ctx["patched"], rd, replayed)
        check_turkish(ctx["tr_inputs"], rd, rows)
        rows.update(adjust_shapes(folder, rd, rows, forecast))
    blocks = calendar_order(keys)
    records = [[z, s, d] + list(rows[z][(s, d)]) for s, d in blocks for z in PIPELINE_ZONES]
    records += [[SWAP, s, d] + list(swap[s]) for s, d in blocks]
    records += [[HUNGARY, s, d] + list(rows[HUNGARY][(s, d)]) for s, d in blocks]
    df = pd.DataFrame(records, columns=KEYS + TC)
    carried = df["zone"].isin(CARRIED).to_numpy()
    df.loc[carried, TC] = through_pandas(df.loc[carried])[TC].to_numpy(float)
    if two_zone_romania:  # as build_v64_dobrogea.copied: the Romania rows again, as Dobrogea, after the last of them
        host = np.flatnonzero(df["zone"].to_numpy() == HOST)
        copies = df.iloc[host].assign(zone=DOBROGEA)
        df = pd.concat([df.iloc[:host[-1] + 1], copies, df.iloc[host[-1] + 1:]], ignore_index=True)
    return df, shapes


# ---------------------------------------------------------------- output
def outside_input(path):
    p = Path(path).resolve()
    protected = (EPM / "epm" / "input").resolve()
    if p == protected or protected in p.parents:
        stop("%s is inside epm/input, which this script never writes" % p)
    return p


def write_profile(df, path):
    path = outside_input(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    df.to_csv(path, index=False, lineterminator="\r\n")
    print("%s %s (%d zones, %d rows)" % ("overwritten" if existed else "written", path, df["zone"].nunique(), len(df)))


def summary(df, days, forecast):
    """Per zone: highest value of the rows (the modelled peak is this share of the Peak forecast), load factor on the
    days weighted by pHours, load factor of the forecast (mean over its years)."""
    w = pd.read_csv(Path(days) / "pHours.csv").set_index(["q", "d"])[TC]
    fc = pd.read_csv(forecast)
    years = [c for c in fc.columns if str(c).isdigit()]
    peak = fc[fc["type"] == "Peak"].set_index("z")[years].astype(float)
    energy = fc[fc["type"] == "Energy"].set_index("z")[years].astype(float)
    target = (energy * 1e3 / (peak * 8760)).mean(axis=1)
    print("  %-15s %6s %8s %8s %7s   (load factor of the forecast: %s)" % ("zone", "max", "LF days", "LF fcst", "gap",
                                                                          Path(forecast).name))
    for z in df["zone"].drop_duplicates():
        sub = df[df["zone"] == z]
        p = sub[TC].to_numpy(float)
        lf = D.profile_load_factor(p, w.loc[list(zip(sub["season"], sub["daytype"]))].to_numpy(float))
        flags = []
        if p.max() < D.PROFILE_MAX_FLOOR:
            flags.append("max below %.2f: the peak hour is not on the days" % D.PROFILE_MAX_FLOOR)
        if z not in target.index:
            print("  %-15s %6.3f %8.3f %8s %7s   %s" % (z, p.max(), lf, "n/a", "n/a", "; ".join(flags)))
            continue
        tz = float(target[z])
        if abs(lf - tz) > D.LF_GAP_TOLERANCE:
            flags.append("load factor gap above %.2f" % D.LF_GAP_TOLERANCE)
        print("  %-15s %6.3f %8.3f %8.3f %+7.3f   %s" % (z, p.max(), lf, tz, lf - tz, "; ".join(flags)))


def compare(path, ref):
    """Largest absolute difference per zone between two profile files; True when they hold the same rows, in the same
    order, within TOLERANCE."""
    a = pd.read_csv(path, float_precision="round_trip")
    b = pd.read_csv(ref, float_precision="round_trip")
    ka, kb = list(zip(*[a[c] for c in KEYS])), list(zip(*[b[c] for c in KEYS]))
    in_a, in_b = set(ka), set(kb)
    same_layout = ka == kb and list(a.columns) == list(b.columns)
    print("compare with %s" % ref)
    if same_layout:
        print("  rows: %d against %d, same zones, days and order" % (len(ka), len(kb)))
    else:
        print("  rows: %d against %d, %d missing, %d extra, order %s" % (
            len(ka), len(kb), len(in_b - in_a), len(in_a - in_b), "same" if ka == kb else "differs"))
    common = [k for k in kb if k in in_a]
    x = a.set_index(KEYS).loc[common, TC].to_numpy(float)
    y = b.set_index(KEYS).loc[common, TC].to_numpy(float)
    zone = np.array([k[0] for k in common])
    worst = 0.0
    print("  %-15s %12s %8s" % ("zone", "max abs diff", "cells"))
    for z in pd.unique(zone):
        d = np.abs(x[zone == z] - y[zone == z])
        worst = max(worst, float(d.max()))
        print("  %-15s %12.3g %4d/%d" % (z, d.max(), int((d != 0).sum()), d.size))
    identical = Path(path).read_bytes() == Path(ref).read_bytes()
    ok = same_layout and worst <= TOLERANCE
    print("  largest difference %.3g (tolerance %.0e); byte for byte identical: %s; %s"
          % (worst, TOLERANCE, "yes" if identical else "no", "PASS" if ok else "FAIL"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demand profile of the Black Sea model for a set of representative days, "
                                             "built as the profile of the v6.6 runs (see the docstring).")
    ap.add_argument("--days", type=Path, help="folder with repr_days.csv and pHours.csv")
    ap.add_argument("--out", type=Path, help="profile file to write (never inside epm/input)")
    ap.add_argument("--compare", type=Path, help="profile file to compare the output with, zone by zone")
    ap.add_argument("--two-zone-romania", action="store_true", help="add the Dobrogea rows (Romania in two zones)")
    ap.add_argument("--series", type=Path, help="write full_year_shapes() to this parquet file")
    ap.add_argument("--tr-workbook", type=Path, default=TR_WORKBOOK,
                    help="2025 zonal hourly load workbook of Turkiye (Official Use Only, read in place)")
    ap.add_argument("--am-workbook", type=Path, default=AM_WORKBOOK,
                    help="Armenian country team workbook (Official Use Only, read in place)")
    ap.add_argument("--forecast", type=Path, default=FORECAST, help="forecast whose load factor the exponent meets")
    ap.add_argument("--current", type=Path, default=CURRENT, help="profile file whose iran_swap rows are carried over")
    ap.add_argument("--as-installed", action="store_true",
                    help="without corrections 7 and 8: the method of the installed v6.6 file (byte for byte check)")
    a = ap.parse_args(argv)
    corrections = not a.as_installed
    if (a.days is None) != (a.out is None):
        ap.error("--days and --out go together")
    if a.days is None and a.series is None:
        ap.error("nothing to do: give --days and --out, or --series")
    if a.compare is not None and a.out is None:
        ap.error("--compare needs --days and --out")
    for p in (a.out, a.series):
        if p is not None:
            outside_input(p)

    shapes = None
    if a.days is not None:
        print("Demand profile for the days of %s" % a.days)
        profile, shapes = demand_profile(a.days, a.two_zone_romania, a.tr_workbook, a.am_workbook, a.forecast,
                                         a.current, corrections)
        write_profile(profile, a.out)
        summary(profile, a.days, a.forecast)
    if a.series is not None:
        if shapes is None:
            print("Full-year series")
            shapes = full_year_shapes(a.tr_workbook, a.am_workbook, corrections)
        path = outside_input(a.series)
        path.parent.mkdir(parents=True, exist_ok=True)
        shapes.to_parquet(path)
        print("written %s (%d hours x %d zones, normalized load, no MW)" % (path, len(shapes), shapes.shape[1]))
    if a.compare is not None:
        return 0 if compare(a.out, a.compare) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
