"""Settings for the Greater Malé (MDV) representative-day workflow.

Same Poncelet process as BiH/Albania, adapted to:
  - 2 seasons that are not calendar months (Q1 dry Dec-Apr, Q2 wet May-Nov)
  - 5 zones (islands) and 5 VRE techs
  - load and VRE from two separate CSV files

Settings were confirmed by the data provider on 13 Nov 2026.
"""
import os
import shutil
from pathlib import Path

# Parallel execution settings
CPU_COUNT = os.cpu_count() or 1
RESERVED_CPUS = 2

PARALLEL_SEASONS = min(4, max(1, CPU_COUNT - RESERVED_CPUS))

MIP_THREADS = max(
    1,
    (CPU_COUNT - RESERVED_CPUS) // PARALLEL_SEASONS
)


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]          # EPM repository root (tool is in pre-analysis/maldives_repdays/tool)
INPUTS = ROOT / "inputs"

# --- Load input: the island 8760 file kept in pre-analysis/maldives_vre/data ---------------
# The 10 days of 13 Nov 2026 and the 2 weeks of 19 Nov 2026 used commit f5136a59 (9 Nov 2026).
LOAD_FILE = REPO / "pre-analysis" / "maldives_vre" / "data" / "Load Islands 8760 series_ based on 2019 Data.csv"
LOAD_HOUR_COLUMN = "Hour"            # 1..8760 in row order
LOAD_HOUR1_STARTS_AT = 0             # Hour 1 = 00:00-01:00 local time (confirmed 13 Nov 2026)
LOAD_UNIT = "kW"                     # confirmed 13 Nov 2026; only used in printed summaries (profiles are normalised)
# file column -> zone key used in this tool
LOAD_COLUMNS = {
    "Male Output": "Male",
    "Hulhumale Output": "Hulhumale",
    "Villingili Output": "Villingili",
    "Gulhifalhu Output": "Gulhifalhu",
    "Thilafushi Output": "Thilafushi",
}
# older column names, renamed on reading (the 9 Nov 2026 file used "Villimale" for Villingili)
LOAD_COLUMN_ALIASES = {"Villimale Output": "Villingili Output"}
LOAD_TOTAL_COLUMN = "Total Coincident System Profile"  # checked against the sum of the islands
YEAR = 2019  # calendar of the load (non-leap, 365 days); VRE is paired by month, day and hour

# --- VRE input (pre-analysis/maldives_vre/data/vre_hourly_<year>.csv) ------------------------
# Agreed 13 Nov 2026: 2019 hours (the load year), wind scaled to the 2015-2023 mean (prepare_vre.py)
WEATHER_YEAR = 2019
VRE_FILE = INPUTS / f"vre_hourly_{WEATHER_YEAR}_windLT.csv"
VRE_TIME_COLUMN = "local_time"       # columns are <zone>_<tech>; 29 Feb is dropped if present
VRE_ZONES = ["Male", "Hulhumale", "Villingili", "Gulhifalhu", "Thilafushi"]
VRE_TECHS = ["PV", "PV1AX", "PV2AX", "OnshoreWind", "OffshoreWind"]

# --- Seasons -------------------------------------------------------------------------------
# month -> season number (EPM q = "Q<n>"); Q1 dry NE monsoon, Q2 wet SW monsoon,
# as in data_MDV/pHours.csv (Q1 151 days, Q2 214 days).
SEASON_OF_MONTH = {12: 1, 1: 1, 2: 1, 3: 1, 4: 1,
                   5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2, 11: 2}

# --- Method settings -----------------------------------------------------------------------
# Series used to select the days. The islands are within ~10 km, so VRE is near-identical
# across zones: the system load and Malé PV / onshore wind drive the selection. All zone
# profiles are then taken from the selected days and validated.
PONCELET_SERIES = {        # name in the Poncelet input -> series in timeseries_clean.csv
    "Load": "Load_system",
    "PV": "Male_PV",
    "Wind": "Male_OnshoreWind",
    # 2-axis tracking PV has its own daily shape; without it the days missed tracking-PV
    # energy by ~5% (12% in one season). compare_setups.py setup C, 10 Nov 2026.
    "PVtrack": "Male_PV2AX",
}
CORR_SERIES = {            # (x - mean_x) * (y - mean_y) with annual means, names as in Albania
    "PVLoadcorr": ("PV", "Load"),
    "WindLoadcorr": ("Wind", "Load"),
    "PVWindcorr": ("PV", "Wind"),
}

N_REP_DAYS = 3             # Poncelet days per season (5 days with the 2 special days; agreed 13 Nov 2026)
N_BINS = 30                # duration-curve bins

# CPLEX stopping rules, written to cplex.opt for each season. With ~150-210 candidate days
# per season (BiH: ~28 per month) the solver finds good days quickly but proving optimality
# can take hours: Q2 was still at a 53% gap after 20 minutes. The run stops at the limit and
# uses the best days found; the gap is reported by step 2.
# The limit is in deterministic ticks, not seconds, and the thread count is fixed, so a
# rerun picks the same days (a wall-clock limit gave different days for the same inputs).
# On this PC ~430 ticks = 1 s. 13 Nov 2026: at 500,000 ticks Q1 reached the 1% gap but Q2 stopped
# at a 60% gap; at 2,500,000 ticks Q2 also reached 1% (after ~49 min) with better days (objective
# 2.94 vs 3.33). Q1 stops at the gap well before either limit, so its days do not change.
MIP_DET_TIME_LIMIT_TICKS = 2_500_000
MIP_THREADS = 12
MIP_REL_GAP = 0.01            # stop earlier if the gap is below 1%
MIP_TIME_LIMIT_S = 14_400     # safety stop only; must not bind, or the result is not reproducible

# Special days chosen before Poncelet and added back with weight 1, per season.
# (name, Poncelet series, rule, daily statistic). Agreed 13 Nov 2026.
SPECIAL_DAY_RULES = [
    ("max_Load", "Load", "max", "max"),    # day with the highest hourly system load
    ("min_Wind", "Wind", "min", "mean"),   # day with the lowest average wind
    # ("min_PV", "PV", "min", "mean"),     # day with the lowest average PV (BiH setup)
]
SPECIAL_DAY_OVERRIDES = {}  # {(season, rule_name): day_of_year} to replace a rule's pick by hand

# --- EPM export ----------------------------------------------------------------------------
# zone key -> EPM zone name, spelled exactly as in data_MDV/zcmap.csv
# (trailing spaces and the apostrophe in "Hulhumale' " were removed from data_MDV on 12 Nov 2026)
EPM_ZONES = {
    "Male": "Male",
    "Hulhumale": "Hulhumale",
    "Villingili": "Villingili",
    "Gulhifalhu": "Gulhifalhu",
    "Thilafushi": "Thilafushi",
}
# EPM tech -> profile in the VRE file. The EPM techs are those with HourlyVariation = 1 that
# data_MDV uses (resources/pTechFuel.csv and supply/pGenDataInput*.csv, commit deaa99f6, 13 Nov 2026).
# PV1AX/PV2AX are not EPM techs in data_MDV, so they are not exported (2-axis PV still helps pick
# the days). FPV and RPV use the fixed-PV profile (agreed 13 Nov 2026).
EPM_TECHS = {
    "PV": "PV",
    "FPV": "PV",
    "RPV": "PV",
    "OnshoreWind": "OnshoreWind",
    "OffshoreWind": "OffshoreWind",
}
EPM_ZCMAP = REPO / "epm" / "input" / "data_MDV" / "zcmap.csv"  # to check zone names
EPM_DECIMALS = 4
EPM_HOUR_LABELS = [f"t{h:02d}" for h in range(1, 25)]  # data_MDV uses t01..t24

# Series drawn as duration-curve charts in the validation workbook (all are in the tables).
CHART_SERIES = ["Load_system", "Load_Male", "Male_PV", "Male_OnshoreWind"]

# --- Tools ---------------------------------------------------------------------------------
# GAMS: the GAMS_EXE environment variable, else gams on the PATH, else the default Windows install
GAMS_EXE = Path(os.environ.get("GAMS_EXE") or shutil.which("gams") or r"C:\GAMS\52\gams.exe")
GAMS_MODEL = ROOT / "gams" / "OptimizationModel_MDV.gms"  # the Albania/BiH model, unchanged
GAMS_INPUT_NAME_IN_MODEL = "OptInput_BiH"                 # input name the .gms reads; replaced per run

# --- Output folders (compare_setups.py points these elsewhere) ------------------------------
OUT = ROOT / "outputs"
DIR_PREPARE = OUT / "1_prepare"
DIR_PONCELET = OUT / "2_poncelet"
DIR_REPDAYS = OUT / "3_repdays"
DIR_EPM = OUT / "4_epm_inputs"


def set_output(out):
    """Point all output folders at another root (used by compare_setups.py)."""
    global OUT, DIR_PREPARE, DIR_PONCELET, DIR_REPDAYS, DIR_EPM
    OUT = Path(out)
    DIR_PREPARE, DIR_PONCELET = OUT / "1_prepare", OUT / "2_poncelet"
    DIR_REPDAYS, DIR_EPM = OUT / "3_repdays", OUT / "4_epm_inputs"
