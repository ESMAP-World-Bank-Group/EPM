"""Border prices of the Int scope on any set of representative days. New files only.

Source. The two Int border price tables of the v6 family, trade/pTradePrice_robg_v6.csv and
trade/pTradePriceExport_robg_v6.csv, are read by every column of scenarios_v66.csv. They are keyed by representative
day and hour, and most of their rows hang on the calendar dates of the days. This script rebuilds them for the days of
any set by running, on those days, the builders that wrote the installed files:
    pre-analysis/pipelines/build_trade_prices_robg.py, eu_price.py, eu_price_level.py   v5 tables (20 October 2026)
    pre-analysis/pipelines/build_robg_v6.py, edit 1                                    v6 tables (21 November 2026)
Their functions are imported and called. A module constant that points at the days or at an output folder (REPDAYS_DIR,
OUT_DIR and TYNDP_CACHE of the v5 builder; DATA, REPDAYS and TRADE of the v6 builder) is set for the call and restored
after it, so that no reused function reads the installed days or writes outside --outdir. The repository and the data
folders are only read.

Method, block by block of the installed tables (zones, years):
  A  Serbia, NorthMacedonia, Greece, Moldova, Ukraine, 2024 and 2025: the v5 rows, on an observed basis,
         import = L_HU(y) x r(z) x S(q,d,t) x T(z,q,t) / D(q,t) x eur_usd, export = import x (1 - 0.025)
     S  2023 day-ahead price (ENTSO-E cache, UTC) on the calendar date of each representative day, over its pHours
        weighted mean; written with six decimals and read back (eu_price.run). Greek series for Greece, Hungarian
        series for the four others.
     D  pHours weighted mean of S over the days of the quarter, hour by hour. S / D is what moves with the days.
     T  observed 2024 day-ahead profile by quarter and hour (GR for Greece, RO for Moldova, HU otherwise), weighted
        mean 1. r: observed 2024 mean over the Hungarian one (1 for a zone without a series). L: Hungarian level,
        observed 2024 joined to TYNDP 2024 NT 2030, CENTRAL (eu_price_level.run). T, r and L do not depend on the days.
  B  Austria, Slovakia, Croatia, Slovenia, 2024 and 2025: the Hungarian v5 row of block A (three decimals) times the
     ratio of the observed 2024 day-ahead profiles of the zone and of Hungary, by quarter and hour.
  C  the nine neighbours, 2030 to 2053: TYNDP 2026 NT+ node prices, three weather scenarios weighted, capped at 300 EUR,
     moved to UTC, read at the positions of the days on the 2025 calendar, each quarter scaled to the mean of its full
     hours; linear between 2030, 2035, 2040 and 2050, flat after. Import = hub x eur_usd, export x (1 - 0.025).
  D  the nine neighbours, 2026 to 2029: linear, cell by cell, between the 2025 row (A or B) and the 2030 row (C).
  E  Iran, Iraq, Syria, Russia, Kazakhstan: the rows of trade/pTradePrice_eu_central.csv and of its export twin. They
     are the same on every day of a quarter (checked), so they are copied by quarter.
  Floor 0.01 USD/MWh; in a row of C or D the export price never exceeds the import price. Hungary leaves the table.

  Row order. The keys do not depend on the dates: with the labels d1 to d7 in each quarter the order of the installed
  files is kept (inside a zone Q1 to Q4 d1 to d6, then Q1 to Q4 d7, years inside; the zones of block E in two passes,
  as in their source). Other labels follow the rows of pHours.csv, one block per zone.

  Glue. The steps that build_trade_prices_robg.assemble() and the Int section of build_robg_v6.edit1_border_prices()
  run between the reused functions are repeated here (assemble_v5, border_context, int_rows), so that they work with
  any day labels and serve the variants. On every run with the labels of the installed files, both original
  functions are also run on the same days and must return the same bytes (edit 1 with its Ext half switched off: the
  Ext source files are copied unchanged into the work folder and its Ext output is dropped). repday_selection() of
  edit 1 is written for 28 days: a set of another size runs the same code with its own count (repday_selection_any).

Variants (--variants), the other price files of the Int columns of scenarios_v65.csv, built from the rows above:
  t24nt         pTradePrice_robg_t24nt_v62.csv     EU24NT    TYNDP 2024 NT 2030 and 2040 in blocks C and D
  t24de         pTradePrice_robg_t24de_v63.csv     EU24DE    NT 2030, DE 2035, 2040, 2050; Moldova and Ukraine
                                                             (absent from DE) on the tables of t24nt
  t24ga         pTradePrice_robg_t24ga_v63.csv     EU24GA    NT 2030, GA 2035, 2040, 2050; idem
  t26lev        pTradePrice_robg_t26lev_v63.csv    EU26LEV   TYNDP 2026 NT+ 2030, LEV 2035 and 2040, NT+ weights
  t26hev        pTradePrice_robg_t26hev_v63.csv    EU26HEV   NT+ 2030, HEV 2035 and 2040
      chain of deck_generators/8611614f/screen3/build_int_cases.py (local, 3 December 2026), repeated here: blocks A,
      B and E as the central, the tables of the case in C and D. TYNDP 2024 hourly tables (Data/EU/TYNDP/analysis/
      output/hourly_all_<table>.parquet): EUR 2022 to EUR 2024 by the euro area HICP, clock shift 1 h, 8,736 hours
      from 1 January to 30 December. A day on 31 December has no value there: the three t24 variants are then not
      built, unless --t24-pad-dec31 gives that day the hours of 30 December (an assumption of this script, logged;
      it changes nothing for a set without such a day). LEV and HEV hourly tables: extraction of 3 December 2026
      under deck_generators/8611614f/screen3/variants (local, not in git).
  worldgashigh  pTradePrice_robg_worldgashigh_v6.csv   WorldGasHigh   the rows of the nine neighbours from 2030 times
  worldgaslow   pTradePrice_robg_worldgaslow_v6.csv    WorldGasLow    the cost of gas with CO2 at a TTF of 23.2 (5.2)
      USD/MMBtu over the same cost in the central (build_sens_v6.py: gas_border_factors, scaled_prices).
  kazpricehigh  pTradePrice_robg_kazpricehigh_v63.csv  KazPriceHigh   every Kazakhstan price times 1.2 (0.8)
  kazpricelow   pTradePrice_robg_kazpricelow_v63.csv   KazPriceLow    (tools/build_v63_projects.py: kaz_prices).
  Each name stands for the import file and its export twin (pTradePriceExport_...).

Checks. Day set: labels, days within their quarter, weights equal in pHours.csv and repr_days.csv, quarter weights
summing to the days of the quarter. Gate G2bis of the price shape (duration curve of the 2023 prices rebuilt from the
days within 15 percent of the mean at P10 and P90): reported, fatal with --strict-gates (fatal in the v5 builder).
Tables: the checks of edit 1 (weighted mean of every neighbour in the TYNDP years against the source mean; same row
count per zone) and, for the variants, those of build_int_cases.py.
Regression: with --compare-dir every written file is compared, value by value, with the file of the same name in
COMPARE_DIR/trade (or COMPARE_DIR); largest gap by zone and year block in prices_for_days/compare.csv. On the days of
the installed files (Data/repdays_v66/sets/old) every written file equals the installed one byte for byte: the central
pair, the nine variant pairs and the two v5 tables (run of 25 December 2026).

Files, under --outdir:
    trade/pTradePrice_robg_v6.csv, trade/pTradePriceExport_robg_v6.csv          the central tables
    trade/<variant files>                                                       with --variants
    prices_for_days/inputs/days/      the day set as read (pHours.csv with the header q,d,t01..t24)
    prices_for_days/v5_chain/         shape S, level L, their QC files and the TYNDP caches they read
    prices_for_days/v5/               v5 tables on the days (not model inputs)
    prices_for_days/tyndp_anchors.csv, table_means_usd.csv, compare.csv, manifest.csv, prices_for_days.log

Usage (from EPM/, Python of gams_env):
    python pre-analysis/representative_days/v66/prices_for_days.py --days DIR --outdir DIR2
    python pre-analysis/representative_days/v66/prices_for_days.py --days DIR --outdir DIR2 --variants all \
        --compare-dir epm/input/data_blacksea
  Options: --variants t24nt,worldgashigh,... or all; --strict-gates; --t24-pad-dec31; --t24-dir and
  --t26-variants-dir for the TYNDP tables of the variants.
  Exit code: 0 done; 1 stopped (see the log; a table is written only once its checks have passed); 2 the central
  tables are written but a requested variant is not. Files of an earlier run of this script in the same --outdir
  (its own file names in trade/, and prices_for_days/) are removed at the start.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True          # the builders are imported: no bytecode is left in the repository

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
EPM = HERE.parents[3]
PRE = EPM / "pre-analysis"
INPUT = EPM / "epm" / "input"
ROOT = EPM.parent
sys.path.insert(0, str(PRE / "pipelines"))
sys.path.insert(1, str(EPM / "tools"))

import build_robg_v6 as v6  # noqa: E402            edit 1: day selection, TYNDP anchors, priced rows, text tables
import build_trade_prices_robg as v5  # noqa: E402  v5 chain: S x T / D on the Hungarian level
import eu_price  # noqa: E402                       shape S
import eu_price_level  # noqa: E402                 level L

HOURS = v6.HOURS
QUARTER_DAYS = {"Q1": 90, "Q2": 91, "Q3": 92, "Q4": 92}      # 2023, the year of the days (2025, read by edit 1, alike)
QUARTER_MONTH = {"Q1": 1, "Q2": 4, "Q3": 7, "Q4": 10}
DAY_YEAR = 2023
CENTRAL = ("pTradePrice_robg_v6.csv", "pTradePriceExport_robg_v6.csv")
V5_NAMES = ("pTradePrice_robg.csv", "pTradePriceExport_robg.csv")
EXT_SOURCE = ("pTradePrice_eu_central.csv", "pTradePriceExport_eu_central.csv")    # read by edit 1, Ext half
OCTOBER = v5.OUT_DIR                     # pre-analysis/output_prices/robg, folder of the October run (read only)
OCTOBER_CACHES = ("tyndp2024_marginal_cost.csv", "tyndp_nt_mc_profile.csv")
BLOCKS = (("2024-2025", 2024, 2025), ("2026-2029", 2026, 2029), ("2030+", 2030, 9999))

# ── Variants ────────────────────────────────────────────────────────────────
VARIANTS = {   # name: label of the scenario columns, import file, export file
    "t24nt": ("EU24NT", "pTradePrice_robg_t24nt_v62.csv", "pTradePriceExport_robg_t24nt_v62.csv"),
    "t24de": ("EU24DE", "pTradePrice_robg_t24de_v63.csv", "pTradePriceExport_robg_t24de_v63.csv"),
    "t24ga": ("EU24GA", "pTradePrice_robg_t24ga_v63.csv", "pTradePriceExport_robg_t24ga_v63.csv"),
    "t26lev": ("EU26LEV", "pTradePrice_robg_t26lev_v63.csv", "pTradePriceExport_robg_t26lev_v63.csv"),
    "t26hev": ("EU26HEV", "pTradePrice_robg_t26hev_v63.csv", "pTradePriceExport_robg_t26hev_v63.csv"),
    "worldgashigh": ("WorldGasHigh", "pTradePrice_robg_worldgashigh_v6.csv", "pTradePriceExport_robg_worldgashigh_v6.csv"),
    "worldgaslow": ("WorldGasLow", "pTradePrice_robg_worldgaslow_v6.csv", "pTradePriceExport_robg_worldgaslow_v6.csv"),
    "kazpricehigh": ("KazPriceHigh", "pTradePrice_robg_kazpricehigh_v63.csv",
                     "pTradePriceExport_robg_kazpricehigh_v63.csv"),
    "kazpricelow": ("KazPriceLow", "pTradePrice_robg_kazpricelow_v63.csv", "pTradePriceExport_robg_kazpricelow_v63.csv"),
}
# Table years of the TYNDP variants (build_int_cases.py, CASES): source kind and table
TYNDP_CASES = {
    "t24nt": {2030: ("t24", "NT2030"), 2040: ("t24", "NT2040")},
    "t24de": {2030: ("t24", "NT2030"), 2035: ("t24", "DE2035"), 2040: ("t24", "DE2040"), 2050: ("t24", "DE2050")},
    "t24ga": {2030: ("t24", "NT2030"), 2035: ("t24", "GA2035"), 2040: ("t24", "GA2040"), 2050: ("t24", "GA2050")},
    "t26lev": {2030: ("ntplus", 2030), 2035: ("lev", 2035), 2040: ("lev", 2040)},
    "t26hev": {2030: ("ntplus", 2030), 2035: ("hev", 2035), 2040: ("hev", 2040)},
}
# TYNDP 2024 DE and GA do not model Ukraine (UA00) and Moldova (MD00): such a node takes the tables of the fallback.
FALLBACK = {"t24de": "t24nt", "t24ga": "t24nt"}
T24_DIR = ROOT / "Data" / "EU" / "TYNDP" / "analysis" / "output"
T26_DIR = ROOT / "deck_generators" / "8611614f" / "screen3" / "variants"
T24_HOURS, T24_MONEY_YEAR, T24_CLOCK_SHIFT = 8736, 2022, 1
T24_COLUMN = "%s|Marginal Cost [€]"
T24_LABELS = ("01JAN00:00", "30DEC23:00")
WEIGHT_TOL = 0.002                       # weights solved for LEV and HEV against the central NT+ weights
KPI_TOL = 0.05                           # EUR/MWh, KPI reproduction of the LEV and HEV extraction


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        for line in (str(text).splitlines() or [""]):
            self.lines.append(line)
            print(line, flush=True)


LOG = Log()
WRITTEN = {}            # relative path under --outdir: bytes written


def fail(msg):
    raise SystemExit("ERROR: " + msg)


@contextmanager
def patched(module, **values):
    """Module constants set for the duration of a call, then restored."""
    missing = [k for k in values if not hasattr(module, k)]
    if missing:
        fail("%s has no constant %s" % (module.__name__, ", ".join(missing)))
    old = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield module
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def md5(data):
    return hashlib.md5(data).hexdigest()


# ── Day set ─────────────────────────────────────────────────────────────────
def read_days(src, dst):
    """The day set of `src`, checked, copied to `dst` with the pHours header of the model (q, d, t01 to t24)."""
    for name in ("repr_days.csv", "pHours.csv"):
        if not (src / name).is_file():
            fail("%s is missing in %s" % (name, src))
    rd = pd.read_csv(src / "repr_days.csv", dtype={"season": str, "daytype": str})
    need = ["season", "day", "weight", "daytype"]
    if any(c not in rd.columns for c in need):
        fail("repr_days.csv: columns %s expected, found %s" % (need, list(rd.columns)))
    raw = (src / "pHours.csv").read_bytes()
    bom = raw[:3] == b"\xef\xbb\xbf"
    text = raw[3:].decode("utf-8") if bom else raw.decode("utf-8")
    eol = "\r\n" if "\r\n" in text[:4096] else "\n"
    lines = text.split(eol)
    head = lines[0].split(",")
    if head[:2] not in (["q", "d"], ["season", "daytype"]) or len(head) != 26 \
            or any(not h.startswith("t") or not h[1:].isdigit() or int(h[1:]) != i + 1 for i, h in enumerate(head[2:])):
        fail("pHours.csv: header q,d,t01..t24 (or season,daytype,t1..t24) expected, found %s" % lines[0][:60])
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "repr_days.csv", dst / "repr_days.csv")
    (dst / "pHours.csv").write_bytes((b"\xef\xbb\xbf" if bom else b"")
                                     + eol.join([",".join(["q", "d"] + HOURS)] + lines[1:]).encode("utf-8"))
    ph = pd.read_csv(dst / "pHours.csv", dtype={"q": str, "d": str})

    bad = sorted(set(rd["season"]) - set(QUARTER_DAYS))
    if bad:
        fail("repr_days.csv: seasons %s are not quarters" % bad)
    for r in rd.itertuples():
        if not 1 <= int(r.day) <= QUARTER_DAYS[r.season]:
            fail("repr_days.csv: %s day %s is outside the quarter (%d days)" % (r.season, r.day, QUARTER_DAYS[r.season]))
    if rd.duplicated(["season", "daytype"]).any() or rd.duplicated(["season", "day"]).any():
        fail("repr_days.csv: a label or a day appears twice in a quarter")
    pairs = list(zip(ph["q"], ph["d"]))
    if len(set(pairs)) != len(pairs):
        fail("pHours.csv: a (q, d) label appears twice")
    if set(pairs) != set(zip(rd["season"], rd["daytype"])):
        fail("pHours.csv and repr_days.csv do not hold the same (quarter, day) labels")
    w = ph.set_index(["q", "d"])[HOURS].astype(float)
    if (w.nunique(axis=1) != 1).any():
        fail("pHours.csv: a day carries different weights across its hours")
    for r in rd.itertuples():
        if abs(float(w.loc[(r.season, r.daytype)].iloc[0]) - float(r.weight)) > 1e-9:
            fail("pHours.csv and repr_days.csv disagree on the weight of %s %s" % (r.season, r.daytype))
    for q, n in QUARTER_DAYS.items():
        got = float(rd.loc[rd["season"] == q, "weight"].sum())
        if abs(got - n) > 1e-9:
            fail("the weights of %s sum to %g days, %d expected" % (q, got, n))
    if (rd["weight"] != rd["weight"].round()).any():
        LOG("  note: a weight is not a whole number of days; gate G2bis rebuilds the year with whole days")
    dates = {(r.season, r.daytype): dt.date(DAY_YEAR, QUARTER_MONTH[r.season], 1) + dt.timedelta(days=int(r.day) - 1)
             for r in rd.itertuples()}
    LOG("  %d days read from %s" % (len(rd), src))
    for q in QUARTER_DAYS:
        LOG("    %s  %s" % (q, "  ".join("%s %s (%g)" % (d, dates[(q, d)].strftime("%d %b"), w.loc[(q, d)].iloc[0])
                                       for (qq, d) in pairs if qq == q)))
    return SimpleNamespace(dir=dst, rd=rd, pairs=pairs, dates=dates)


def key_order(days):
    """Keys (q, d) and years of the tables: the order of the installed files when the labels are theirs."""
    ref = pd.read_csv(v5.REF_IMPORT, dtype=str)
    g = ref[ref["zext"] == "Greece"]
    ref_pairs = list(dict.fromkeys(zip(g["q"], g["d"])))
    years = list(dict.fromkeys(int(y) for y in g["year"]))
    if list(zip(g["q"], g["d"], g["year"].astype(int))) != [(q, d, y) for (q, d) in ref_pairs for y in years]:
        fail("%s: the Greece block is not ordered by day, then by year" % v5.REF_IMPORT.name)
    standard = set(ref_pairs) == set(days.pairs)
    if not standard:
        LOG("  note: the day labels differ from those of the installed files; rows follow pHours.csv")
    return SimpleNamespace(pairs=ref_pairs if standard else list(days.pairs), years=years, standard=standard)


# ── Blocks A and E: the v5 tables on the days ───────────────────────────────
def assemble_v5(ref_path, priced, order):
    """build_trade_prices_robg.assemble() on any day labels. The zones it keeps are copied by quarter: with the
    labels of the source they keep its row order (two passes over the zones, days d1 to d6 then d7), otherwise each
    zone is one block in the order of the keys."""
    ref = pd.read_csv(ref_path, dtype=str)
    if list(ref.columns) != v5.KEY + HOURS:
        fail("%s: unexpected header" % ref_path.name)
    kept = [z for z in dict.fromkeys(ref["zext"]) if z not in v5.DROPPED + tuple(priced)]
    by_q = {}
    for (z, q, y), g in ref[ref["zext"].isin(kept)].groupby(["zext", "q", "year"], sort=False):
        cells = g[HOURS].drop_duplicates()
        if len(cells) != 1:
            fail("%s %s %s %s: the days of the quarter differ, the rows cannot be copied by quarter"
                 % (ref_path.name, z, q, y))
        by_q[(z, q, int(y))] = list(cells.iloc[0])
    if order.standard:
        src = ref[ref["zext"].isin(kept)]
        rows = [[z, q, d, y] + by_q[(z, q, int(y))] for z, q, d, y in zip(src["zext"], src["q"], src["d"], src["year"])]
    else:
        rows = [[z, q, d, str(y)] + by_q[(z, q, y)] for z in kept for (q, d) in order.pairs for y in order.years]
    blocks = [pd.DataFrame(rows, columns=v5.KEY + HOURS)]
    keys = pd.DataFrame([(q, d, y) for (q, d) in order.pairs for y in order.years], columns=["q", "d", "year"])
    for z, frame in priced.items():
        b = keys.merge(frame, on=["q", "d", "year"], how="left")
        if b[HOURS].isna().any().any():
            fail("%s: %d keys without a price" % (z, int(b[HOURS].isna().any(axis=1).sum())))
        b.insert(0, "zext", z)
        b[HOURS] = b[HOURS].map(lambda v: f"{v:.{v5.DECIMALS}f}")
        b["year"] = b["year"].astype(str)
        blocks.append(b[v5.KEY + HOURS])
    return pd.concat(blocks, ignore_index=True), kept


def v5_tables(days, order, work, strict):
    """The v5 Int tables on the days: build_trade_prices_robg.main() with its days and output folder redirected."""
    chain = work / "v5_chain"
    chain.mkdir(parents=True, exist_ok=True)
    for name in OCTOBER_CACHES:      # TYNDP tables cached by the October run, taken as that run took them
        if (OCTOBER / name).is_file():
            shutil.copyfile(OCTOBER / name, chain / name)
    codes = sorted({v5.SHAPE_STAND_IN.get(c, c) for _, c in v5.PRICED.values()})
    names = {"HU": "Hungary", "GR": "Greece"}
    with patched(v5, REPDAYS_DIR=days.dir, OUT_DIR=chain, TYNDP_CACHE=chain / "tyndp_nt_mc_profile.csv"), \
            patched(eu_price, ZONES={c: names[c] for c in codes}), \
            patched(eu_price_level, ZONES={"HU": v5.LEVEL_ZONE}, TYNDP_CODES={v5.LEVEL_ZONE: "HU00"}):
        # The calls of build_shape_level(), with gate G2bis reported instead of fatal unless --strict-gates
        qc_s = eu_price.run(v5.CACHE_DIR, v5.REPDAYS_DIR, v5.OUT_DIR, v5.SHAPE_YEAR, 15.0, "Georgia", log=LOG)
        for zone, q in qc_s["zones"].items():
            g = q["G2bis_duration_curve"]
            LOG("  gate G2bis %-8s %s, worst %s %.1f percent of the mean (tolerance %.0f)" % (
                zone, "PASS" if g["pass"] else "FAIL", g["worst_percentile"], g["worst_p10_p90_dev_pct"],
                qc_s["gate_G2bis_tolerance_pct"]))
        if qc_s["G2bis_failed_zones"]:
            msg = "gate G2bis of the price shape failed: %s" % "; ".join(qc_s["G2bis_failed_zones"])
            if strict:
                fail(msg + " (--strict-gates)")
            LOG("  WARNING: %s. The v5 builder stops there; the tables are built and the gate is reported." % msg)
        qc_l = eu_price_level.run(v5.CACHE_DIR, v5.TYNDP_DIR, v5.DEFLATORS, v5.OUT_DIR, 2022, [2024], [2023, 2024],
                                  log=LOG)
        if qc_l["failed"]:
            LOG("  level diagnostics not met, as in the October run (not fatal there either): %s" % qc_l["failed"])
        shape = pd.read_csv(chain / "shape_S.csv")
        level = pd.read_csv(chain / "level_L.csv")
        level = level[(level["zone"] == v5.LEVEL_ZONE) & (level["scenario"] == v5.LEVEL)]
        if level.empty:
            fail("no %s level for %s" % (v5.LEVEL, v5.LEVEL_ZONE))
        level = level[["year", "L_eur2024"]].reset_index(drop=True)
        if (OCTOBER / "level_L.csv").is_file():
            same = (chain / "level_L.csv").read_bytes() == (OCTOBER / "level_L.csv").read_bytes()
            LOG("  level L %s the file of the October run (%s)" % ("identical to" if same else "DIFFERS from",
                                                                   OCTOBER / "level_L.csv"))
        # The rest of main()
        tyndp = v5.tyndp_profiles()
        obs = {c: v5.observed(c) for c in sorted({c for _, c in v5.PRICED.values()})}
        w = eu_price.hour_weights(pd.read_csv(days.dir / "pHours.csv"))
        wqt = w.groupby(["q", "t"])["w"].sum().rename("W").reset_index()
        cfg = pd.read_csv(v5.NETBACK_CFG, comment="#")
        lam = float(cfg[(cfg["series"] == "lambda") & (cfg["year"] == 0)]["value"].iloc[0])
        dfl = pd.read_csv(v5.DEFLATORS, comment="#")
        rate = float(dfl[(dfl["series"] == "eur_usd") & (dfl["year"] == 2024)]["value"].iloc[0])
        imp, exp = {}, {}
        for zone in v5.PRICED:
            hub, _, _ = v5.price_zone(zone, shape, level, tyndp, obs, w, wqt, rate)
            imp[zone], exp[zone] = hub, v5.netback(hub, lam)

    out = work / "v5"
    out.mkdir(parents=True, exist_ok=True)
    for ref, priced, name in ((v5.REF_IMPORT, imp, V5_NAMES[0]), (v5.REF_EXPORT, exp, V5_NAMES[1])):
        table, kept = assemble_v5(ref, priced, order)
        if order.standard:
            same = v5.assemble(ref, priced).to_csv(index=False) == table.to_csv(index=False)
            LOG("  check, %s: build_trade_prices_robg.assemble() on the same days returns the same table: %s"
                % (name, "PASS" if same else "FAIL"))
            if not same:
                fail("the v5 assembly differs from build_trade_prices_robg.assemble()")
        v5.write_like(table, ref, out / name)
        LOG("  %s: %d rows; copied by quarter from %s: %s" % (name, len(table), ref.name, ", ".join(kept)))
    return out


# ── Blocks B, C and D: the Int section of edit 1 ────────────────────────────
def repday_selection_any():
    """build_robg_v6.repday_selection() for a set of any size: the same code with the day count of the set in place
    of 28. Used only when the set does not hold 28 days."""
    ph = pd.read_csv(v6.DATA / "pHours.csv")
    w = ph.melt(id_vars=["q", "d"], value_vars=HOURS, var_name="t", value_name="w")
    rd = pd.read_csv(v6.REPDAYS)
    rd["season_i"] = rd["season"].str[1:].astype(int)
    idx = pd.date_range("%d-01-01" % v6.CALENDAR_YEAR, periods=8760, freq="h")
    cal = pd.DataFrame({"j": np.arange(8760), "season_i": (idx.month - 1) // 3 + 1, "hod": idx.hour, "date": idx.date})
    cal["day"] = cal.groupby("season_i").cumcount() // 24 + 1
    sel = cal.merge(rd[["season_i", "day", "season", "daytype", "weight"]], on=["season_i", "day"])
    sel = sel.rename(columns={"season": "q", "daytype": "d", "weight": "w_repr"})
    sel["t"] = ["t%02d" % (x + 1) for x in sel["hod"]]
    sel = sel.merge(w, on=["q", "d", "t"], how="left").sort_values(["q", "d", "hod"]).reset_index(drop=True)
    if len(sel) != len(rd) * 24 or sel["w"].isna().any():
        fail("representative days: %d hours selected, %d expected" % (len(sel), len(rd) * 24))
    if (sel.groupby(["q", "d"])["date"].nunique() != 1).any():
        fail("a representative day spans two calendar dates")
    if not np.allclose(sel["w"], sel["w_repr"]):
        fail("pHours.csv and repr_days.csv disagree on the day weights")
    quarter_hours = cal.groupby("season_i").size()
    got = sel.groupby("season_i")["w"].sum()
    if not np.allclose(got.to_numpy(), quarter_hours.to_numpy()):
        fail("the weights of a quarter do not sum to its hours: %s" % got.to_dict())
    return sel, cal["season_i"].to_numpy()


def border_context(days, v5dir):
    """Inputs of the Int section of edit1_border_prices() on the days: selection, v5 sources, block B."""
    with patched(v6, DATA=days.dir, REPDAYS=days.dir / "repr_days.csv", TRADE=v5dir):
        usd = v6.config_value("price_deflators.csv", "eur_usd", 2024)
        lam = v6.config_value("eu_price_netback.csv", "lambda", 0)
        if len(days.rd) == 28:                  # the size repday_selection() of edit 1 is written for
            sel, season_of_hour = v6.repday_selection()
        else:
            LOG("  note: %d days, build_robg_v6.repday_selection() takes 28; the same code runs with %d"
                % (len(days.rd), len(days.rd)))
            sel, season_of_hour = repday_selection_any()
        src_i, src_e = v6.Lines(v6.TRADE / V5_NAMES[0]), v6.Lines(v6.TRADE / V5_NAMES[1])
    if abs(lam - v6.INT_LOSS) > 1e-12:
        fail("the AC loss of eu_price_netback.csv (%s) is not the Int border loss (%s)" % (lam, v6.INT_LOSS))
    sel_w = {k: g.sort_values("hod")["w"].to_numpy() for k, g in sel.groupby(["q", "d"])}
    keys = [v6.Lines.key(r) for r in src_i.rows]
    if keys != [v6.Lines.key(r) for r in src_e.rows]:
        fail("the v5 import and export tables do not share their keys")
    greece = [(q, d, y) for (z, q, d, y) in keys if z == "Greece"]
    days_ = list(dict.fromkeys((q, d) for (q, d, _) in greece))
    years = sorted({y for (_, _, y) in greece})
    new_years = [y for y in years if y not in v6.OBSERVED_YEARS]
    if len(days_) != len(sel_w) or set(days_) != set(sel_w) or years[0] != v6.OBSERVED_YEARS[0]:
        fail("the v5 Greece block does not carry the %d days of the set from %d" % (len(sel_w), v6.OBSERVED_YEARS[0]))
    at = {k: i for i, k in enumerate(keys)}
    if len(at) != len(keys):
        fail("duplicate keys in the v5 table")
    prof_hu, mean_hu = v6.observed_profile(v6.INT_PROXY_CODE)
    if prof_hu.to_numpy().min() < v6.PROFILE_MIN:
        fail("the observed Hungarian profile falls to %.2f EUR/MWh" % prof_hu.to_numpy().min())
    new_obs = {}
    for zone, code in v6.INT_NEW.items():
        prof, mean = v6.observed_profile(code)
        ratio = prof / prof_hu
        LOG("  %s 2024 and 2025: Hungary v5 x observed %d profile ratio, annual %.3f, cells %.2f to %.2f" % (
            zone, v6.OBSERVED_PROFILE_YEAR, mean / mean_hu, ratio.to_numpy().min(), ratio.to_numpy().max()))
        for year in v6.OBSERVED_YEARS:
            for (q, d) in days_:
                hu = v6.Lines.values(src_i.rows[at[(v6.INT_PROXY, q, d, year)]])
                imp = np.maximum(hu * ratio.loc[q].to_numpy(), v6.FLOOR_USD)
                new_obs[(zone, q, d, year)] = (imp, np.maximum(imp * (1 - v6.INT_LOSS), v6.FLOOR_USD))
    return SimpleNamespace(usd=usd, sel=sel, season_of_hour=season_of_hour, sel_w=sel_w, src_i=src_i, src_e=src_e,
                           keys=keys, greece=greece, days=days_, years=years, new_years=new_years, at=at,
                           new_obs=new_obs)


def int_rows(c, frames, years_by_zone):
    """Rows of the import and export tables, as the Int section of edit1_border_prices() writes them, with the
    table years of each zone (the central: 2030, 2035, 2040, 2050 for all)."""
    usd = c.usd

    def imp_int(hub):
        return np.maximum(hub * usd, v6.FLOOR_USD)

    def exp_int(hub):
        return np.maximum(hub * usd * (1 - v6.INT_LOSS), v6.FLOOR_USD)

    def v5_obs(zone, lines):
        return {(q, d): v6.Lines.values(lines.rows[c.at[(zone, q, d, v6.BLEND_FROM)]]) for (q, d) in c.days}

    priced = {}
    for zone, node in v6.INT_NODES.items():
        table_years = tuple(years_by_zone[zone])
        if zone in v6.INT_NEW:
            obs = ({k: c.new_obs[(zone,) + k + (v6.BLEND_FROM,)][0] for k in c.days},
                   {k: c.new_obs[(zone,) + k + (v6.BLEND_FROM,)][1] for k in c.days})
        else:
            obs = (v5_obs(zone, c.src_i), v5_obs(zone, c.src_e))
        with patched(v6, TYNDP_YEARS=table_years):          # read by priced_rows
            priced[zone] = v6.priced_rows(zone, {y: frames[(node, y)] for y in table_years}, obs, usd,
                                          imp_int, exp_int, c.days, c.new_years)
    out_i, out_e = [], []
    for li, le in zip(c.src_i.rows, c.src_e.rows):
        z, q, d, y = v6.Lines.key(li)
        if z in v6.INT_REMOVED:
            continue
        if z in v6.INT_NODES and y not in v6.OBSERVED_YEARS:
            imp, exp = priced[z][(q, d, y)]
            out_i.append(v6.fmt(z, q, d, y, imp))
            out_e.append(v6.fmt(z, q, d, y, exp))
        else:
            out_i.append(li)
            out_e.append(le)
    for zone in v6.INT_NEW:
        if any(k[0] == zone for k in c.keys):
            fail("%s already has rows in the v5 table" % zone)
        for (q, d, y) in c.greece:
            imp, exp = c.new_obs[(zone, q, d, y)] if y in v6.OBSERVED_YEARS else priced[zone][(q, d, y)]
            out_i.append(v6.fmt(zone, q, d, y, imp))
            out_e.append(v6.fmt(zone, q, d, y, exp))
    return out_i, out_e


def central_tables(c):
    """Central import and export rows, with the checks of edit 1. Returns rows, anchor frames and their trace."""
    trace = []
    nodes = sorted(set(v6.INT_NODES.values()))
    anchors = v6.tyndp_anchor_tables(nodes, c.sel, c.season_of_hour, trace)
    out_i, out_e = int_rows(c, anchors, {z: v6.TYNDP_YEARS for z in v6.INT_NODES})
    trace_df = pd.DataFrame(trace)
    means = v6.table_means(out_i, c.sel_w)
    worst = 0.0
    for zone, node in v6.INT_NODES.items():
        for year in v6.TYNDP_YEARS:
            want = float(trace_df[(trace_df["node"] == node) & (trace_df["year"] == year)]["mean_capped_eur"].iloc[0])
            gap = means[(zone, year)] / c.usd - want
            worst = max(worst, abs(gap))
            if abs(gap) > v6.MEAN_TOL_EUR:
                fail("%s %d: table mean %.3f EUR/MWh away from the TYNDP mean" % (zone, year, gap))
    count = pd.Series([v6.Lines.key(r)[0] for r in out_i]).value_counts()
    if set(count.unique()) != {len(c.greece)}:
        fail("zones with a row count other than %d: %s" % (len(c.greece), count.to_dict()))
    LOG("  check: weighted mean of the import table against the TYNDP 2026 mean in %s, largest gap %.4f EUR/MWh "
        "(tolerance %.2f)" % (", ".join(map(str, v6.TYNDP_YEARS)), worst, v6.MEAN_TOL_EUR))
    LOG("  check: %d zones of %d rows each" % (len(count), len(c.greece)))
    return out_i, out_e, anchors, trace_df


def edit1_oracle(days, v5dir, work):
    """Int tables of edit1_border_prices() itself on the same days. The Ext half reads its source files, copied
    unchanged next to the v5 tables, and finds no zone to reprice; every write is captured in memory."""
    folder = work / "edit1_trade"
    folder.mkdir(parents=True, exist_ok=True)
    for name in V5_NAMES:
        shutil.copyfile(v5dir / name, folder / name)
    for name in EXT_SOURCE:
        shutil.copyfile(v6.TRADE / name, folder / name)
    captured = {}

    def capture(path, payload, check, log):
        captured[Path(path).name] = payload
        return True

    try:
        with patched(v6, DATA=days.dir, REPDAYS=days.dir / "repr_days.csv", TRADE=folder, TRACE=folder, EXT_NODES={},
                     emit=capture):
            ok, _ = v6.edit1_border_prices(check=False)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not ok:
        fail("edit1_border_prices() returned a failure")
    return {name: captured[name] for name in CENTRAL}


# ── Variants ────────────────────────────────────────────────────────────────
def anchor_frame(series, shift, c):
    """Operations of build_robg_v6.tyndp_anchor_tables() on one node and table (build_int_cases.anchor_frame)."""
    j, w, sq = c.sel["j"].to_numpy(), c.sel["w"].to_numpy(), c.sel["season_i"].to_numpy()
    capped, n = 0.0, None
    for wt, v in series:
        n = len(v) if n is None else n
        if len(v) != n or not np.isfinite(v).all() or v.min() < 0:
            fail("an hourly series is short, not finite or negative")
        capped = capped + wt * np.minimum(v, v6.PRICE_CAP_EUR)
    if n is None or int(j.max()) >= n:
        fail("a representative day falls outside the %d hours of the table (31 December in a table of 8,736 hours)"
             % (n or 0))
    utc = np.roll(capped, -shift)
    season = c.season_of_hour[:n]
    sample = utc[j].copy()
    targets = {}
    for q in (1, 2, 3, 4):
        m = sq == q
        target = utc[season == q].mean()
        got = (sample[m] * w[m]).sum() / w[m].sum()
        if got <= 0:
            fail("quarter %d: no positive price on the representative days" % q)
        sample[m] *= target / got
        targets[q] = float(target)
    mean = float((sample * w).sum() / w.sum())
    full = {q: int((c.season_of_hour == q).sum()) for q in (1, 2, 3, 4)}
    expected = sum(full[q] * targets[q] for q in full) / float(sum(full.values()))
    if abs(mean - expected) > 1e-9 * max(1.0, abs(expected)):
        fail("the weighted mean of the days (%.9f) is not the mean of the quarters (%.9f)" % (mean, expected))
    frame = c.sel[["q", "d", "t"]].assign(p=sample).pivot(index=["q", "d"], columns="t", values="p")
    return frame[HOURS], expected


class Sources:
    """Anchor frames of the TYNDP tables of the variants, each read once (build_int_cases.Sources)."""

    def __init__(self, c, central, t24_dir, t26_dir, pad_dec31=False):
        self.c, self.central, self.t24_dir, self.t26_dir, self.pad_dec31 = c, central, t24_dir, t26_dir, pad_dec31
        self.nodes = sorted(set(v6.INT_NODES.values()))
        w = pd.read_csv(v6.HOURLY / "ws_weights.csv", dtype={"ws": str})
        w["ws"] = w["ws"].str.zfill(3)
        self.weights = w
        hicp = {y: v6.config_value("price_deflators.csv", "eur_hicp", y) for y in (T24_MONEY_YEAR, 2024)}
        self.money24 = hicp[2024] / hicp[T24_MONEY_YEAR]
        self._t24, self._t26, self._frames, self.absent, self.files = {}, {}, {}, {}, {}

    def t24(self, table):
        if table not in self._t24:
            import pyarrow.parquet as pq
            path = self.t24_dir / ("hourly_all_%s.parquet" % table)
            if not path.is_file():
                fail("%s is missing" % path)
            names = pq.read_schema(path).names
            have = [n for n in self.nodes if T24_COLUMN % n in names]
            self.absent[table] = [n for n in self.nodes if n not in have]
            df = pd.read_parquet(path, columns=["hour", "date"] + [T24_COLUMN % n for n in have]).sort_values("hour")
            hour = df["hour"].to_numpy()
            if len(df) != T24_HOURS or not (hour == np.arange(1, T24_HOURS + 1)).all():
                fail("%s: hours 1 to %d expected" % (path.name, T24_HOURS))
            labels = (str(df["date"].iloc[0]), str(df["date"].iloc[-1]))
            if labels != T24_LABELS:
                fail("%s: labels run from %s to %s" % ((path.name,) + labels))
            self._t24[table] = {n: df[T24_COLUMN % n].to_numpy(dtype=float) for n in have}
            self.files["TYNDP 2024 " + table] = path
            LOG("  %s: %d hours, nodes absent: %s" % (path.name, len(df), ", ".join(self.absent[table]) or "none"))
        return self._t24[table]

    def t26(self, kind):
        if kind not in self._t26:
            path = self.t26_dir / ("tyndp26_%s_hourly.parquet" % kind)
            if not path.is_file():
                fail("%s is missing" % path)
            h = pd.read_parquet(path, filters=[("kind", "==", "price"), ("node", "in", self.nodes)])
            h = h[(h["kind"] == "price") & h["node"].isin(self.nodes)]
            self._t26[kind] = {(n, int(y), str(ws).zfill(3)): g.sort_values("hour")["value"].to_numpy()
                               for (n, y, ws), g in h.groupby(["node", "year", "ws"])}
            own = pd.read_csv(self.t26_dir / ("ws_weights_%s.csv" % kind), dtype={"ws": str})
            own["ws"] = own["ws"].str.zfill(3)
            worst = 0.0
            for r in own.itertuples():
                hit = self.weights[(self.weights["year"] == r.year) & (self.weights["ws"] == r.ws)]
                if len(hit) != 1:
                    fail("%s %s WS%s: no central weight for this weather scenario" % (kind, r.year, r.ws))
                worst = max(worst, abs(float(hit["weight"].iloc[0]) - float(r.weight_solved)))
            kpi = pd.read_csv(self.t26_dir / ("kpi_check_%s.csv" % kind))
            if worst > WEIGHT_TOL or sorted(set(kpi["node"])) != self.nodes or kpi["gap"].abs().max() > KPI_TOL:
                fail("%s: weights solved %.4f from the central ones, or KPI reproduction off (%.4f EUR/MWh)"
                     % (kind.upper(), worst, kpi["gap"].abs().max()))
            LOG("  %s: weights solved within %.4f of the NT+ weights, KPI reproduced within %.4f EUR/MWh on the nine "
                "nodes" % (path.name, worst, kpi["gap"].abs().max()))
            for name in (path.name, "ws_weights_%s.csv" % kind, "kpi_check_%s.csv" % kind):
                self.files["TYNDP 2026 %s %s" % (kind.upper(), name)] = self.t26_dir / name
        return self._t26[kind]

    def has(self, source, node):
        kind, table = source
        if kind != "t24":
            return True
        self.t24(table)
        return node not in self.absent[table]

    def frame(self, source, node):
        """(anchor frame, source mean in EUR 2024) of one node on one table."""
        key = (source, node)
        if key not in self._frames:
            kind, ref = source
            if kind == "ntplus":
                self._frames[key] = self.central[(node, ref)]
            elif kind == "t24":
                v = self.t24(ref).get(node)
                if v is None:
                    fail("%s does not model %s" % (ref, node))
                if self.pad_dec31 and int(self.c.sel["j"].max()) >= len(v):
                    v = np.concatenate([v, v[-24:]])        # --t24-pad-dec31: 31 December on the hours of 30 December
                    if node == self.nodes[0]:
                        LOG("  %s: a day falls on 31 December, outside the table; it takes the hours of 30 December "
                            "(--t24-pad-dec31)" % ref)
                self._frames[key] = anchor_frame([(1.0, v * self.money24)], T24_CLOCK_SHIFT, self.c)
            else:
                series = self.t26(kind)
                wy = self.weights[self.weights["year"] == ref]
                if len(wy) != 3 or abs(wy["weight"].sum() - 1.0) > 1e-9:
                    fail("central weights of %d: not three weather scenarios summing to one" % ref)
                members = []
                for ws, wt in zip(wy["ws"], wy["weight"]):
                    v = series.get((node, ref, ws))
                    if v is None or len(v) != 8760:
                        fail("%s %s %d WS%s: series missing or not 8,760 hours" % (kind, node, ref, ws))
                    members.append((wt, v))
                self._frames[key] = anchor_frame(members, v6.CLOCK_SHIFT, self.c)
        return self._frames[key]


def tyndp_variant(case, c, src, central_rows, nt_rows):
    """Rows of a TYNDP variant, with the checks of build_int_cases.py."""
    plan = {}
    for node in src.nodes:
        tables = TYNDP_CASES[case]
        if not all(src.has(s, node) for s in tables.values()):
            fb = FALLBACK.get(case)
            if fb is None or not all(src.has(s, node) for s in TYNDP_CASES[fb].values()):
                fail("%s: %s is absent from a table and has no fallback" % (case, node))
            tables = TYNDP_CASES[fb]
        plan[node] = tables
    frames, means = {}, {}
    for node, tables in plan.items():
        for year, source in tables.items():
            frames[(node, year)], means[(node, year)] = src.frame(source, node)
    out_i, out_e = int_rows(c, frames, {zone: sorted(plan[node]) for zone, node in v6.INT_NODES.items()})

    zones = set(v6.INT_NODES)
    fb_zones = sorted(z for z, n in v6.INT_NODES.items() if plan[n] is not TYNDP_CASES[case])
    if fb_zones:
        if nt_rows is None:
            fail("%s: the rows of %s need the t24nt rows" % (case, ", ".join(fb_zones)))
        for mine, ref in ((out_i, nt_rows[0]), (out_e, nt_rows[1])):
            if [x for x in mine if v6.Lines.key(x)[0] in fb_zones] != [x for x in ref if v6.Lines.key(x)[0] in fb_zones]:
                fail("%s: the rows of %s are not those of t24nt" % (case, ", ".join(fb_zones)))
        LOG("  %s: absent from the tables of the case, rows of t24nt (checked)" % ", ".join(fb_zones))
    for mine, ref in ((out_i, central_rows[0]), (out_e, central_rows[1])):
        if [v6.Lines.key(x) for x in mine] != [v6.Lines.key(x) for x in ref]:
            fail("%s: keys or order differ from the central" % case)
        if any(x != y for x, y in zip(mine, ref)
               if v6.Lines.key(x)[0] not in zones or v6.Lines.key(x)[3] in v6.OBSERVED_YEARS):
            fail("%s: a row outside the nine neighbours or of 2024 and 2025 differs from the central" % case)
    worst, low = 0.0, np.inf
    for x, y in zip(out_i, out_e):
        z, _, _, yr = v6.Lines.key(x)
        if z in zones and yr not in v6.OBSERVED_YEARS:
            vi, ve = v6.Lines.values(x), v6.Lines.values(y)
            worst, low = max(worst, float((ve - vi).max())), min(low, float(vi.min()), float(ve.min()))
    if worst > 1e-9 or low < v6.FLOOR_USD - 1e-9:
        fail("%s: an export price above its import price (%.4f) or below the floor (%.3f)" % (case, worst, low))
    m_i, m_e = v6.table_means(out_i, c.sel_w), v6.table_means(out_e, c.sel_w)
    gap = 0.0
    for zone, node in v6.INT_NODES.items():
        for year in plan[node]:
            gap = max(gap, abs(m_i[(zone, year)] - means[(node, year)] * c.usd),
                      abs(m_e[(zone, year)] - means[(node, year)] * c.usd * (1 - v6.INT_LOSS)))
    if gap > v6.MEAN_TOL_EUR * c.usd:
        fail("%s: annual means %.4f USD/MWh away from the source means" % (case, gap))
    LOG("  checks: keys and rows of the central kept, export at most import, floor held, annual means within %.4f "
        "USD/MWh of the source on the table years" % gap)
    return out_i, out_e


def worldgas(case, central_payloads, trade_out):
    """build_sens_v6.py, second lot part 1: the central tables of --outdir scaled by the gas factors of the case."""
    import build_sens_v6 as sens
    label = VARIANTS[case][0]
    carbon = sens.carbon_content()
    years, _, _, lines = sens.carbon_paths(carbon)
    factors = sens.gas_border_factors(years, lines, sens.TTF_CASES[label])
    if tuple(sens.PRICE_V6) != CENTRAL or tuple(sens.LOTB_PRICE[label]) != VARIANTS[case][1:]:
        fail("build_sens_v6.py: file names of %s changed" % label)
    records = []
    with patched(sens, TRADE=trade_out):
        payloads = [sens.scaled_prices(name, out_name, factors, records, label, sens.BASIS["WorldGas prices"])[0]
                    for name, out_name in zip(sens.PRICE_V6, sens.LOTB_PRICE[label])]
    gap0, gap1 = sens.loss_gap(*central_payloads), sens.loss_gap(*payloads)
    if gap1 > gap0 * max(1.0, max(factors.values())) + 1.1 * 10 ** -v6.DECIMALS:
        fail("%s: the scaled export prices are not the import prices less the loss: gap %.4f USD/MWh" % (label, gap1))
    LOG("  border factor, TTF %.1f USD/MMBtu: %s" % (sens.TTF_CASES[label], ", ".join(
        "%d %.3f" % (y, factors[y]) for y in (2030, 2035, 2040, 2050) if y in factors)))
    return payloads


def kazprice(case, central_payloads):
    """tools/build_v63_projects.py, kaz_prices(): the central tables with every Kazakhstan price times the factor."""
    import build_v63_projects as projects
    label = VARIANTS[case][0]
    factor = projects.KAZ_CASES[label]
    rels = list(projects.PRICES.values())
    if [Path(r).name for r in rels] != list(CENTRAL) \
            or [Path(projects.price_file(r, label)).name for r in rels] != list(VARIANTS[case][1:]):
        fail("tools/build_v63_projects.py: file names of %s changed" % label)
    payloads = []
    try:
        for rel, payload in zip(rels, central_payloads):
            projects.S2.MEM[rel] = payload          # kaz_prices() reads its parent from this table first
            payloads.append(projects.kaz_prices(rel, factor))
    finally:
        for rel in rels:
            projects.S2.MEM.pop(rel, None)
    LOG("  Kazakhstan import and export prices times %g" % factor)
    return payloads


# ── Writing and comparing ───────────────────────────────────────────────────
def put(out, rel, payload):
    path = (out / rel).resolve()
    if out not in path.parents:
        fail("refused to write outside the output folder: %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    WRITTEN[rel] = payload
    return path


def parse_table(payload, name):
    text = payload.decode("utf-8-sig")
    lines = text.splitlines()
    if lines[0].split(",") != v6.HEADER:
        fail("%s: unexpected header" % name)
    keys, vals = [], {}
    for line in lines[1:]:
        if line:
            p = line.split(",")
            k = (p[0], p[1], p[2], int(p[3]))
            keys.append(k)
            vals[k] = np.array(p[4:], float)
    return keys, vals


def compare(rel, mine, ref_dir):
    """Rows of compare.csv for one written file against the file of the same name in ref_dir."""
    name = Path(rel).name
    ref = next((p for p in (ref_dir / "trade" / name, ref_dir / name) if p.is_file()), None)
    if ref is None:
        LOG("  %-45s no file of that name in %s" % (name, ref_dir))
        return []
    theirs = ref.read_bytes()
    ka, va = parse_table(mine, name)
    kb, vb = parse_table(theirs, ref.name)
    same_bytes, same_keys = mine == theirs, ka == kb
    rows, worst = [], 0.0
    for z in dict.fromkeys(k[0] for k in ka + kb):
        for label, lo, hi in BLOCKS:
            keys = [k for k in dict.fromkeys(ka + kb) if k[0] == z and lo <= k[3] <= hi]
            if not keys:
                continue
            both = [k for k in keys if k in va and k in vb]
            diffs = np.array([np.abs(va[k] - vb[k]) for k in both]).ravel() if both else np.zeros(0)
            gap = float(diffs.max()) if diffs.size else float("nan")
            worst = max(worst, gap) if diffs.size else worst
            rows.append({"file": rel, "reference": str(ref), "zext": z, "block": label, "rows": len(keys),
                         "rows_missing": len(keys) - len(both), "cells_differing": int((diffs > 0).sum()),
                         "max_abs_diff": gap, "bytes_identical": same_bytes, "keys_identical": same_keys})
    missing = sum(r["rows_missing"] for r in rows)
    LOG("  %-45s %s | keys %s | largest gap %.4f%s" % (
        name, "bytes identical" if same_bytes else "bytes differ", "identical" if same_keys else "DIFFER", worst,
        "" if not missing else " | %d keys on one side only" % missing))
    if not same_bytes:
        table = pd.DataFrame(rows).pivot_table(index="zext", columns="block", values="max_abs_diff", sort=False)
        LOG("\n".join("      " + x for x in table.round(4).to_string().splitlines()))
    return rows


def manifest(out, work, inputs):
    rows, seen = [], set()
    for role, path in inputs:
        path = Path(path)
        if path.is_file() and path not in seen:
            seen.add(path)
            rows.append({"role": "input, " + role, "file": str(path), "bytes": path.stat().st_size,
                         "md5": md5(path.read_bytes())})
    for rel, payload in WRITTEN.items():
        rows.append({"role": "output", "file": rel, "bytes": len(payload), "md5": md5(payload)})
    (work / "manifest.csv").write_bytes(pd.DataFrame(rows, columns=["role", "file", "bytes", "md5"])
                                        .to_csv(index=False, lineterminator="\n").encode("utf-8"))


def base_inputs(days):
    cache = v5.CACHE_DIR
    found = [("day set " + n, days.dir / n) for n in ("repr_days.csv", "pHours.csv")]
    found += [("builder " + Path(m.__file__).name, Path(m.__file__)) for m in (v6, v5, eu_price, eu_price_level)]
    found += [("script", HERE)]
    for code in sorted({c for _, c in v5.PRICED.values()} | set(v6.INT_NEW.values()) | {v6.INT_PROXY_CODE}):
        found += [("day-ahead cache " + code, p) for p in sorted(cache.glob("da_%s_*.parquet" % code))]
    found += [("level reference zone", p) for p in sorted(cache.glob("da_%s_lt_*.parquet" % eu_price_level.REFERENCE_ZONE))]
    found += [("v5 source " + p.name, p) for p in (v5.REF_IMPORT, v5.REF_EXPORT)]
    found += [("October cache " + n, OCTOBER / n) for n in OCTOBER_CACHES]
    found += [("config " + p.name, p) for p in (v5.DEFLATORS, v5.NETBACK_CFG)]
    found += [("TYNDP 2026 NT+", v6.HOURLY / "tyndp26_ntplus_hourly.parquet"), ("NT+ weights", v6.HOURLY / "ws_weights.csv")]
    return found


# ── Driver ──────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="Int border prices of the v6 family on a set of representative days")
    ap.add_argument("--days", required=True, type=Path, help="folder holding repr_days.csv and pHours.csv")
    ap.add_argument("--outdir", required=True, type=Path, help="output folder; the tables go to OUTDIR/trade")
    ap.add_argument("--compare-dir", type=Path, help="folder whose trade/ files (or own files) the outputs are compared to")
    ap.add_argument("--variants", default="", help="comma separated, or all: %s" % ", ".join(VARIANTS))
    ap.add_argument("--strict-gates", action="store_true", help="stop when gate G2bis of the price shape fails")
    ap.add_argument("--t24-dir", type=Path, default=T24_DIR, help="TYNDP 2024 hourly tables (hourly_all_*.parquet)")
    ap.add_argument("--t26-variants-dir", type=Path, default=T26_DIR, help="TYNDP 2026 LEV and HEV hourly tables")
    ap.add_argument("--t24-pad-dec31", action="store_true",
                    help="a day on 31 December takes the TYNDP 2024 hours of 30 December (t24 variants only); "
                         "without it the three t24 variants are not built for such a set")
    args = ap.parse_args(argv)

    out = args.outdir.resolve()
    if out == INPUT or INPUT in out.parents or out == EPM / "epm":
        print("ERROR: the output folder sits in %s, the protected input folder" % INPUT)
        return 1
    names = list(VARIANTS) if args.variants.strip().lower() == "all" else \
        [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in names if v not in VARIANTS]
    if unknown:
        print("ERROR: unknown variants %s; known: %s" % (unknown, ", ".join(VARIANTS)))
        return 1
    # Files of an earlier run of this script in the same folder are removed first, so that the folder never holds a
    # variant built on other days than the central tables next to it. Only the names this script writes are touched.
    work = out / "prices_for_days"
    own = [out / "trade" / n for n in CENTRAL + tuple(f for v in VARIANTS.values() for f in v[1:])]
    removed = [p.name for p in own if p.is_file()]
    for p in own:
        if p.is_file():
            p.unlink()
    if work.is_dir():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    code, failed, inputs, rows, t0 = 0, [], [], [], time.perf_counter()
    LOG("prices_for_days.py: Int border prices of the v6 family on a set of representative days")
    LOG("  python %s | numpy %s | pandas %s | %s" % (sys.version.split()[0], np.__version__, pd.__version__,
                                                    dt.datetime.now().strftime("%Y-%m-%d %H:%M")))
    LOG("  days %s\n  output %s" % (args.days.resolve(), out))
    if removed:
        LOG("  removed the files of an earlier run in %s: %s" % (out / "trade", ", ".join(removed)))
    try:
        LOG("\nDay set")
        days = read_days(args.days.resolve(), work / "inputs" / "days")
        order = key_order(days)
        inputs = base_inputs(days)

        LOG("\nBlocks A and E: v5 tables on the days (build_trade_prices_robg.py)")
        v5dir = v5_tables(days, order, work, args.strict_gates)

        LOG("\nBlocks B, C and D: edit 1 of build_robg_v6.py")
        c = border_context(days, v5dir)
        out_i, out_e, anchors, trace_df = central_tables(c)
        central = (c.src_i.encode(out_i), c.src_e.encode(out_e))
        if order.standard:
            oracle = edit1_oracle(days, v5dir, work)
            same = all(oracle[n] == p for n, p in zip(CENTRAL, central))
            LOG("  check: edit1_border_prices() on the same days returns the same bytes: %s"
                % ("PASS" if same else "FAIL"))
            if not same:
                fail("the Int glue of this script differs from edit1_border_prices()")
        else:
            LOG("  note: other day labels than the installed ones, edit1_border_prices() cannot run as an oracle")
        for name, payload in zip(CENTRAL, central):
            put(out, "trade/" + name, payload)
            LOG("  trade/%s: %d rows, %d bytes, md5 %s" % (name, len(out_i), len(payload), md5(payload)))
        put(out, "prices_for_days/tyndp_anchors.csv", trace_df.round(4).to_csv(index=False, lineterminator="\n")
            .encode("utf-8"))
        means = [{"file": CENTRAL[0], "zext": z, "year": y, "mean_usd": m} for (z, y), m in
                 v6.table_means(out_i, c.sel_w).items()]
        LOG("  %.0f s" % (time.perf_counter() - t0))

        if names:
            central_rows = (out_i, out_e)
            mean_trace = trace_df.set_index(["node", "year"])["mean_capped_eur"]
            src = Sources(c, {k: (f, float(mean_trace.loc[k])) for k, f in anchors.items()},
                          args.t24_dir.resolve(), args.t26_variants_dir.resolve(), args.t24_pad_dec31)
            nt_rows = None
            todo = [v for v in VARIANTS if v in names]
            if any(v in todo for v in FALLBACK) and "t24nt" not in todo:
                todo.insert(0, "t24nt")             # its rows are the check of Moldova and Ukraine in t24de, t24ga
            for case in todo:
                label, f_imp, f_exp = VARIANTS[case]
                LOG("\nVariant %s (%s)" % (case, label))
                try:
                    if case in TYNDP_CASES:
                        rows_i, rows_e = tyndp_variant(case, c, src, central_rows, nt_rows)
                        if case == "t24nt":
                            nt_rows = (rows_i, rows_e)
                        payloads = (c.src_i.encode(rows_i), c.src_e.encode(rows_e))
                    elif case.startswith("worldgas"):
                        payloads = worldgas(case, central, out / "trade")
                    else:
                        payloads = kazprice(case, central)
                except (SystemExit, Exception) as exc:     # one variant down does not stop the others
                    LOG("  NOT BUILT: %s%s" % ("" if isinstance(exc, SystemExit) else type(exc).__name__ + ": ", exc))
                    failed.append(case)
                    continue
                if case in names:
                    for name, payload in zip((f_imp, f_exp), payloads):
                        put(out, "trade/" + name, payload)
                        LOG("  trade/%s: %d bytes, md5 %s" % (name, len(payload), md5(payload)))
                    lines = payloads[0].decode("utf-8-sig").splitlines()[1:]
                    means += [{"file": f_imp, "zext": z, "year": y, "mean_usd": m} for (z, y), m in
                              v6.table_means([x for x in lines if x], c.sel_w).items()]
            inputs += [(k, p) for k, p in src.files.items()]
            if any(v.startswith("worldgas") for v in names):
                import build_sens_v6 as sens
                inputs += [("builder build_sens_v6.py", Path(sens.__file__))]
                inputs += [("fuel " + n, sens.SUPPLY / n) for n in (sens.FUEL_LINES, sens.FUEL_V5_SUM, sens.FUEL_V5_COM)]
            if any(v.startswith("kazprice") for v in names):
                import build_v63_projects as projects
                inputs += [("builder build_v63_projects.py", Path(projects.__file__))]
        wide = pd.DataFrame(means).pivot_table(index=["file", "zext"], columns="year", values="mean_usd", sort=False)
        put(out, "prices_for_days/table_means_usd.csv",
            wide.round(3).reset_index().to_csv(index=False, lineterminator="\n").encode("utf-8"))

        if args.compare_dir:
            ref_dir = args.compare_dir.resolve()
            LOG("\nComparison with %s (largest absolute gap, USD/MWh)" % ref_dir)
            for rel in [r for r in WRITTEN if r.startswith("trade/")]:
                rows += compare(rel, WRITTEN[rel], ref_dir)
            for name in V5_NAMES:
                rows += compare("prices_for_days/v5/" + name, (v5dir / name).read_bytes(), ref_dir)
            put(out, "prices_for_days/compare.csv", pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
                .encode("utf-8"))
        if failed:
            code = 2
            LOG("\nVariants not built: %s" % ", ".join(failed))
        LOG("\nDone in %.0f s: %d files under %s" % (time.perf_counter() - t0, len(WRITTEN), out))
    except SystemExit as exc:
        code = 1
        LOG(str(exc))
    finally:
        try:
            manifest(out, work, inputs)
        except Exception as exc:                # the log is still written
            LOG("manifest not written: %s" % exc)
        (work / "prices_for_days.log").write_text("\n".join(LOG.lines) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
