"""Staging and scenario columns of the v6.6 runs on the new representative days (step 3a).

    python build_columns_v66d.py --tags d0 d1 d2 [--cases Base BSSC GECO Onland2R] [--build]

--build first runs, for each tag, the three builders on Data/repdays_v66/sets/<tag>:
  demand_for_days.py (one zone and two zone Romania), vre_for_days.py, prices_for_days.py --variants all.
Then it assembles one staging root, Data/repdays_v66/staging/deploy, with the layout of epm/input/data_blacksea, every
day file renamed <name of the v6.6 file>_<tag>.csv:
  pHours_<tag>.csv
  load/pDemandProfile_v65_amhourly_<tag>.csv, load/pDemandProfile_v65_amhourly_2z_<tag>.csv
  supply/pVREProfile_v66_<tag>.csv, supply/pAvailabilityCustom_v66_<tag>.csv
  trade/<each border price file>_<tag>.csv (the central pair and the variants of the sensitivities)
and scenarios_v66d.csv: one column Int_<case>_v66<tag> per case and tag, equal to the column Int_<case>_v66 of
scenarios_v66.csv with the six day rows swapped (pHours added as a row). The columns follow scenarios_v66.csv as it is
at the build, so after the freeze the script is run again. Every file a column names must exist in data_blacksea or
in the staging root (checked). Nothing is written in the repository or in epm/input, except by --install (after review):
it copies the staging root into data_blacksea, new files only, and stops before copying if any file already exists.
--with-reference adds Int_<case>_v66ref, the same cases on the current days, so one batch compares old and new days.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
EPM = HERE.parents[3]
BS = EPM.parent
DATA = EPM / "epm" / "input" / "data_blacksea"
SETS = BS / "Data" / "repdays_v66" / "sets"
STAGING = BS / "Data" / "repdays_v66" / "staging"
DEPLOY = STAGING / "deploy"
PY = [sys.executable, "-B", "-X", "utf8"]
SWAP_ROWS = ["pHours", "pDemandProfile", "pVREProfile", "pAvailability", "pTradePrice", "pTradePriceExport"]


def fail(msg):
    sys.exit("build_columns_v66d: " + msg)


def run(cmd):
    print(">", " ".join(str(c) for c in cmd[3:]))
    r = subprocess.run([str(c) for c in cmd], cwd=str(EPM))
    if r.returncode not in (0,):
        fail("command failed (exit %d)" % r.returncode)


def build_tag(tag):
    days = SETS / tag
    out = STAGING / tag
    # prices first: that script clears its own earlier outputs in the folder before writing
    run(PY + [HERE.parent / "prices_for_days.py", "--days", days, "--outdir", out, "--variants", "all", "--t24-pad-dec31"])
    run(PY + [HERE.parent / "demand_for_days.py", "--days", days, "--out", out / "load" / ("pDemandProfile_v66%s.csv" % tag)])
    run(PY + [HERE.parent / "demand_for_days.py", "--days", days, "--two-zone-romania",
              "--out", out / "load" / ("pDemandProfile_v66%s_2z.csv" % tag)])
    run(PY + [HERE.parent / "vre_for_days.py", "--days", days, "--tag", tag, "--outdir", out])


def assemble(tags, cases, with_reference=False):
    if DEPLOY.exists():
        shutil.rmtree(DEPLOY)
    for sub in ("load", "supply", "trade"):
        (DEPLOY / sub).mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(DATA / "scenarios_v66.csv", encoding="utf-8-sig").set_index("paramNames")
    copies = []
    for tag in tags:
        st = STAGING / tag
        pairs = [(st / ("pHours_v66%s.csv" % tag), DEPLOY / ("pHours_%s.csv" % tag)),
                 (st / "load" / ("pDemandProfile_v66%s.csv" % tag), DEPLOY / "load" / ("pDemandProfile_v65_amhourly_%s.csv" % tag)),
                 (st / "load" / ("pDemandProfile_v66%s_2z.csv" % tag), DEPLOY / "load" / ("pDemandProfile_v65_amhourly_2z_%s.csv" % tag)),
                 (st / "supply" / ("pVREProfile_v66%s.csv" % tag), DEPLOY / "supply" / ("pVREProfile_v66_%s.csv" % tag)),
                 (st / "supply" / ("pAvailabilityCustom_v66%s.csv" % tag), DEPLOY / "supply" / ("pAvailabilityCustom_v66_%s.csv" % tag))]
        for p in sorted((st / "trade").glob("pTradePrice*.csv")):
            pairs.append((p, DEPLOY / "trade" / ("%s_%s.csv" % (p.stem, tag))))
        for a, b in pairs:
            if not a.exists():
                fail("missing %s (run with --build)" % a)
            shutil.copy2(a, b)
            copies.append((a, b))
    cols = {}
    if with_reference:
        # the same cases on the current days, unchanged, so that one batch holds old and new days on the same inputs
        for case in cases:
            col = src["Int_%s_v66" % case].copy()
            col["pHours"] = "pHours.csv"
            cols["Int_%s_v66ref" % case] = col
    for tag in tags:
        for case in cases:
            base = "Int_%s_v66" % case
            if base not in src.columns:
                fail("%s not in scenarios_v66.csv" % base)
            col = src[base].copy()
            col["pHours"] = "pHours_%s.csv" % tag
            col["pDemandProfile"] = "load/%s_%s.csv" % (Path(col["pDemandProfile"]).stem, tag)
            col["pVREProfile"] = "supply/%s_%s.csv" % (Path(col["pVREProfile"]).stem, tag)
            col["pAvailability"] = "supply/%s_%s.csv" % (Path(col["pAvailability"]).stem, tag)
            col["pTradePrice"] = "trade/%s_%s.csv" % (Path(col["pTradePrice"]).stem, tag)
            col["pTradePriceExport"] = "trade/%s_%s.csv" % (Path(col["pTradePriceExport"]).stem, tag)
            cols["Int_%s_v66%s" % (case, tag)] = col
    sc = pd.DataFrame(cols)
    sc.index.name = "paramNames"
    order = [r for r in src.index] + (["pHours"] if "pHours" not in src.index else [])
    sc = sc.loc[order]
    # every file named by a column exists in the data folder or in the staging root
    missing = []
    for c in sc.columns:
        for r, v in sc[c].items():
            if isinstance(v, str) and v.endswith(".csv") and not (DATA / v).exists() and not (DEPLOY / v).exists():
                missing.append((c, r, v))
    if missing:
        fail("files named by the columns not found: %s" % missing[:10])
    sc.to_csv(DEPLOY / "scenarios_v66d.csv", encoding="utf-8")
    print("staging root:", DEPLOY)
    print("%d files, %d columns: %s" % (len(copies), len(sc.columns), ", ".join(sc.columns)))


def install():
    """Copy the staging root into data_blacksea: new files only, stops before writing if any file already exists."""
    files = [p for p in DEPLOY.rglob("*.csv")]
    clash = [p.relative_to(DEPLOY) for p in files if (DATA / p.relative_to(DEPLOY)).exists()]
    if clash:
        fail("these files already exist in data_blacksea, nothing copied: %s" % clash[:10])
    for p in files:
        dst = DATA / p.relative_to(DEPLOY)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    print("%d files copied into %s" % (len(files), DATA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=[])
    ap.add_argument("--cases", nargs="+", default=["Base", "BSSC", "GECO", "Onland2R"])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--with-reference", action="store_true", help="add Int_<case>_v66ref, the cases on the current days")
    ap.add_argument("--install", action="store_true", help="copy the staging root into data_blacksea (new files only)")
    a = ap.parse_args()
    if a.install:
        install()
        return
    if not a.tags:
        fail("--tags is needed to build or assemble")
    if a.build:
        for t in a.tags:
            build_tag(t)
    assemble(a.tags, a.cases, a.with_reference)


if __name__ == "__main__":
    main()
