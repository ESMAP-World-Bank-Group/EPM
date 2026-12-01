# Greater Malé representative days and weeks: the tool

This tool builds the EPM time inputs for `epm/input/data_MDV` from the hourly island loads and the hourly
VRE profiles:

- **10 representative days** (2 seasons × 5 days): `pHours.csv`, `load/pDemandProfile.csv`,
  `supply/pVREProfile.csv`, as in `data_MDV`. See [../REPDAYS.md](../REPDAYS.md).
- **2 representative weeks per season** (28 days), as in `data_MDV_28days`. See [../REPWEEKS.md](../REPWEEKS.md).

It uses the same Poncelet method as the generic EPM tool in `pre-analysis/representative_days/`, adapted to
the Maldives: two monsoon seasons, five island zones, special days, one solve per season, and a 2-week option.

## What you need

- Python with `pandas`, `numpy`, `openpyxl` and the GAMS Python API (`gams.transfer`). GAMS's own Python
  (`<GAMS>/GMSPython/python.exe`) has all of them.
- GAMS with a CPLEX licence, for step 2. The tool finds `gams` through the `GAMS_EXE` environment variable,
  then the PATH, then `C:\GAMS\52\gams.exe`.
- `matplotlib` only for the plots.

## Inputs

| Input | Where | Notes |
|---|---|---|
| Island load, 8760 hours, kW | `pre-analysis/maldives_vre/data/Load Islands 8760 series_ based on 2019 Data.csv` | Read directly from the repo. Hour 1 = 00:00–01:00 local time. Each zone is divided by its own annual peak, so only the shape matters. |
| VRE, 8760 hours | `tool/inputs/vre_hourly_2019_windLT.csv` | 2019 hours, wind scaled to the 2015–2023 mean (`prepare_vre.py`). Scaling factors in `vre_hourly_2019_windLT_scaling.csv`. |
| Zone names | `epm/input/data_MDV/zcmap.csv` | Used to check the zone names before writing the EPM files. |

To use a new load file, replace the CSV in `pre-analysis/maldives_vre/data/` (same columns) and rerun.
Column names are set in `config.py` (`LOAD_COLUMNS`; older names in `LOAD_COLUMN_ALIASES`).

## Run

From this folder, with GAMS's Python (or any Python with the packages above):

```bash
python run_all.py          # steps 1-3: the 10 days, about 70 minutes (step 2 solves one MILP per season)
python test_mdv.py         # checks every value of the EPM files against the raw inputs
python make_repweeks.py 2  # 2 weeks per season, about 20 seconds (needs step 1 and the 10 days from step 3)
python plot_summary.py     # plots of the 10 days (needs matplotlib)
python plot_compare.py     # 10 days vs 1 week vs 2 weeks (needs make_repweeks.py 1 and 2)
```

Results go to `outputs/` (10 days) and `outputs_week<N>/` (weeks). They are not committed. Copy the three
EPM files from `outputs/4_epm_inputs/` or `outputs_week2/` into the data folder.

Other scripts:

- `prepare_vre.py`: rebuilds the VRE input from the 2015–2023 hourly profiles made by
  `pre-analysis/maldives_vre/scripts/build_profiles.py`. Only needed when the weather data change.
- `compare_setups.py`: compares alternative settings, each in its own folder under `outputs_setups/`.
- `repro_check.py`: runs the workflow twice and checks that the days are the same.

## Steps

| Step | Script | Output |
|---|---|---|
| 1 | `step1_prepare_input.py` | `outputs/1_prepare/`: the paired hourly series, the special days, the load summary |
| 2 | `step2_run_poncelet.py` | `outputs/2_poncelet/Q1`, `Q2`: the Poncelet input, the GAMS results, `solve_summary.csv` |
| 3 | `step3_build_epm_inputs.py` | `outputs/3_repdays/` (days, energy checks, validation workbook) and `outputs/4_epm_inputs/` (EPM files) |

## Settings (`config.py`)

| Setting | Value |
|---|---|
| Seasons | Q1 dry, Dec–Apr (151 days); Q2 wet, May–Nov (214 days), as in `data_MDV/pHours.csv` |
| Special days per season (weight 1) | highest hourly system load, lowest daily Malé onshore wind |
| Poncelet days per season | 3 |
| Series in the MILP | system load, Malé PV, Malé onshore wind, Malé 2-axis PV, and the load–PV, load–wind and PV–wind correlations |
| Bins | 30 |
| Solver limit | CPLEX deterministic limit of 2,500,000 ticks per season, 12 threads, 1% gap |
| EPM techs | PV, FPV and RPV use the fixed-PV profile; OnshoreWind and OffshoreWind have their own |
| Weeks (`make_repweeks.py`) | blocks of 168 hours from 00:00, inside one season; every candidate pair is scored with the Poncelet objective, so the choice is exact |

## Notes on the method

- **No blank days.** The Poncelet model (`gams/OptimizationModel_MDV.gms`, the Albania model unchanged)
  treats a missing day as zeros. Each season therefore gets its own set of candidate days, with the special
  days removed and the remaining days renumbered (`candidates.csv` maps them back).
- **A limit in ticks, not seconds.** A wall-clock limit gave different days for the same inputs. The
  deterministic tick limit with a fixed thread count makes the result repeatable. Step 2 stops with an error
  if the wall-clock safety limit ended a solve.
- **2-axis PV in the selection.** With fixed PV only, the days missed tracking-PV energy by about 5% a year.
  Adding 2-axis PV brought both tracker types within 1.5%.
- **Weights add up to exactly 8760 hours.** EPM checks this with `==`, so the week weights are rounded to
  1/1024 hour with the remainder on the last hour of each week.

## Checks

- Step 3 stops before writing the EPM files if a season does not get its Poncelet days, a weight is 0, the
  season weights differ from the days in the season, the year is not 365 days, or a zone is not in `zcmap.csv`.
- `test_mdv.py` reads the raw files again and checks every value in `pDemandProfile` and `pVREProfile`, the
  headers and the weights.
