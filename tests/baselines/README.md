# `data_test` model regression

The GAMS workflow checks the bundled `data_test` case in RMIP mode using GAMS
53.5.1. It uses IPOPT to calibrate demand and the HiGHS interior-point solver
for the RMIP. Both solvers are available under a GAMS Personal license. The
workflow also runs the standard CONOPT and CPLEX case.

On external pull requests, GitHub Actions runs the regression checker's GDX
fixture tests. The licensed model solves run on pushes to `main` and on pull
requests from branches in the same repository, which can access `GAMS_LICENSE`.

From the repository root, with `gams` on `PATH` and a Python installation with
`gams.transfer` (such as GMSPython), run:

```sh
python tools/check_model_regression.py --solve /tmp/epm-regression \
  --baseline tests/baselines/data_test_rmip.json
```

Choose a new run directory for each solve. The GDX and CSV outputs remain there
for inspection. Pass `--license /path/to/gamslice.txt` to select a local license
file explicitly. Use `--result /path/to/epmresults.gdx` in place of `--solve`
to check an existing result.

The checker requires optimal model status and compares:

| Metric | GDX source and units |
| --- | --- |
| System cost | `pNetPresentCostSystem` objective NPV in million USD |
| Generation | `pEnergyPlant` summed across zones and plants for each model year, in GWh |
| CO₂ emissions | `pEmissionsZone` summed across zones for each model year, in MtCO₂ |

Modeled years are checked individually. The allowable difference is 0.1% of
the baseline value, with an absolute floor of `1e-6` in each metric's units.
The baseline records the reference model commit and solver versions.

For an intentional model or input change, review the reported differences and
rerun with `--snapshot` in place of `--baseline`. After verifying the values,
update the `metrics` and reference metadata in `data_test_rmip.json` together.
