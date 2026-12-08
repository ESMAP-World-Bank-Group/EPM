"""Snapshot or check key EPM metrics from an optimal solve's result GDX."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import gams.transfer as gt


SYMBOLS = [
    "pSolverParameters", "pNetPresentCostSystem", "pWeightYear", "pEnergyPlant", "pEmissionsZone",
]
ABSOLUTE_TOLERANCE = 1e-6


def parameter_rows(results, name):
    records = results[name].records
    return () if records is None else records.itertuples(index=False, name=None)


def annual_totals(results, symbol, years, metric):
    # GDX parameters are sparse, so an absent year is zero for these flows.
    values = {year: [] for year in years}
    for *_, year, value in parameter_rows(results, symbol):
        if year not in values or not math.isfinite(value):
            raise ValueError(f"Invalid {symbol} record for year {year}: {value}")
        values[year].append(value)
    return {f"{metric}_{year}": math.fsum(records) for year, records in values.items()}


def read_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Result GDX file not found: {path}")
    results = gt.Container()
    results.read(str(path), symbols=SYMBOLS)

    status = dict(parameter_rows(results, "pSolverParameters")).get("modeltype Status")
    if status != 1:
        raise ValueError(f"An optimal solve is required (model status {status})")
    cost = dict(parameter_rows(results, "pNetPresentCostSystem")).get("NPV of system cost: $m")
    if cost is None or not math.isfinite(cost):
        raise ValueError("Missing or invalid system cost NPV")
    years = [year for year, _ in parameter_rows(results, "pWeightYear")]
    if not years:
        raise ValueError("No model years found in pWeightYear")

    return {
        "system_cost_musd": cost,
        **annual_totals(results, "pEnergyPlant", years, "generation_gwh"),
        **annual_totals(results, "pEmissionsZone", years, "emissions_mtco2"),
    }


def compare_metrics(actual, baseline):
    expected = baseline["metrics"]
    relative_tolerance = baseline["relative_tolerance"]
    if not 0 <= relative_tolerance < 1:
        raise ValueError("Relative tolerance must be between zero and one")

    failed = False
    for metric in sorted(actual.keys() | expected.keys()):
        if metric not in actual or metric not in expected:
            missing_from = "result" if metric not in actual else "baseline"
            print(f"FAIL {metric}: missing from {missing_from}")
            failed = True
            continue
        reference = expected[metric]
        delta = actual[metric] - reference
        tolerance = max(ABSOLUTE_TOLERANCE, abs(reference) * relative_tolerance)
        within_tolerance = math.isfinite(reference) and abs(delta) <= tolerance
        print(
            f"{'OK' if within_tolerance else 'FAIL'} {metric}: "
            f"actual {actual[metric]:.10g}, expected {reference:.10g}, "
            f"difference {delta:+.6g}, tolerance {tolerance:.6g}"
        )
        failed |= not within_tolerance
    return 1 if failed else 0


def solve_data_test(run_dir, license_path):
    """Run the reference case with solvers available under a GAMS Personal license."""
    model_dir = Path(__file__).resolve().parents[1] / "epm"
    run_dir = run_dir.resolve()
    run_dir.mkdir()
    demand_include = run_dir / "demand_ipopt.inc"
    demand_include.write_text(
        f'option nlp=ipopt;\n$include "{model_dir.as_posix()}/generate_demand.gms"\n', encoding="utf-8"
    )
    (run_dir / "highs.opt").write_text("solver = ipm\n", encoding="utf-8")

    command = [
        "gams", str(model_dir / "main.gms"),
        "--MODELTYPE=RMIP", "--SOLVEMODE=2", "--REPORTSHORT=0", "rmip=highs", "lo=3",
        f"--FOLDER_INPUT={model_dir / 'input' / 'data_test'}",
        f"--BASE_FILE={model_dir / 'base.gms'}",
        f"--READER_FILE={model_dir / 'input_readers.gms'}",
        f"--REPORT_FILE={model_dir / 'generate_report.gms'}",
        f"--HYDROGEN_FILE={model_dir / 'hydrogen_module.gms'}",
        f"--DEMAND_FILE={demand_include.name}",
    ]
    if license_path:
        command.append(f"license={license_path.resolve()}")
    subprocess.run(command, cwd=run_dir, check=True, stdout=sys.stderr)
    return run_dir / "epmresults.gdx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--result", type=Path, help="Path to an existing epmresults.gdx")
    source.add_argument("--solve", type=Path, metavar="RUN_DIR", help="Solve data_test in a new directory")
    parser.add_argument("--license", type=Path, help="Optional GAMS license file for --solve")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", type=Path, help="Compare against a baseline JSON file")
    mode.add_argument("--snapshot", action="store_true", help="Print the extracted metrics as JSON")
    args = parser.parse_args()
    if args.license and not args.solve:
        parser.error("--license requires --solve")

    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        result = solve_data_test(args.solve, args.license) if args.solve else args.result
        metrics = read_metrics(result)
        if args.snapshot:
            print(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False))
            return 0
        return compare_metrics(metrics, baseline)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Model regression check failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
