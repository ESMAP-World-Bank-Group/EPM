"""Tests for the EPM result checker using a small GDX fixture."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gams.transfer as gt


CHECKER = Path(__file__).with_name("check_model_regression.py")
EXPECTED = {
    "system_cost_musd": 12.5,
    "generation_gwh_2030": 21.0,
    "generation_gwh_2040": 26.0,
    "emissions_mtco2_2030": 0.5,
    "emissions_mtco2_2040": 0.0,
}


class TestModelRegression(unittest.TestCase):
    def setUp(self):
        temporary_dir = TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.folder = Path(temporary_dir.name)
        self.result = self.folder / "epmresults.gdx"
        self.baseline = self.folder / "baseline.json"

    def write_result(self, status=1):
        data = gt.Container()
        data.addParameter("pSolverParameters", ["*"], records=[("modeltype Status", status)])
        data.addParameter("pNetPresentCostSystem", ["*"], records=[("NPV of system cost: $m", 12.5)])
        data.addParameter("pWeightYear", ["y"], records=[("2030", 1), ("2040", 10)])
        data.addParameter("pEnergyPlant", ["z", "g", "y"], records=[
            ("A", "Gas", "2030", 15), ("B", "Hydro", "2030", 6), ("B", "Hydro", "2040", 26),
        ])
        data.addParameter("pEmissionsZone", ["z", "y"], records=[("A", "2030", 0.5)])
        data.write(self.result)

    def run_checker(self, *args):
        return subprocess.run(
            [sys.executable, str(CHECKER), "--result", str(self.result), *args],
            capture_output=True,
            text=True,
        )

    def write_baseline(self, metrics):
        self.baseline.write_text(json.dumps({"relative_tolerance": 0.001, "metrics": metrics}))

    def test_extracts_objective_and_annual_metrics_in_report_units(self):
        self.write_result()
        result = self.run_checker("--snapshot")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), EXPECTED)

    def test_accepts_small_variation(self):
        self.write_result()
        self.write_baseline({**EXPECTED, "system_cost_musd": 12.51})

        result = self.run_checker("--baseline", str(self.baseline))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_reports_each_regression_including_emissions_dropping_to_zero(self):
        self.write_result()
        self.write_baseline({**EXPECTED, "generation_gwh_2040": 25.0, "emissions_mtco2_2040": 0.01})

        result = self.run_checker("--baseline", str(self.baseline))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("generation_gwh_2040", result.stdout)
        self.assertIn("emissions_mtco2_2040", result.stdout)

    def test_rejects_a_nonoptimal_solve(self):
        self.write_result(status=8)
        result = self.run_checker("--snapshot")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("optimal", result.stderr)

    def test_rejects_a_baseline_missing_an_annual_metric(self):
        self.write_result()
        baseline = EXPECTED.copy()
        del baseline["generation_gwh_2040"]
        self.write_baseline(baseline)

        result = self.run_checker("--baseline", str(self.baseline))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("generation_gwh_2040: missing from baseline", result.stdout)


if __name__ == "__main__":
    unittest.main()
