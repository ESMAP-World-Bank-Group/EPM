"""Exercise the offline diagnostics CLI with the bundled EPM inputs."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

EPM_DIR = Path(__file__).resolve().parents[1] / "epm"


class TestDiagnosticPaths(unittest.TestCase):
    def run_diagnostics(self, *args):
        with TemporaryDirectory() as working_dir:
            return subprocess.run(
                [sys.executable, str(EPM_DIR / "input_diagnostic.py"), "--show-loaded", *args],
                cwd=working_dir,
                capture_output=True,
                text=True,
            )

    def test_loads_dataset_and_shared_resources_from_another_working_directory(self):
        result = self.run_diagnostics("--folder", "data_test")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("pHours: loaded", result.stdout)
        self.assertIn("pTechFuel: loaded", result.stdout)
        self.assertIn("pFuelCarbonContent: loaded", result.stdout)

    def test_loads_explicit_dataset_paths(self):
        for folder in ("input/data_test", str(EPM_DIR / "input" / "data_test")):
            with self.subTest(folder=folder):
                result = self.run_diagnostics("--folder", folder)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_reports_missing_dataset_under_the_requested_root(self):
        with TemporaryDirectory(prefix="epm inputs ") as input_root:
            result = self.run_diagnostics("--root-input", input_root, "--folder", "missing")

        hours_path = Path(input_root).resolve() / "missing" / "pHours.csv"
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"pHours: missing file {hours_path}", result.stdout)
        self.assertIn("pTechFuel: loaded", result.stdout)


if __name__ == "__main__":
    unittest.main()
