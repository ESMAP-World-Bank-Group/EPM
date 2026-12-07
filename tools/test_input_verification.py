"""Regression tests for EPM input verification. Run with GAMS on PATH."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import gams.transfer as gt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "epm"))
from input_verification import _check_hours


class TestRepresentativeHours(unittest.TestCase):
    def check_hours(self, weights):
        container = gt.Container()
        container.addParameter("pHours", ["q", "d", "t"], records=weights)
        _check_hours(SimpleNamespace(printLog=lambda message: None), container)

    def test_accepts_rounded_fractional_week_weights(self):
        # One week for each season, representing 151 and 214 days respectively.
        weights = [
            (season, "d1", f"t{hour:03d}", round(days / 7, 9))
            for season, days in (("Q1", 151), ("Q2", 214))
            for hour in range(1, 169)
        ]
        self.check_hours(weights)

    def test_rejects_a_year_outside_rounding_tolerance(self):
        with self.assertRaisesRegex(ValueError, "sum of pHours"):
            self.check_hours([("Q1", "d1", "t001", 8759.999995)])

    def test_rejects_nonpositive_weights_even_with_a_complete_year(self):
        for invalid_weight in (0.0, -1.0):
            with self.subTest(weight=invalid_weight), self.assertRaises(ValueError):
                self.check_hours([
                    ("Q1", "d1", "t001", 8760.0 - invalid_weight),
                    ("Q1", "d1", "t002", invalid_weight),
                ])


if __name__ == "__main__":
    unittest.main()
