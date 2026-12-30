import unittest
from fractions import Fraction

from gft_lab import (
    GSM8K_GAIN, MATH_GAIN, baseline_ceiling, best_of_k_all_positive,
    error_cut, forward_pass_floor, grid_cells, range_stats,
    ranges_disjoint, sign_test_all_positive, size_ratios, width_interval,
)


class TestGftLab(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(grid_cells(), {"total": 9, "gsm8k": 3, "math": 6})

    def test_gsm8k_range(self):
        s = range_stats(GSM8K_GAIN)
        self.assertEqual(s["width"], Fraction(14, 5))
        self.assertEqual(s["ratio"], Fraction(9, 2))

    def test_math_range(self):
        s = range_stats(MATH_GAIN)
        self.assertEqual(s["width"], Fraction(26))
        self.assertEqual(s["ratio"], Fraction(33, 7))

    def test_ranges_disjoint(self):
        d = ranges_disjoint()
        self.assertEqual(d["gap_points"], Fraction(17, 5))
        self.assertEqual(d["min_math_over_max_gsm8k"], Fraction(35, 18))

    def test_baseline_ceilings(self):
        self.assertEqual(baseline_ceiling(Fraction(33)), Fraction(67))
        self.assertEqual(baseline_ceiling(Fraction(36, 10)), Fraction(482, 5))

    def test_error_cut(self):
        self.assertEqual(error_cut(Fraction(40), Fraction(33)), Fraction(11, 20))
        self.assertEqual(error_cut(Fraction(90), Fraction(8, 10)), Fraction(2, 25))

    def test_sign_test_and_selection(self):
        self.assertEqual(sign_test_all_positive(9), Fraction(1, 512))
        self.assertEqual(best_of_k_all_positive(9, 1), Fraction(1, 512))
        self.assertGreater(best_of_k_all_positive(9, 100), Fraction(17, 100))

    def test_size_ratios(self):
        r = size_ratios()
        self.assertEqual(r["mid_over_small"], Fraction(17, 6))
        self.assertEqual(r["large_over_small"], Fraction(20, 3))

    def test_rounding_widths(self):
        self.assertEqual(width_interval(GSM8K_GAIN, 1),
                         (Fraction(27, 10), Fraction(29, 10)))
        self.assertEqual(width_interval(MATH_GAIN, 0),
                         (Fraction(25), Fraction(27)))

    def test_pass_floor(self):
        f = forward_pass_floor()
        self.assertEqual(f["gft_replay_forwards"], 2 * f["sft_forwards"])


if __name__ == "__main__":
    unittest.main()
