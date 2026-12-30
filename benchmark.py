"""Print the audit tables for gft-lab (exact Fractions, stdlib only)."""
from fractions import Fraction

from gft_lab import (
    GSM8K_GAIN, MATH_GAIN, baseline_ceiling, best_of_k_all_positive,
    error_cut, forward_pass_floor, grid_cells, range_stats,
    ranges_disjoint, sign_test_all_positive, size_ratios, width_interval,
)


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


def main():
    cells = grid_cells()
    print(f"Grid: {cells['total']} cells (GSM8K {cells['gsm8k']}, MATH {cells['math']})")

    for name, gain, dec in (("GSM8K", GSM8K_GAIN, 1), ("MATH", MATH_GAIN, 0)):
        s = range_stats(gain)
        w = width_interval(gain, dec)
        print(f"{name}: gain {gain[0]}-{gain[1]} pts, width {s['width']} "
              f"(true width in [{w[0]}, {w[1]})), max/min {s['ratio']} "
              f"~ {float(s['ratio']):.2f}x, midpoint {s['midpoint']}")

    d = ranges_disjoint()
    print(f"Ranges disjoint: gap {d['gap_points']} pts, "
          f"min MATH / max GSM8K = {d['min_math_over_max_gsm8k']} "
          f"~ {float(d['min_math_over_max_gsm8k']):.2f}x")

    print(f"Baseline ceilings: +33 pts => SFT <= {baseline_ceiling(Fraction(33))}%, "
          f"+7 => <= {baseline_ceiling(Fraction(7))}%, "
          f"+3.6 => <= {baseline_ceiling(Fraction(36, 10))}%")

    print("Error-cut toy (gain / baseline error):")
    for gain, bases in ((Fraction(33), (20, 40, 60)),
                        (Fraction(8, 10), (80, 90, 95))):
        row = ", ".join(f"base {b}%: {pct(error_cut(Fraction(b), gain))}"
                        for b in bases)
        print(f"  +{gain} pts -> {row}")

    p = sign_test_all_positive(cells["total"])
    print(f"Sign-test toy, all {cells['total']} cells positive: {p} ~ {float(p):.5f}")
    for k in (1, 5, 20, 100):
        print(f"  best-of-{k} configs all-positive (toy): "
              f"{pct(best_of_k_all_positive(cells['total'], k))}")

    r = size_ratios()
    print(f"Size ratios: mid/small {r['mid_over_small']} ~ {float(r['mid_over_small']):.2f}x, "
          f"large/mid {r['large_over_mid']} ~ {float(r['large_over_mid']):.2f}x, "
          f"large/small {r['large_over_small']} ~ {float(r['large_over_small']):.2f}x")

    print(f"Forward-pass floor: {forward_pass_floor()}")


if __name__ == "__main__":
    main()
