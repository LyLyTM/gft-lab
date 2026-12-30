"""Exact-Fraction audit of the arXiv:2612.44613 abstract.

Gradient-Guided Fine-Tuning (GFT) vs supervised fine-tuning (SFT) on three
math benchmarks (GSM8K, MATH Intermediate Algebra, MATH Precalculus) across
three Qwen3 sizes (0.6B, 1.7B, 4B). The abstract reports only gain ranges
for the best GFT configuration: +0.8-3.6 points on GSM8K and +7-33 points
on the two MATH subjects. No absolute accuracies, per-cell gains, number of
configurations tried, seeds, confidence intervals, or compute cost.

Everything here is exact rational arithmetic on those reported numbers plus
clearly-labelled toy models. No training is reproduced.
"""
from fractions import Fraction

BENCHMARKS = ("GSM8K", "MATH Intermediate Algebra", "MATH Precalculus")
MODEL_SIZES_B = (Fraction(6, 10), Fraction(17, 10), Fraction(4))
GSM8K_GAIN = (Fraction(8, 10), Fraction(36, 10))   # points, min-max over sizes
MATH_GAIN = (Fraction(7), Fraction(33))            # points, min-max over 2x3 cells


def grid_cells():
    """Total benchmark x size cells, split by gain-range group."""
    return {
        "total": len(BENCHMARKS) * len(MODEL_SIZES_B),
        "gsm8k": len(MODEL_SIZES_B),
        "math": 2 * len(MODEL_SIZES_B),
    }


def range_stats(gain):
    lo, hi = gain
    return {"width": hi - lo, "ratio": hi / lo, "midpoint": (lo + hi) / 2}


def ranges_disjoint():
    """Smallest MATH gain vs largest GSM8K gain."""
    return {
        "gap_points": MATH_GAIN[0] - GSM8K_GAIN[1],
        "min_math_over_max_gsm8k": MATH_GAIN[0] / GSM8K_GAIN[1],
    }


def baseline_ceiling(gain_points):
    """A gain of g points implies the SFT baseline was at most 100-g %."""
    return Fraction(100) - gain_points


def error_cut(baseline_pct, gain_points):
    """Fraction of the baseline error removed by a gain, toy table input."""
    return gain_points / (Fraction(100) - baseline_pct)


def sign_test_all_positive(cells):
    """Toy: P(all cells positive | coin flip), ignoring config selection."""
    return Fraction(1, 2 ** cells)


def best_of_k_all_positive(cells, configs):
    """Toy winner's-curse: P(at least one of k configs is all-positive)
    under independence. The abstract does not state k."""
    p_one = sign_test_all_positive(cells)
    return 1 - (1 - p_one) ** configs


def size_ratios():
    a, b, c = MODEL_SIZES_B
    return {"mid_over_small": b / a, "large_over_mid": c / b, "large_over_small": c / a}


def rounding_interval(value, decimals):
    """True-value interval implied by rounding to `decimals` places."""
    half = Fraction(1, 2 * 10 ** decimals)
    return (value - half, value + half)


def width_interval(gain, decimals):
    """Interval for the true range width given rounded endpoints."""
    lo = rounding_interval(gain[0], decimals)
    hi = rounding_interval(gain[1], decimals)
    return (hi[0] - lo[1], hi[1] - lo[0])


def forward_pass_floor():
    """Toy pass accounting per training example.

    SFT: 1 forward (+backward). GFT as described: generate a student
    response (autoregressive decode), replay reference and student
    reasoning through the model (2 forwards), gradients of the
    reference-answer NLL (backward), alignment loss across all decoder
    layers, KL on student-generated contexts. The abstract reports no
    wall-clock or FLOP cost, so only the pass floor is countable.
    """
    return {"sft_forwards": 1, "gft_replay_forwards": 2,
            "gft_extra": "student generation + KL contexts, unpriced"}
