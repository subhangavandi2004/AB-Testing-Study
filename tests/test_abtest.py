import numpy as np
from abtest.stats import diff_ci, sample_size_per_arm, two_prop_ztest
from abtest import study


def test_sample_size_matches_textbook_range():
    assert 14_000 < sample_size_per_arm(0.10, 0.10) < 15_500  # 10% -> 11%


def test_bigger_effect_needs_fewer_users():
    assert sample_size_per_arm(0.10, 0.20) < sample_size_per_arm(0.10, 0.10)


def test_ztest_known_case():
    z, p = two_prop_ztest(100, 1000, 150, 1000)
    assert z > 0 and p < 0.001


def test_ztest_identical_groups_not_significant():
    z, p = two_prop_ztest(100, 1000, 100, 1000)
    assert float(p) > 0.99


def test_ci_contains_observed_difference():
    lo, hi = diff_ci(100, 1000, 150, 1000)
    assert lo < 0.05 < hi


def test_aa_false_positive_rate_close_to_alpha():
    assert 0.04 < study.aa_false_positive_rate(np.random.default_rng(1), 5000, sims=10_000) < 0.06


def test_power_close_to_target_and_peeking_inflates_errors():
    rng = np.random.default_rng(2)
    n = sample_size_per_arm(0.10, 0.10)
    assert 0.76 < study.empirical_power(rng, n, sims=10_000) < 0.84
    assert study.peeking_false_positive_rate(rng, n, looks=10, sims=5_000) > 0.12
