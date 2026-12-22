"""Core A/B test maths for a conversion-rate experiment (binary outcome). Works on scalars or numpy arrays."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def sample_size_per_arm(p_base: float, rel_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed per arm to detect a relative lift with a two-sided two-proportion z-test."""
    p2 = p_base * (1 + rel_lift)
    pbar = (p_base + p2) / 2
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    num = (z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p_base * (1 - p_base) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p2 - p_base) ** 2)


def two_prop_ztest(x1, n1, x2, n2):
    """Two-sided pooled z-test. x = conversions, n = users. Returns (z, p_value)."""
    x1, n1, x2, n2 = (np.asarray(v, dtype=float) for v in (x1, n1, x2, n2))
    p1, p2, pooled = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = np.divide(p2 - p1, se, out=np.zeros_like(se), where=se > 0)
    return z, 2 * (1 - norm.cdf(np.abs(z)))


def diff_ci(x1, n1, x2, n2, level: float = 0.95):
    """Wald confidence interval for p2 - p1 (unpooled)."""
    x1, n1, x2, n2 = (np.asarray(v, dtype=float) for v in (x1, n1, x2, n2))
    p1, p2 = x1 / n1, x2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = norm.ppf(1 - (1 - level) / 2)
    d = p2 - p1
    return d - z * se, d + z * se
