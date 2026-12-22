"""Simulation study: does the A/B test behave the way the theory says? Everything has a known true answer.

Run:  PYTHONPATH=src python -m abtest.study
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .stats import diff_ci, sample_size_per_arm, two_prop_ztest

P_BASE, REL_LIFT, ALPHA, POWER = 0.10, 0.10, 0.05, 0.80


def aa_false_positive_rate(rng, n, sims=20_000):
    """No true difference. A correct test should reject about alpha of the time."""
    x1, x2 = rng.binomial(n, P_BASE, sims), rng.binomial(n, P_BASE, sims)
    _, p = two_prop_ztest(x1, n, x2, n)
    return float((p < ALPHA).mean())


def empirical_power(rng, n, sims=20_000):
    """True lift exists. Share of experiments that detect it."""
    x1, x2 = rng.binomial(n, P_BASE, sims), rng.binomial(n, P_BASE * (1 + REL_LIFT), sims)
    _, p = two_prop_ztest(x1, n, x2, n)
    return float((p < ALPHA).mean())


def peeking_false_positive_rate(rng, n, looks=10, sims=20_000):
    """No true difference, but the analyst checks `looks` times and stops at the first p < alpha."""
    step = n // looks
    inc1, inc2 = rng.binomial(step, P_BASE, (sims, looks)), rng.binomial(step, P_BASE, (sims, looks))
    c1, c2 = inc1.cumsum(1), inc2.cumsum(1)
    users = step * np.arange(1, looks + 1)
    _, p = two_prop_ztest(c1, users, c2, users)
    return float((p < ALPHA).any(axis=1).mean())


def ci_coverage(rng, n, sims=20_000):
    """Share of 95% intervals that contain the true difference."""
    p2 = P_BASE * (1 + REL_LIFT)
    x1, x2 = rng.binomial(n, P_BASE, sims), rng.binomial(n, p2, sims)
    lo, hi = diff_ci(x1, n, x2, n)
    return float(((lo <= p2 - P_BASE) & (p2 - P_BASE <= hi)).mean())


def underpowered_power(rng, n, sims=20_000):
    return empirical_power(rng, n, sims)


def main(seed: int = 42, out_dir: str = "reports"):
    rng = np.random.default_rng(seed)
    n = sample_size_per_arm(P_BASE, REL_LIFT, ALPHA, POWER)
    res = {
        "setup": {"baseline_rate": P_BASE, "relative_lift": REL_LIFT, "alpha": ALPHA, "target_power": POWER,
                  "simulations_per_check": 20000, "seed": seed},
        "planned_sample_size_per_arm": n,
        "aa_false_positive_rate": aa_false_positive_rate(rng, n),
        "empirical_power_at_planned_n": empirical_power(rng, n),
        "empirical_power_at_one_third_n": underpowered_power(rng, n // 3),
        "peeking_false_positive_rate_10_looks": peeking_false_positive_rate(rng, n, looks=10),
        "ci_coverage_95": ci_coverage(rng, n),
    }
    Path(out_dir).mkdir(exist_ok=True)
    Path(out_dir, "results.json").write_text(json.dumps(res, indent=2))
    md = [
        "| Check | Result | What it should be |", "|---|---|---|",
        f"| Planned sample size per arm | {n:,} | from the power formula |",
        f"| A/A false positive rate | {res['aa_false_positive_rate']:.3f} | about {ALPHA} |",
        f"| Power at planned n | {res['empirical_power_at_planned_n']:.3f} | about {POWER} |",
        f"| Power at one third of planned n | {res['empirical_power_at_one_third_n']:.3f} | much lower (underpowered) |",
        f"| False positive rate when peeking 10 times | {res['peeking_false_positive_rate_10_looks']:.3f} | inflated well above {ALPHA} |",
        f"| 95% CI coverage | {res['ci_coverage_95']:.3f} | about 0.95 |",
    ]
    Path(out_dir, "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


if __name__ == "__main__":
    main()
