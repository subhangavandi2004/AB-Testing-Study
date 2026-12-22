# A/B Testing Study (simulated data)

Does an A/B test behave the way the theory says? Everything here is simulated, so the true answer is always known
(baseline conversion 10%, true relative lift 10%, alpha 0.05, target power 0.80, 20,000 simulated experiments per check, seed 42).

## Results
| Check | Result | What it should be |
|---|---|---|
| Planned sample size per arm | 14,751 | from the power formula |
| A/A false positive rate | 0.049 | about 0.05 |
| Power at planned n | 0.797 | about 0.8 |
| Power at one third of planned n | 0.363 | much lower (underpowered) |
| False positive rate when peeking 10 times | 0.191 | inflated well above 0.05 |
| 95% CI coverage | 0.952 | about 0.95 |

## What it shows
- The sample size formula and two-proportion z-test are correct: the A/A test rejects 4.9% of the time, power lands on target, and 95% intervals cover the truth 95.2% of the time.
- Running at a third of the planned sample size drops power to 36%, so most real effects would be missed.
- Checking results 10 times and stopping at the first p < 0.05 raises the false positive rate from 5% to about 19%. This is why test length should be fixed in advance.

## Run
```bash
pip install -r requirements.txt
PYTHONPATH=src pytest        # 7 tests
PYTHONPATH=src python -m abtest.study
```
