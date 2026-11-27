"""Lesson 26: calibration in the simulation sense. Fit parameters to data.

We have weekly case counts from an outbreak, but not its beta and gamma.
Method: approximate Bayesian computation (ABC) by rejection.
Try many random parameter pairs, run the model, keep the ones that match the data.

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l26_fit_to_data.py
"""
import math
import random


def weekly_cases(beta: float, gamma: float, weeks: int = 12) -> list[float]:
    s, i, n = 9_990.0, 10.0, 10_000.0
    out = []
    for _ in range(weeks):
        week = 0.0
        for _ in range(70):                       # 7 days in steps of 0.1 day
            new = beta * s * i / n * 0.1
            s, i = s - new, i + new - gamma * i * 0.1
            week += new
        out.append(week)
    return out


# 1. The "real" data: made from hidden values, plus reporting noise.
data_rng = random.Random(7)
observed = [c * data_rng.uniform(0.8, 1.2) for c in weekly_cases(0.35, 0.14)]
print("observed weekly cases:", " ".join(f"{c:.0f}" for c in observed))

# 2. ABC rejection: draw parameters, simulate, measure the distance to the data.
rng = random.Random(1)
tries = []
for _ in range(20_000):
    beta, gamma = rng.uniform(0.1, 0.6), rng.uniform(0.05, 0.3)
    sim = weekly_cases(beta, gamma)
    distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(sim, observed)) / len(sim))
    tries.append((distance, beta, gamma))
tries.sort()
kept = tries[:200]                                # keep the best 1 %

for name, k in (("beta", 1), ("gamma", 2)):
    vals = sorted(t[k] for t in kept)
    print(f"{name:5}: best {kept[0][k]:.3f}, kept range {vals[10]:.3f} .. {vals[-10]:.3f}")
r0 = sorted(t[1] / t[2] for t in kept)
print(f"R0   : kept range {r0[10]:.2f} .. {r0[-10]:.2f}   (hidden truth: beta 0.35, gamma 0.14, R0 2.50)")
