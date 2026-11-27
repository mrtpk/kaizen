"""Lesson 04: one run is a story, many runs are evidence.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l04_many_runs.py
"""
import random


def run(seed: int) -> tuple[float, float]:
    """Return the final money of Theo (patient) and Sam (panic)."""
    rng = random.Random(seed)
    theo = sam_stocks = sam_cash = 0.0
    sold = False
    for _ in range(30):
        r = rng.gauss(0.07, 0.15)
        if rng.random() < 0.08:
            r = -0.35
        theo = (theo + 10_000) * (1 + r)
        if not sold:
            sam_stocks = (sam_stocks + 10_000) * (1 + r)
            if r < -0.20:                    # panic: sell, never come back
                sam_cash, sam_stocks, sold = sam_stocks, 0.0, True
        else:
            sam_cash = (sam_cash + 10_000) * (1 - 0.02)
    return theo, sam_cash + sam_stocks


print("one world (seed 3):", [f"{x:,.0f}" for x in run(3)])

N = 1000
results = [run(s) for s in range(N)]
theo = sum(1 for t, s in results if t > s + 0.01)
sam = sum(1 for t, s in results if s > t + 0.01)
ties = N - theo - sam                        # Sam never sold: same money as Theo
print(f"{N} worlds: Theo wins {theo / N:.0%}, Sam wins {sam / N:.0%}, tie {ties / N:.0%}")
