"""Lesson 05: statistics of many runs. How many runs? Which parameter matters?

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l05_statistics.py
"""
import math
import random

BASE = {"mean": 0.07, "vol": 0.15, "crash_p": 0.08, "crash": -0.35, "panic_at": -0.20}


def theo_beats_sam(seed: int, p: dict[str, float]) -> bool:
    """True when Theo ends with more money. A tie (Sam never panicked) is not a win."""
    rng = random.Random(seed)
    theo = sam_stocks = sam_cash = 0.0
    sold = False
    for _ in range(30):
        r = rng.gauss(p["mean"], p["vol"])
        if rng.random() < p["crash_p"]:
            r = p["crash"]
        theo = (theo + 10_000) * (1 + r)
        if not sold:
            sam_stocks = (sam_stocks + 10_000) * (1 + r)
            if r < p["panic_at"]:
                sam_cash, sam_stocks, sold = sam_stocks, 0.0, True
        else:
            sam_cash = (sam_cash + 10_000) * (1 - 0.02)
    return sold and theo > sam_cash


def win_rate(p: dict[str, float], runs: int) -> float:
    return sum(theo_beats_sam(s, p) for s in range(runs)) / runs


print("1. How many runs? (95 % interval = rate +/- 1.96 * sqrt(rate * (1 - rate) / runs))")
for runs in (10, 100, 1000, 10_000):
    rate = win_rate(BASE, runs)
    half = 1.96 * math.sqrt(rate * (1 - rate) / runs)
    print(f"   {runs:6} runs: Theo wins {rate:5.1%}  +/- {half:5.1%}")

print("\n2. Sensitivity: change each parameter by -20 % and +20 % (same 2000 seeds each time)")
base = win_rate(BASE, 2000)
print(f"   base: {base:.1%}")
for name in BASE:
    low = win_rate(dict(BASE, **{name: BASE[name] * 0.8}), 2000)
    high = win_rate(dict(BASE, **{name: BASE[name] * 1.2}), 2000)
    print(f"   {name:9}: {low:5.1%} .. {high:5.1%}   swing {abs(high - low):5.1%}")
