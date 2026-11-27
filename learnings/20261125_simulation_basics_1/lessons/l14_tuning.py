"""Lesson 14: tuning. Change a parameter until the result hits a target.

Target: Theo (patient) beats Sam (panic) in 60-70 % of worlds.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l14_tuning.py
"""
import random


def outcome(seed: int, crash_p: float) -> str:
    """Who ends with more money: 'theo', 'sam', or 'tie' (Sam never panicked)."""
    rng = random.Random(seed)
    theo = sam_stocks = sam_cash = 0.0
    sold = False
    for _ in range(30):
        r = rng.gauss(0.07, 0.15)
        if rng.random() < crash_p:
            r = -0.35
        theo = (theo + 10_000) * (1 + r)
        if not sold:
            sam_stocks = (sam_stocks + 10_000) * (1 + r)
            if r < -0.20:
                sam_cash, sam_stocks, sold = sam_stocks, 0.0, True
        else:
            sam_cash = (sam_cash + 10_000) * (1 - 0.02)
    if not sold:
        return "tie"
    return "theo" if theo > sam_cash else "sam"


for crash_p in (0.00, 0.04, 0.08, 0.11, 0.13, 0.15, 0.25):
    results = [outcome(s, crash_p) for s in range(1000)]
    theo, tie = results.count("theo") / 1000, results.count("tie") / 1000
    mark = "<- target" if 0.60 <= theo <= 0.70 else ""
    print(f"crash chance {crash_p:.2f}: Theo wins {theo:4.0%}, tie {tie:4.0%}, Sam wins {1 - theo - tie:4.0%} {mark}")
