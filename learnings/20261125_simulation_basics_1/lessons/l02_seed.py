"""Lesson 02: randomness and the seed.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l02_seed.py
"""
import random


def run(seed: int) -> list[str]:
    rng = random.Random(seed)    # SEED: all random draws come from here
    stocks = 0.0
    story = []
    for year in range(1, 11):
        r = rng.gauss(0.07, 0.15)            # random market return
        stocks = (stocks + 10_000) * (1 + r)
        if r < -0.15:
            story.append(f"year {year}: bad year ({r:+.0%})")
    story.append(f"final: {stocks:,.0f}")
    return story


print("seed 7, run A:", run(7))
print("seed 7, run B:", run(7))
print("seed 8       :", run(8))
print("A == B ?", run(7) == run(7))
