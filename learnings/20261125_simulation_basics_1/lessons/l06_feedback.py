"""Lesson 06: feedback and emergence.

The agents now move the market. Selling pushes the price down,
and a lower price makes more agents panic.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l06_feedback.py
"""
import random


def crash_depth(seed: int, feedback: bool) -> float:
    rng = random.Random(seed)
    # 200 agents. Each one panics at its own drop level, between -5 % and -50 %.
    thresholds = [-rng.uniform(0.05, 0.50) for _ in range(200)]
    sold = [False] * 200
    price = 1.0
    shock = -0.10                            # the same first shock in every world
    for _day in range(40):
        price *= 1 + shock
        drop = price - 1.0
        new_sellers = 0
        for i, t in enumerate(thresholds):
            if not sold[i] and drop < t:
                sold[i] = True
                new_sellers += 1
        # FEEDBACK: today's sellers decide tomorrow's shock
        shock = -0.0022 * new_sellers if feedback else 0.0
    return price - 1.0


for fb in (False, True):
    depths = [crash_depth(s, fb) for s in range(8)]
    print(f"feedback={fb!s:5}: " + "  ".join(f"{d:+.0%}" for d in depths))
