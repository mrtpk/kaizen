"""Lesson 08: update order. Who acts first changes the result.

10 agents each want 2 food per day. There are only 12 food per day.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l08_update_order.py
"""
import random

N, DAYS, FOOD = 10, 100, 12


def run(mode: str, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    eaten = [0.0] * N
    for _day in range(DAYS):
        if mode == "synchronous":
            # everyone asks from the SAME old state, then the result is applied at once
            requests = [2.0] * N
            scale = min(1.0, FOOD / sum(requests))
            for i in range(N):
                eaten[i] += requests[i] * scale
            continue
        order = list(range(N))
        if mode == "shuffled":
            rng.shuffle(order)                      # a new random order each day
        food = float(FOOD)
        for i in order:                             # sequential: each agent sees what the others left
            take = min(2.0, food)
            food -= take
            eaten[i] += take
    return eaten


for mode in ("fixed", "shuffled", "synchronous"):
    eaten = run(mode)
    print(f"{mode:11}: " + " ".join(f"{e:4.0f}" for e in eaten) + f"   total {sum(eaten):.0f}")
