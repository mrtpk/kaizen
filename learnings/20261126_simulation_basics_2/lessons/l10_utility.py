"""Lesson 10: utility AI, the method of The Sims.

Needs fall every hour. Objects advertise what they give.
The Sim scores each object and uses one of the best.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l10_utility.py
"""
import random

rng = random.Random(1)
needs = {"hunger": 70.0, "energy": 60.0, "fun": 50.0}
decay = {"hunger": 6, "energy": 4, "fun": 5}           # loss per hour
objects = {
    "fridge": {"hunger": 50},
    "bed": {"energy": 60},
    "tv": {"fun": 40, "energy": -5},
    "computer": {"fun": 30},
}
personality = {"fun": 1.5}                              # this Sim loves fun


def score(gains: dict[str, int]) -> float:
    total = 0.0
    for need, gain in gains.items():
        urgency = (100 - needs[need]) ** 2              # low need = very urgent
        total += gain * urgency * personality.get(need, 1.0)
    return total


for hour in range(24):
    for n in needs:
        needs[n] = max(0.0, needs[n] - decay[n])
    ranked = sorted(objects, key=lambda o: score(objects[o]), reverse=True)
    choice = rng.choice(ranked[:2])                     # one of the best two
    for n, g in objects[choice].items():
        needs[n] = min(100.0, needs[n] + g)
    shown = " ".join(f"{n}={v:3.0f}" for n, v in needs.items())
    print(f"{hour:02}:00 {choice:8} {shown}")
