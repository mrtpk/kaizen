"""Lesson 18: calibration. Is "70 %" really 70 %?

A MOCK model predicts "the market rises next year". It looks at the last year
and is very sure of itself. In this world, last year tells nothing about next year.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l18_calibration.py
"""
import math
import random

rng = random.Random(1)
years = [(-0.35 if rng.random() < 0.15 else rng.gauss(0.07, 0.15)) for _ in range(20_001)]
pairs = list(zip(years[:-1], years[1:]))             # (last year, next year)


def mock_logit(last: float) -> float:
    """MOCK model: 'up last year -> up next year', with too much confidence."""
    return 10 * last + 0.2


def prob(last: float, temperature: float, offset: float = 0.0) -> float:
    return 1 / (1 + math.exp(-(mock_logit(last) / temperature + offset)))


def brier(data: list[tuple[float, float]], temperature: float, offset: float = 0.0) -> float:
    """Mean squared gap between the stated probability and what happened (0 or 1)."""
    return sum((prob(a, temperature, offset) - (b > 0)) ** 2 for a, b in data) / len(data)


def report(title: str, data: list[tuple[float, float]], temperature: float, offset: float = 0.0) -> None:
    stated = [prob(a, temperature, offset) for a, _ in data]
    print(f"{title}: model states {min(stated):.0%} .. {max(stated):.0%}, "
          f"really up {sum(b > 0 for _, b in data) / len(data):.0%}, Brier {brier(data, temperature, offset):.3f}")


def reliability(data: list[tuple[float, float]], temperature: float) -> None:
    bins: dict[int, list[int]] = {}
    for a, b in data:
        k = min(int(prob(a, temperature) * 5), 4)    # 5 bins: 0-20 %, ..., 80-100 %
        bins.setdefault(k, []).append(b > 0)
    for k in sorted(bins):
        hits = bins[k]
        print(f"  model says {k * 20:3}-{k * 20 + 20:3} %  ->  really up {sum(hits) / len(hits):4.0%}"
              f"   ({len(hits)} cases)")


fit, test = pairs[:3000], pairs[10_000:]             # fit on one part, test on another
print("before: reliability table")
reliability(test, 1.0)
report("before", test, 1.0)

temps = [float(t) for t in range(1, 101)]
best_t = min(temps, key=lambda t: brier(fit, t))
report(f"temperature only (T={best_t})", test, best_t)

offsets = [o / 100 for o in range(-100, 101, 4)]
best_t2, best_o = min(((t, o) for t in temps[::5] for o in offsets), key=lambda to: brier(fit, *to))
report(f"temperature + offset (T={best_t2}, offset={best_o})", test, best_t2, best_o)
