"""Lesson 15: the decision slot. Rule, human or LLM.

The world is the same. Only the function that decides changes.
A rule, a human or an LLM can fill this slot.

Run from the kaizen root:
  uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l15_decision_slot.py        (rule bots)
  uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l15_decision_slot.py --you  (you play Sam)
"""
import random
import sys
from typing import Callable

Decide = Callable[[int, float, float], str]


def patient_rule(year: int, r: float, stocks: float) -> str:
    return "hold"


def panic_rule(year: int, r: float, stocks: float) -> str:
    return "sell" if r < -0.20 else "hold"


def human(year: int, r: float, stocks: float) -> str:
    answer = input(f"year {year}: market {r:+.0%}, your stocks {stocks:,.0f}. sell or hold? ")
    return "sell" if answer.strip().lower().startswith("s") else "hold"


def run(seed: int, players: dict[str, Decide]) -> None:
    rng = random.Random(seed)
    money = {name: [0.0, 0.0] for name in players}      # [stocks, cash]
    for year in range(1, 16):
        r = -0.35 if rng.random() < 0.15 else rng.gauss(0.07, 0.15)
        for name, decide in players.items():
            m = money[name]
            m[0] = (m[0] + 10_000) * (1 + r)
            if m[0] > 0 and decide(year, r, m[0]) == "sell":   # THE SLOT
                m[1] += m[0]
                m[0] = 0.0
            m[1] *= 0.98
    for name, (s, c) in money.items():
        print(f"{name:5} final {s + c:>10,.0f}")


sam: Decide = human if "--you" in sys.argv else panic_rule
run(seed=5, players={"Theo": patient_rule, "Sam": sam})
