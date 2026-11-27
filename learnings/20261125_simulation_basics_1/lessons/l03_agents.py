"""Lesson 03: agents, and a trait is only an IF.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l03_agents.py [seed]
"""
import random
import sys
from dataclasses import dataclass


@dataclass
class Person:                  # one AGENT = one record of numbers
    name: str
    trait: str
    stocks: float = 0.0
    cash: float = 0.0
    sold: bool = False         # True after a panic sale


seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = random.Random(seed)
people = [Person("Theo", "patient"), Person("Sam", "panic")]

for year in range(1, 31):
    r = rng.gauss(0.07, 0.15)
    if rng.random() < 0.08:                  # WORLD RULE: crash
        r = -0.35
        print(f"year {year}: CRASH")
    for p in people:
        p.stocks *= 1 + r
        p.cash *= 1 - 0.02                   # inflation on cash
        if not p.sold:                       # never sold: keep investing
            p.stocks += 10_000
        else:                                # sold once: save in cash
            p.cash += 10_000
        # AGENT RULE: the panic trait is one IF
        if p.trait == "panic" and r < -0.20 and p.stocks > 0:
            print(f"year {year}: {p.name} panic-sells {p.stocks:,.0f}")
            p.cash += p.stocks
            p.stocks = 0.0
            p.sold = True

for p in people:
    print(f"{p.name:5} final {p.cash + p.stocks:>10,.0f}")
