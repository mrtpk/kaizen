"""Lesson 22: verification. Does the code do what I meant?

Two verification tools:
  1. an invariant, checked with an assert in every tick
  2. a comparison with an exact answer for the SAME model (here: queueing theory)
Validation (does the model match reality?) needs real data. This script has none.

Run from the kaizen root (correct code, then a bug that creates money):
  uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l22_verification.py
  uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l22_verification.py --bug
"""
import random
import sys

from l21_discrete_event import simulate_bank

bug = "--bug" in sys.argv

# --- 1. INVARIANT: in this economy, trades move money. They never create it.
rng = random.Random(1)
wealth = [100.0] * 500
START_TOTAL = sum(wealth)
for tick in range(1, 50_001):
    a, b = rng.sample(range(500), 2)
    bet = 0.1 * min(wealth[a], wealth[b])          # 10 % of the poorer one's wealth
    winner, loser = (a, b) if rng.random() < 0.5 else (b, a)
    wealth[loser] -= bet
    wealth[winner] += bet * (1.001 if bug else 1.0)   # the bug: a tiny bit of money from nowhere
    # INVARIANT: total money stays the same (with a small tolerance for float rounding)
    assert abs(sum(wealth) - START_TOTAL) < 1e-6, f"tick {tick}: money changed to {sum(wealth):.4f}"
print(f"invariant held for 50,000 trades: total money is still {sum(wealth):,.2f}")

# --- 2. EXACT ANSWER: the bank from lesson 21 against queueing theory.
# One teller, random arrivals and random service times (an M/M/1 queue). Theory says:
#   mean wait = rho / (mu - lambda), with lambda = 1/arrival, mu = 1/service, rho = lambda/mu
lam, mu = 1 / 2.0, 1 / 1.8
theory = (lam / mu) / (mu - lam)
sims = [simulate_bank(2.0, 1.8, minutes=100_000, seed=s)["mean_wait"] for s in range(5)]
print(f"\nmean wait, theory    : {theory:5.1f} min")
print("mean wait, simulation: " + "  ".join(f"{w:5.1f}" for w in sims) + "   (5 long runs)")
