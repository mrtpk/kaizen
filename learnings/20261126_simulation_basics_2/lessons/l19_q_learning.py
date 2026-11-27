"""Lesson 19: Q-learning. The agent learns its own rule.

In this world, crashes come in clusters: after a crash, the chance of
another crash is 50 %. Nobody tells the agent this. It must find out.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l19_q_learning.py
"""
import math
import random

STATES = ("after_crash", "after_normal")
ACTIONS = ("stocks", "cash")


def market_step(state: str, rng: random.Random) -> tuple[float, str]:
    crash_p = 0.5 if state == "after_crash" else 0.1
    if rng.random() < crash_p:
        return -0.35, "after_crash"
    return rng.gauss(0.08, 0.12), "after_normal"


def reward(action: str, r: float) -> float:
    growth = 1 + r if action == "stocks" else 1 - 0.02
    return math.log(growth)                         # log growth: the right reward for money


rng = random.Random(1)
q = {(s, a): 0.0 for s in STATES for a in ACTIONS}  # the Q-table: value of each action in each state
alpha, epsilon, gamma = 0.05, 0.1, 0.9              # learning rate, exploration rate, discount factor
state = "after_normal"

for step in range(1, 20_001):
    if rng.random() < epsilon:                      # EXPLORE: try something random
        action = rng.choice(ACTIONS)
    else:                                           # EXPLOIT: use the best known action
        action = max(ACTIONS, key=lambda a: q[(state, a)])
    r, next_state = market_step(state, rng)
    # Q-LEARNING UPDATE: reward now + discounted value of the best action in the next state
    target = reward(action, r) + gamma * max(q[(next_state, a)] for a in ACTIONS)
    q[(state, action)] += alpha * (target - q[(state, action)])
    state = next_state
    if step in (10, 100, 1000, 20_000):
        policy = {s: max(ACTIONS, key=lambda a: q[(s, a)]) for s in STATES}
        print(f"after {step:6} years: {policy}")

print("Q-table:", {k: round(v, 3) for k, v in q.items()})

# test the learned rule against "always stocks" on new years
test = random.Random(99)
totals = {"learned": 0.0, "always stocks": 0.0}
state = "after_normal"
for _ in range(10_000):
    r, next_state = market_step(state, test)
    learned = max(ACTIONS, key=lambda a: q[(state, a)])
    totals["learned"] += reward(learned, r)
    totals["always stocks"] += reward("stocks", r)
    state = next_state
for name, total in totals.items():
    print(f"{name:13}: average growth {math.exp(total / 10_000) - 1:+.2%} per year")
