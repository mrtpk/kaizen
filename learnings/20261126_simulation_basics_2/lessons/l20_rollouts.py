"""Lesson 20: rollouts. Search uses the simulator to look ahead.

The same clustered-crash market as lesson 19 (Q-learning). No learning here.
Before each decision, the agent COPIES the current state, tries each action
in the simulator many times with a random future, and picks the best average.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l20_rollouts.py
"""
import math
import random

ACTIONS = ("stocks", "cash")


def market_step(state: str, rng: random.Random) -> tuple[float, str]:
    crash_p = 0.5 if state == "after_crash" else 0.1
    if rng.random() < crash_p:
        return -0.35, "after_crash"
    return rng.gauss(0.08, 0.12), "after_normal"


def growth(action: str, r: float) -> float:
    return math.log(1 + r if action == "stocks" else 1 - 0.02)


def rollout_value(state: str, first: str, rng: random.Random, horizon: int = 5) -> float:
    """Play one imagined future: 'first' now, then a simple default policy (always stocks)."""
    total, action = 0.0, first
    for _ in range(horizon):
        r, state = market_step(state, rng)
        total += growth(action, r)
        action = "stocks"
    return total


def plan(state: str, rng: random.Random, rollouts: int) -> tuple[str, dict[str, float]]:
    values = {a: sum(rollout_value(state, a, rng) for _ in range(rollouts)) / rollouts for a in ACTIONS}
    return max(values, key=lambda a: values[a]), values


planner_rng = random.Random(1)                   # the agent's imagination
for state in ("after_normal", "after_crash"):
    choice, values = plan(state, planner_rng, rollouts=200)
    shown = ", ".join(f"{a} {v:+.3f}" for a, v in values.items())
    print(f"{state:12}: imagined 5-year growth {shown} -> choose {choice}")

world = random.Random(99)                        # the real world, a different seed
totals = {"rollout planner": 0.0, "always stocks": 0.0}
state, calls = "after_normal", 0
for _ in range(2000):
    choice, _values = plan(state, planner_rng, rollouts=50)
    calls += 2 * 50 * 5
    r, next_state = market_step(state, world)
    totals["rollout planner"] += growth(choice, r)
    totals["always stocks"] += growth("stocks", r)
    state = next_state
for name, total in totals.items():
    print(f"{name:15}: average growth {math.exp(total / 2000) - 1:+.2%} per year")
print(f"simulator steps used by the planner: {calls:,}")
