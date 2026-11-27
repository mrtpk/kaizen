"""Lesson 25: agents versus equations. Same epidemic, two kinds of model.

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l25_agents_vs_equations.py
"""
import math
import random

N, BETA, GAMMA = 1000, 0.3, 0.1                  # R0 = 3


def equation_total() -> float:
    s, i = N - 1.0, 1.0
    for _ in range(3000):                         # small steps, long enough to finish
        new_inf, new_rec = BETA * s * i / N * 0.1, GAMMA * i * 0.1
        s, i = s - new_inf, i + new_inf - new_rec
    return N - s


def agent_run(seed: int) -> int:
    """Every person is an agent with a state. One infected person at the start."""
    rng = random.Random(seed)
    state = ["S"] * N
    state[0] = "I"
    while "I" in state:
        infected = state.count("I")
        p = 1 - math.exp(-BETA * infected / N)    # chance that one S person is infected today
        new = [k for k, x in enumerate(state) if x == "S" and rng.random() < p]
        for k, x in enumerate(state):
            if x == "I" and rng.random() < GAMMA:
                state[k] = "R"
        for k in new:
            state[k] = "I"
    return N - state.count("S")


print(f"equation model: {equation_total():.0f} of {N} ever infected, every time")
runs = [agent_run(seed) for seed in range(30)]
fizzled = [x for x in runs if x < 50]
big = [x for x in runs if x >= 50]
print(f"agent model, 30 runs: {len(fizzled)} died out early (sizes {sorted(fizzled)})")
print(f"                      {len(big)} became outbreaks, mean size {sum(big) / len(big):.0f}")
