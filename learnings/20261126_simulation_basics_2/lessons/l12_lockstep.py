"""Lesson 12: determinism and replays, the lockstep idea.

Same seed + same commands = same world. A replay is only these two things.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l12_lockstep.py
"""
import hashlib
import random


def simulate(seed: int, commands: dict[int, str]) -> str:
    rng = random.Random(seed)
    wood = food = 0
    wolves = []
    for tick in range(100):
        cmd = commands.get(tick, "")
        if cmd == "chop":
            wood += rng.randint(1, 3)
        elif cmd == "farm":
            food += rng.randint(2, 4)
        if rng.random() < 0.05:                  # random event: wolves
            food = max(0, food - 5)
            wolves.append(tick)
    state = f"wood={wood} food={food} wolves at {wolves}"
    return state + " hash=" + hashlib.sha1(state.encode()).hexdigest()[:8]


# A replay file holds only the seed and the commands.
seed = 42
commands = {t: ("chop" if t % 2 else "farm") for t in range(100)}
print("computer A:         ", simulate(seed, commands))
print("computer B:         ", simulate(seed, commands))
changed = dict(commands)
del changed[50]                                  # one command is missing: one random draw fewer
print("one command removed:", simulate(seed, changed))
