"""Simulation Basics, part 2: run every lesson of the part and print every number the post uses.

Run from the kaizen root:
  uv run --no-project python learnings/20261126_simulation_basics_2/simulation_basics_2.py
The lessons need only the Python standard library.
"""
import re
import subprocess
import sys
from pathlib import Path

LESSONS = Path(__file__).resolve().parent / "lessons"


def run(script: str, *args: str) -> str:
    """Run one lesson script and return what it prints."""
    out = subprocess.run([sys.executable, str(LESSONS / script), *args],
                         capture_output=True, text=True, check=True)
    return out.stdout


def nums(text: str) -> list[float]:
    """All numbers in a text; "89,532" counts as 89532, a minus sign is kept."""
    return [float(n.replace(",", "")) for n in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)]


def line(text: str, start: str) -> str:
    """The first printed line that starts with `start` (leading spaces ignored)."""
    return next(s for s in text.splitlines() if s.strip().startswith(start))


def main() -> None:
    # L10: utility AI, urgency = (100 - need) ** 2
    hours = run("l10_utility.py").splitlines()
    first = hours[0].split()[1]
    fridge = next(i for i, x in enumerate(hours) if x.split()[1] == "fridge")
    hunger_before = int(nums(hours[fridge - 1])[2])
    print(f"L10 first action: {first}; first fridge at {hours[fridge][:5]}, hunger before it {hunger_before}")
    print(f"L10 urgency of a need at 20 vs 80: {(100 - 20) ** 2 // (100 - 80) ** 2}x")

    # L11: a state machine, one trip from drop to drop
    s = run("l11_state_machine.py")
    drops = [int(nums(x)[0]) for x in s.splitlines() if "DROP" in x]
    print(f"L11 drops at ticks {drops}: one trip {drops[1] - drops[0]} ticks for 10 wood, "
          f"{10 / (drops[1] - drops[0]):.2f} wood per tick")

    # L12: lockstep, two computers and one missing command
    s = run("l12_lockstep.py")
    a, b, c = (line(s, p) for p in ("computer A", "computer B", "one command removed"))
    hash_a, hash_b, hash_c = (x.split("hash=")[1] for x in (a, b, c))
    print(f"L12 hash A {hash_a}, B {hash_b}, one command removed {hash_c}")
    wolf_a, wolf_c = (int(re.findall(r"wolves at \[\d+, (\d+)\]", x)[0]) for x in (a, c))
    print(f"L12 second wolf attack: tick {wolf_a} vs tick {wolf_c}")

    # L13: ECS, the wolf is poisoned with one line and dies
    s = run("l13_ecs.py")
    print(f"L13 wolf at tick 2: {'wolf@' in line(s, 'tick 2')}; at tick 4: {'wolf@' in line(s, 'tick 4')}")

    # L15: the decision slot, rule bots, seed 5
    s = run("l15_decision_slot.py")
    theo, sam = nums(line(s, "Theo"))[-1], nums(line(s, "Sam"))[-1]
    print(f"L15 Theo {theo:,.0f}, Sam {sam:,.0f}")

    # L17: a decision model, 1000 agents x 15 years in one world
    s = run("l17_decision_model.py")
    am, sp = nums(line(s, "argmax")), nums(line(s, "sample"))
    print(f"L17 argmax: min {am[0]:,.0f} max {am[2]:,.0f}; sample: min {sp[0]:,.0f} median {sp[1]:,.0f} "
          f"max {sp[2]:,.0f}; gated {sp[3]:,.0f} of {1000 * 15:,}")

    # L18: calibration of a probability
    s = run("l18_calibration.py")
    low, high = nums(line(s, "model says   0- 20"))[2], nums(line(s, "model says  80-100"))[2]
    before, temp, platt = (nums(line(s, p))[-1] for p in ("before: model", "temperature only", "temperature +"))
    base = nums(line(s, "before: model"))[2]
    print(f"L18 says 0-20 %: really up {low:.0f} %; says 80-100 %: really up {high:.0f} %; base rate {base:.0f} %")
    print(f"L18 Brier: before {before}, temperature {temp}, temperature + offset {platt}")

    # L19: Q-learning
    s = run("l19_q_learning.py")
    print("L19", line(s, "after     10 years").strip())
    print("L19", line(s, "after  20000 years").strip())
    learned, stocks = nums(line(s, "learned"))[-1], nums(line(s, "always stocks"))[-1]
    print(f"L19 learned {learned:+.2f} % a year, always stocks {stocks:+.2f} % a year")

    # L20: rollouts
    s = run("l20_rollouts.py")
    planner, stocks20 = nums(line(s, "rollout planner"))[-1], nums(line(s, "always stocks"))[-1]
    steps = nums(line(s, "simulator steps"))[-1]
    print(f"L20 after crash: {line(s, 'after_crash').split('-> ')[1]}; planner {planner:+.2f} % a year, "
          f"always stocks {stocks20:+.2f} % a year, {steps:,.0f} simulator steps")

    print()
    print("The same seed and commands give the same hash. Is pass?", hash_a == hash_b != hash_c)
    print("Argmax makes 1000 copies (min == max). Is pass?", am[0] == am[2])
    print("Temperature + offset beats the 50/50 Brier score of 0.25. Is pass?", platt < 0.25 <= temp)
    print("The learned rule beats always stocks. Is pass?", learned > stocks)
    print("The planner, with no training, beats always stocks. Is pass?", planner > stocks20)


if __name__ == "__main__":
    main()
