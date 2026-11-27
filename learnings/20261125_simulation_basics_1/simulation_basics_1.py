"""Simulation Basics, part 1: run every lesson of the part and print every number the post uses.

Run from the kaizen root:
  uv run --no-project python learnings/20261125_simulation_basics_1/simulation_basics_1.py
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


def ints(text: str) -> list[int]:
    """All integers in a text; "84,900" counts as 84900, a minus sign is kept."""
    return [int(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*", text)]


def line(text: str, start: str) -> str:
    """The first printed line that starts with `start` (leading spaces ignored)."""
    return next(s for s in text.splitlines() if s.strip().startswith(start))


def main() -> None:
    # L01: income 10,000 a year, 3 % inflation, 10 years
    cash = ints(line(run("l01_loop.py"), "year 10"))[1]
    print(f"L01 after 10 years: {cash:,} (paid in 100,000, lost {100_000 - cash:,})")

    # L02: the same seed gives the same world
    s = run("l02_seed.py")
    a, b, c = (ints(line(s, p))[-1] for p in ("seed 7, run A", "seed 7, run B", "seed 8"))
    print(f"L02 seed 7: {a:,} and {b:,}; seed 8: {c:,}")

    # L03: two agents, one IF apart
    s = run("l03_agents.py")
    theo, sam = ints(line(s, "Theo"))[-1], ints(line(s, "Sam  "))[-1]
    print(f"L03 seed 1: Theo {theo:,}, Sam {sam:,} ({sam / theo:.0%} of Theo)")

    # L04: one world, then 1000 worlds
    s = run("l04_many_runs.py")
    one = ints(line(s, "one world"))
    theo_w, sam_w, tie = ints(line(s, "1000 worlds"))[1:]
    print(f"L04 seed {one[0]}: Theo {one[1]:,}, Sam {one[2]:,}; 1000 worlds: "
          f"Theo {theo_w} %, Sam {sam_w} %, tie {tie} %")

    # L05: error of a rate, and sensitivity
    s = run("l05_statistics.py")
    for runs in ("10 runs", "10000 runs"):
        print("L05", line(s, runs).strip())
    for p in ("mean", "crash ", "panic_at"):
        print("L05", line(s, p).strip())

    # L14: tuning the crash chance
    s = run("l14_tuning.py")
    for p in ("crash chance 0.00", "crash chance 0.13"):
        print("L14", line(s, p).strip().replace(" <- target", ""))

    # L06: the same -10 % shock with and without feedback
    s = run("l06_feedback.py")
    off, on = ints(line(s, "feedback=False")), ints(line(s, "feedback=True"))
    print(f"L06 no feedback: {off[0]} % in all {len(off)} worlds; feedback: {max(on)} % to {min(on)} %")

    # L07: a scam on a friend network, two seeds
    inv1 = ints(line(run("l07_network.py", "1"), "month 12"))[-1]
    inv8 = ints(line(run("l07_network.py", "8"), "month 12"))[-1]
    print(f"L07 investors after 12 months: seed 1 {inv1}, seed 8 {inv8}")

    # L08: 10 agents, 12 food a day, 100 days
    s = run("l08_update_order.py")
    fixed, sync = ints(line(s, "fixed"))[:10], ints(line(s, "synchronous"))[:10]
    print(f"L08 fixed: {fixed}; synchronous: {sync}")

    # L09: Schelling, wish 30 % and 50 %
    s30, s50 = run("l09_space.py"), run("l09_space.py", "0.5")
    start, end30 = ints(line(s30, "start"))[-1], ints(line(s30, "after"))[-1]
    end50 = ints(line(s50, "after"))[-1]
    print(f"L09 like-me neighbours: start {start} %, wish 30 % -> {end30} %, wish 50 % -> {end50} %")

    print()
    print("The same seed gives the same world. Is pass?", a == b != c)
    print("One IF halves the final money (Sam < 60 % of Theo). Is pass?", sam < 0.6 * theo)
    print("Feedback makes every crash deeper than the -10 % shock. Is pass?", max(on) < -10)
    print("A fixed order starves the last 4 agents. Is pass?", fixed[-4:] == [0, 0, 0, 0])
    print("The pattern is stronger than the wish (more than 30 % + 30). Is pass?", end30 > 60)


if __name__ == "__main__":
    main()
