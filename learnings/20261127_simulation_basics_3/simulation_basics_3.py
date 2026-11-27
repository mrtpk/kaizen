"""Simulation Basics, part 3: run every lesson of the part and print every number the post uses.

Run from the kaizen root:
  uv run --no-project python learnings/20261127_simulation_basics_3/simulation_basics_3.py
The lessons need only the Python standard library. l22 imports l21; both sit in lessons/.
"""
import re
import subprocess
import sys
from pathlib import Path

LESSONS = Path(__file__).resolve().parent / "lessons"


def run(script: str, *args: str, check: bool = True) -> str:
    """Run one lesson script and return what it prints (stdout, then stderr)."""
    out = subprocess.run([sys.executable, str(LESSONS / script), *args],
                         capture_output=True, text=True, check=check)
    return out.stdout + out.stderr


def nums(text: str) -> list[float]:
    """All numbers in a text; "3,672" counts as 3672, a minus sign is kept."""
    return [float(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?", text)]


def line(text: str, start: str) -> str:
    """The first printed line that starts with `start` (leading spaces ignored)."""
    return next(s for s in text.splitlines() if s.strip().startswith(start))


def main() -> None:
    # L21: discrete events, one teller
    s = run("l21_discrete_event.py")
    ticks = nums(line(s, "one day = "))[-1]
    events = nums(line(s, "one day, event engine"))[0]
    waits = [nums(x)[2] for x in s.splitlines() if "teller busy" in x]
    busy = [nums(x)[1] for x in s.splitlines() if "teller busy" in x]
    print(f"L21 {events:.0f} events instead of {ticks:,.0f} ticks; busy {busy} %: mean wait {waits} min")

    # L22: verification, an invariant and an exact answer
    s = run("l22_verification.py")
    trades = nums(line(s, "invariant held"))[0]
    theory = nums(line(s, "mean wait, theory"))[0]
    sims = nums(line(s, "mean wait, simulation"))[:5]
    print(f"L22 invariant held for {trades:,.0f} trades; theory {theory} min, runs {sims}")
    bug = run("l22_verification.py", "--bug", check=False)
    bug_line = line(bug, "AssertionError")
    print(f"L22 --bug: {bug_line}")
    print(f"L22 worst single run off by {max(abs(x - theory) for x in sims) / theory:.0%}")

    # L23: warm-up
    s = run("l23_warmup.py")
    first = nums(line(s, "customers    0- 199"))[2]
    all_, warm = nums(line(s, "mean of all"))[0], nums(line(s, "mean after"))
    print(f"L23 first 200 customers {first} min; all {all_} min; after a {warm[0]:.0f}-customer warm-up "
          f"{warm[1]} min (theory {warm[2]})")

    # L24: Euler steps for SIR
    s = run("l24_equations.py")
    big, small = nums(line(s, "time step   5.0")), nums(line(s, "time step  0.01"))
    print(f"L24 dt 5: peak {big[1]:,.0f} on day {big[2]}; dt 0.01: peak {small[1]:,.0f} on day {small[2]}; "
          f"{big[1] / small[1] - 1:.0%} too high, {big[2] - small[2]:.0f} days late")

    # L25: agents versus equations, R0 3, 1000 people, 30 runs
    s = run("l25_agents_vs_equations.py")
    eq = nums(line(s, "equation model"))[0]
    died = nums(line(s, "agent model"))[1]
    mean = nums(line(s, "19 became"))[-1]
    print(f"L25 equation {eq:.0f} of 1000; agents: {died:.0f} of 30 died out, outbreaks mean {mean:.0f}")

    # L26: ABC fit
    s = run("l26_fit_to_data.py")
    print("L26", line(s, "beta :").strip())
    print("L26", line(s, "R0   :").strip())

    # L27: final size around R0 = 1
    s = run("l27_tipping_point.py")
    size = {nums(x)[0]: nums(x)[1] for x in s.splitlines()[1:] if x.strip()}
    print(f"L27 ever infected: R0 1.0 {size[1.0]} %, 1.1 {size[1.1]} %, 2.5 {size[2.5]} %")

    # L28: chaos in the logistic map
    s = run("l28_chaos.py")
    calm, chaos = s.split("r = 3.9")
    gap = {k: nums(line(chaos, f"step {k}"))[-1] for k in (20, 60)}
    print(f"L28 r 2.8: gap at step 60 {nums(line(calm, 'step 60'))[-1]:.1e}; "
          f"r 3.9: gap at step 20 {gap[20]:.1e}, at step 60 {gap[60]:.1e}")

    print()
    print("From 90 % to 97.5 % busy, the mean wait grows more than 60 %. Is pass?", waits[2] > 1.6 * waits[1])
    print("A bug that creates money stops the run at tick 1. Is pass?", "tick 1:" in bug_line)
    print("Dropping the warm-up moves the mean closer to theory. Is pass?",
          abs(warm[1] - warm[2]) < abs(all_ - warm[2]))
    print("The agent model shows fade-out; the equation model cannot. Is pass?", died > 0)
    print("Chaos: the gap grows from 1e-9 to more than 0.1 in 60 steps. Is pass?", gap[60] > 0.1)


if __name__ == "__main__":
    main()
