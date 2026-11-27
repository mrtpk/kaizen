"""Lesson 28: chaos. No randomness, and still unpredictable.

The logistic map: x_next = r * x * (1 - x). A simple population model.
Two runs start one billionth apart. No random numbers at all.

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l28_chaos.py
"""


def trajectory(r: float, x: float, steps: int) -> list[float]:
    out = []
    for _ in range(steps):
        x = r * x * (1 - x)
        out.append(x)
    return out


for r, label in ((2.8, "calm"), (3.9, "chaotic")):
    a = trajectory(r, 0.2, 60)
    b = trajectory(r, 0.2 + 1e-9, 60)
    print(f"r = {r} ({label})")
    for step in (1, 10, 20, 30, 40, 50, 60):
        print(f"  step {step:2}: run A {a[step - 1]:.6f}  run B {b[step - 1]:.6f}  "
              f"gap {abs(a[step - 1] - b[step - 1]):.1e}")
