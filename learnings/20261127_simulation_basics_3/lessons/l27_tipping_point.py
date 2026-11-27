"""Lesson 27: tipping points. A small change in a parameter, a jump in the result.

For the SIR epidemic, the final share z of people ever infected solves
  z = 1 - exp(-R0 * z)
We solve it by repeating the formula until it stops changing.

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l27_tipping_point.py
"""
import math


def final_size(r0: float) -> float:
    z = 0.999
    for _ in range(10_000):
        z = 1 - math.exp(-r0 * z)
    return z if z > 1e-6 else 0.0


print("R0     ever infected")
for k in range(4, 26, 1):
    r0 = k / 10
    z = final_size(r0)
    print(f"{r0:4.1f}   {z:6.1%}  " + "#" * round(z * 50))
