"""Lesson 24: equation models (system dynamics) and the time step.

The SIR epidemic model: S (susceptible) -> I (infected) -> R (recovered).
No agents: only three totals and their rates of change.

  dS/dt = -beta * S * I / N
  dI/dt =  beta * S * I / N - gamma * I
  dR/dt =  gamma * I

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l24_equations.py
"""


def sir(beta: float, gamma: float, n: float, i0: float, days: float, dt: float) -> tuple[float, float, float]:
    """Euler method: new value = old value + rate * dt. Returns (peak infected, peak day, total ever infected)."""
    s, i, r = n - i0, i0, 0.0
    peak, peak_day, t = i, 0.0, 0.0
    while t < days:
        new_inf = beta * s * i / n * dt          # flow S -> I in this step
        new_rec = gamma * i * dt                 # flow I -> R in this step
        s, i, r = s - new_inf, i + new_inf - new_rec, r + new_rec
        t += dt
        if i > peak:
            peak, peak_day = i, t
    return peak, peak_day, r + i


print("beta 0.3, gamma 0.1 (R0 = 3), 10,000 people, 10 infected at the start")
for dt in (5.0, 2.0, 1.0, 0.1, 0.01):
    peak, day, total = sir(0.3, 0.1, 10_000, 10, 200, dt)
    print(f"  time step {dt:5} days: peak {peak:6,.0f} on day {day:5.1f}, ever infected {total:6,.0f}")
