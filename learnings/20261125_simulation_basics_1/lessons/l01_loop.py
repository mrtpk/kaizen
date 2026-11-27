"""Lesson 01: a simulation is a loop that changes numbers.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l01_loop.py
"""
cash = 0.0                       # STATE: the only thing that exists

for year in range(1, 11):        # LOOP: one pass = one year
    cash += 10_000               # RULE 1: income
    cash *= 1 - 0.03             # RULE 2: inflation eats 3 %
    print(f"year {year:2}: {cash:>9,.0f}")   # MEASURE
