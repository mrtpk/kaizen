"""Lesson 23: warm-up (burn-in). The start of a run is not typical.

The bank from lesson 21 opens empty. Early customers wait less than
customers later in the day. Teller busy 90 %. Theory for the long run: 16.2 min.

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l23_warmup.py
"""
import random

CUSTOMERS, REPLICATIONS = 2000, 500
BUCKET = 200
sums = [0.0] * (CUSTOMERS // BUCKET)

for rep in range(REPLICATIONS):
    rng = random.Random(rep)
    wait = 0.0                                   # the first customer finds an empty bank
    for n in range(CUSTOMERS):
        sums[n // BUCKET] += wait
        service = rng.expovariate(1 / 1.8)
        gap = rng.expovariate(1 / 2.0)           # time until the next customer arrives
        wait = max(0.0, wait + service - gap)    # Lindley's rule for a one-teller queue

print(f"mean wait by customer number, average of {REPLICATIONS} replications:")
for k, total in enumerate(sums):
    mean = total / (BUCKET * REPLICATIONS)
    print(f"  customers {k * BUCKET:4}-{k * BUCKET + BUCKET - 1:4}: {mean:5.1f} min  " + "#" * round(mean))

all_mean = sum(sums) / (CUSTOMERS * REPLICATIONS)
late_mean = sum(sums[5:]) / ((CUSTOMERS - 5 * BUCKET) * REPLICATIONS)
print(f"\nmean of all customers        : {all_mean:5.1f} min")
print(f"mean after a 1000-customer warm-up: {late_mean:5.1f} min   (theory 16.2)")
