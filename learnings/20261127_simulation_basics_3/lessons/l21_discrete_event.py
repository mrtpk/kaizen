"""Lesson 21: discrete-event simulation. Jump from event to event.

A bank with one teller. Customers arrive at random times. Each one needs
a random service time. The engine keeps a priority queue of future events.

Run: uv run --no-project python learnings/20261127_simulation_basics_3/lessons/l21_discrete_event.py
"""
import heapq
import random


def simulate_bank(mean_arrival: float, mean_service: float, minutes: float, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    events: list[tuple[float, str]] = [(rng.expovariate(1 / mean_arrival), "arrive")]
    queue: list[float] = []                     # arrival times of the waiting customers
    busy = False
    waits: list[float] = []
    processed = 0
    max_queue = 0
    while events:
        now, kind = heapq.heappop(events)       # the NEXT event, however far away
        if now > minutes:
            break
        processed += 1
        if kind == "arrive":
            heapq.heappush(events, (now + rng.expovariate(1 / mean_arrival), "arrive"))
            if busy:
                queue.append(now)
                max_queue = max(max_queue, len(queue))
            else:
                busy = True
                waits.append(0.0)
                heapq.heappush(events, (now + rng.expovariate(1 / mean_service), "leave"))
        else:                                   # "leave": the teller is free
            if queue:
                waits.append(now - queue.pop(0))
                heapq.heappush(events, (now + rng.expovariate(1 / mean_service), "leave"))
            else:
                busy = False
    return {"customers": len(waits), "mean_wait": sum(waits) / len(waits),
            "max_queue": max_queue, "events": processed}


if __name__ == "__main__":
    day = 8 * 60
    print(f"one day = {day} minutes = {day * 60:,} one-second ticks in a tick engine")
    one = simulate_bank(mean_arrival=2.0, mean_service=1.8, minutes=day, seed=1)
    print(f"one day, event engine: {one['events']:.0f} events, {one['customers']:.0f} customers\n")
    print("a customer arrives every 2.0 min on average; average of 200 days:")
    for service in (1.6, 1.8, 1.95):
        days = [simulate_bank(2.0, service, day, seed=s) for s in range(200)]
        wait = sum(d["mean_wait"] for d in days) / len(days)
        queue = sum(d["max_queue"] for d in days) / len(days)
        print(f"  service {service:4} min (teller busy {service / 2.0:.1%}): "
              f"mean wait {wait:5.1f} min, longest queue {queue:4.1f}")
