"""Lesson 07: networks. A scam spreads from friend to friend.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l07_network.py [seed]
"""
import random
import sys

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = random.Random(seed)
N = 2000

friends = [rng.sample(range(N), 5) for _ in range(N)]   # 5 random friends each
greedy = [rng.random() < 0.6 for _ in range(N)]         # trait: 60 % are greedy
heard = set(rng.sample(range(N), 10))                    # the scammer pitches to 10 people
invested: set[int] = set()

for month in range(1, 13):
    newly = set()
    for person in heard - invested:
        if greedy[person]:                   # AGENT RULE: greedy people invest
            newly.add(person)
    invested |= newly
    for person in newly:                     # investors tell their friends
        for f in friends[person]:
            if rng.random() < 0.5:
                heard.add(f)
    print(f"month {month:2}: heard {len(heard):4}  invested {len(invested):4}")
