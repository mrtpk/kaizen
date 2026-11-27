"""Lesson 17: a decision model in the decision slot.

The model here is a MOCK. It has the same shape as a real decision model:
state + typed questions in, one probability distribution per question out.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l17_decision_model.py
"""
import json
import math
import random
import statistics
from typing import Any


def softmax(scores: dict[str, float]) -> dict[str, float]:
    top = max(scores.values())
    exp = {k: math.exp(v - top) for k, v in scores.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


def mock_decision_model(state: dict[str, float], questions: list[dict[str, Any]]) -> list[dict[str, float]]:
    """MOCK. A real model reads the state as text. This mock uses hand-made scores."""
    answers = []
    for q in questions:
        if q["type"] == "noul":                       # true / false
            p = 1 / (1 + math.exp(12 * state["market"] + 1.5))   # big drop -> "true"
            answers.append({"true": p, "false": 1 - p})
        elif q["type"] == "choice":                   # one option from a list
            scores = {"sell": -8 * state["market"] - 1.5, "hold": 0.5, "buy_more": 6 * state["market"]}
            answers.append(softmax({o: scores[o] for o in q["options"]}))
    return answers


def decide(state: dict[str, float], rng: random.Random, policy: str, gated: list[int]) -> str:
    questions: list[dict[str, Any]] = [{"id": "action", "type": "choice", "options": ["sell", "hold", "buy_more"]}]
    dist = mock_decision_model(state, questions)[0]
    best = max(dist, key=lambda k: dist[k])
    confidence = dist[best]
    if confidence < 0.6:                              # GATE: unsure -> fallback rule
        gated.append(1)
        return "hold"
    if policy == "argmax":                            # always the top option
        return best
    return rng.choices(list(dist), weights=list(dist.values()))[0]   # draw with the seeded rng


def run(seed: int, policy: str, agents: int = 1000) -> tuple[list[float], int]:
    rng = random.Random(seed)
    market = [(-0.35 if rng.random() < 0.15 else rng.gauss(0.07, 0.15)) for _ in range(15)]
    finals: list[float] = []
    gated: list[int] = []
    for _ in range(agents):
        stocks = cash = 0.0
        for r in market:
            stocks = (stocks + 10_000) * (1 + r)
            action = decide({"market": r, "stocks": stocks}, rng, policy, gated)
            if action == "sell":
                cash, stocks = cash + stocks, 0.0
            elif action == "buy_more" and cash > 0:
                stocks, cash = stocks + cash, 0.0
            cash *= 0.98
        finals.append(stocks + cash)
    return finals, len(gated)


# 1. What goes in, and what comes out
state = {"market": -0.35, "stocks": 30_882}
questions: list[dict[str, Any]] = [
    {"id": "panic", "type": "noul", "question": "Is this a panic moment?"},
    {"id": "action", "type": "choice", "options": ["sell", "hold", "buy_more"]},
]
print("state:   ", json.dumps(state))
answers = mock_decision_model(state, questions)
for q, a in zip(questions, answers):
    print(f"{q['id']:8}:", {k: round(v, 2) for k, v in a.items()})

# 2. Use it in a simulation: 1000 agents, one world (seed 5)
for policy in ("argmax", "sample"):
    finals, gated = run(5, policy)
    print(f"{policy:6}: min {min(finals):>8,.0f}  median {statistics.median(finals):>8,.0f}  "
          f"max {max(finals):>8,.0f}  gated decisions {gated}")
