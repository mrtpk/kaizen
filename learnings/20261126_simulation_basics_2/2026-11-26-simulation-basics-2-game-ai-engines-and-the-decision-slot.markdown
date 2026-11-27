---
layout: post
title:  "Simulation Basics - Part 2: Game AI, engines and the LLM decision slot"
date:   2026-11-26 00:00:00 +0530
categories: simulation
mathjax: true
---

Every agent in a simulation has one place in the code where it decides what to do next. This note is about what can fill that place: a score, a state machine, a human, a language model, a model that returns probabilities, a learned rule, or a search. It also covers two engine ideas that games depend on: lockstep and ECS.

This is part 2 of the series. [Part 1][part1] covered the loop, the seed, agents, many runs and emergence. As before, every lesson has one small script and one video of about a minute, and every number in the text comes from the scripts.

## How do game characters decide?

### L10: Utility AI, the method of The Sims
A character has **needs**, numbers from 0 to 100 that go down every hour. Each object **advertises** what it gives, for example "fridge: hunger +50". Each hour, the character scores every object as gain × urgency, with urgency $= (100 - \text{need})^2$, and uses one of the two best.

Let's look at one day. The character watches TV first, because it likes fun. At 03:00, after hunger fell to 52, it uses the fridge. Nobody wrote "eat at 3:00". The square is the trick: a need at 20 is 16 times more urgent than a need at 80, so the worst need wins.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l10-utility-ai.jpg" src="/assets/videos/simulation/l10-utility-ai.mp4"></video>

The script is available [here][l10].

### L11: State machines, the method of strategy-game units
A **finite state machine** gives a unit a few states, and in each state the unit does one thing. A **transition** moves it to the next state when a condition is true: walk to the tree, chop, walk to the camp, drop, and again.

The villager drops wood at tick 13 and again at tick 28. So one trip takes 15 ticks for 10 wood, a gather rate of 0.67 wood per tick. Each tick checks only the current state, so a game can run hundreds of units this way.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l11-state-machine.jpg" src="/assets/videos/simulation/l11-state-machine.mp4"></video>

The script is available [here][l11].

## How do game engines keep a world in order?

### L12: Determinism, replays and lockstep
A simulation is **deterministic** when the same inputs give the same result. The inputs are only the seed and the list of player commands with their ticks. Multiplayer strategy games use this: every computer runs the same simulation, and the network carries only the commands. This is called **lockstep**.

Two computers end with the same state hash, 3986174a. Remove one command at tick 50, and the hash becomes 4d48891d. The second wolf attack also moves from tick 66 to 67, because every random draw after the missing command moved by one place. Games compare hashes like this to find a desync.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l12-lockstep.jpg" src="/assets/videos/simulation/l12-lockstep.mp4"></video>

The script is available [here][l12].

### L13: ECS, a storage pattern for many entities
A class per thing (`Wolf`, `Villager`, `Rock`) breaks down when things mix: a poisoned wolf, a moving rock. An **entity component system** splits everything into three parts. An **entity** is only an id. A **component** is plain data, one table per kind, such as `position` or `health`. A **system** is one function that runs over every entity that has the components it needs.

The wolf becomes poisoned with one line, `poison[2] = 3.0`. There is no new class. The poison system picks it up because the wolf now has both `health` and `poison`, and by tick 4 the wolf is gone.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l13-ecs.jpg" src="/assets/videos/simulation/l13-ecs.mp4"></video>

The script is available [here][l13].

## What fills the decision slot?

### L15: The decision slot
Every engine has a place where an agent decides. I call it the **decision slot**; the function in it is the agent's **policy**. Here it is `decide(year, market_return, stocks) -> "sell" or "hold"`, and the world does not care who fills it: a rule, a human or a model.

With rule bots and seed 5, Theo ends with 54,132 and Sam with 89,532. In this world, the panic rule beats patience. With `--you`, you play Sam yourself and see if you can beat 89,532.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l15-decision-slot.jpg" src="/assets/videos/simulation/l15-decision-slot.mp4"></video>

The script is available [here][l15].

### L16: An LLM fills the decision slot
The world stays the same. Only Sam's `decide` changes, in four steps. The state becomes a prompt, the model answers in a fixed JSON format with a thought and an action, the code accepts only "sell" or "hold", and a failed call falls back to "hold" so the game never stops. A cache keyed by a hash of the prompt makes a rerun repeatable, which an LLM alone is not.

A warning: an LLM agent is not a validated model of a person. Its choices change with small prompt changes and with the model version. Treat it as one more assumption to test. This lesson calls a real model, so it has no script here, only the video.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l16-llm-agent.jpg" src="/assets/videos/simulation/l16-llm-agent.mp4"></video>

### L17: A decision model in the slot
A decision model does not write text. You give it a state and typed questions, and it gives back one probability distribution per question. The model here is a mock with hand-made scores. Your code still has to turn a distribution into an action: take the top option (**argmax**), **sample** with the seeded generator, or **gate**: when the top probability is below 0.6, use a fallback.

Let's say 1,000 agents live 15 years in one world. With argmax, all of them end at 80,004: they are copies. With sampling, they range from 43,661 to 114,155, with a median of 76,749. The gate sent 6,000 of the 15,000 decisions to the fallback.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l17-decision-model.jpg" src="/assets/videos/simulation/l17-decision-model.mp4"></video>

The script is available [here][l17].

### L18: Calibration, is "70 %" really 70 %?
A model is **calibrated** when, of all the times it says 70 %, it is right about 70 % of the time. The **Brier score** is the mean of $(p - \text{outcome})^2$; lower is better, and a 50/50 guess scores 0.25.

The mock predicts "the market rises next year" from last year, in a world where the years are independent. When it says 0 to 20 %, the market rises 59 % of the time; when it says 80 to 100 %, also 59 %. Its Brier score is 0.351. A **temperature** brings it to 0.250, a 50/50 guess. Temperature plus an offset gives 0.244: every answer moves to about the real base rate of 58 %. Now the model is honest, but useless. It needs **resolution** too, and a temperature cannot create that.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l18-calibration.jpg" src="/assets/videos/simulation/l18-calibration.mp4"></video>

The script is available [here][l18].

## Can an agent learn its rule, or look ahead?

### L19: Q-learning
In **reinforcement learning**, the agent finds the rule itself from rewards. **Q-learning** keeps a value $Q$ for each state and action, and after each step moves it a little:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left( r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right)
$$

In this world, crashes come in clusters, and nobody tells the agent. After 10 years, its rule is wrong: stocks after a crash, cash otherwise. After 20,000 years, it is right: cash after a crash, stocks otherwise. On 10,000 new test years, it grows +1.78 % a year, against −1.29 % for "always stocks". This is why reinforcement learning needs a simulator.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l19-q-learning.jpg" src="/assets/videos/simulation/l19-q-learning.mp4"></video>

The script is available [here][l19].

### L20: Rollouts, search looks ahead in the simulator
Search needs no practice. Before each decision, it copies the current state, plays each action followed by a simple default policy for a few years, repeats this with many random futures, and picks the action with the best average. This is a **rollout**, a simple form of the Monte Carlo search that Go programs use.

With no training, the planner finds the same rule as Q-learning: after a crash, choose cash. On 2,000 test years, it grows −0.01 % a year, against −2.48 % for "always stocks" on the same years. The price is compute: 1,000,000 simulator steps.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l20-rollouts.jpg" src="/assets/videos/simulation/l20-rollouts.mp4"></video>

The script is available [here][l20].

## Let's look at the code
One script runs every lesson of this part and prints each number above. Its checks:

{% highlight python %}
print("The same seed and commands give the same hash. Is pass?", hash_a == hash_b != hash_c)
print("Argmax makes 1000 copies (min == max). Is pass?", am[0] == am[2])
print("Temperature + offset beats the 50/50 Brier score of 0.25. Is pass?", platt < 0.25 <= temp)
print("The learned rule beats always stocks. Is pass?", learned > stocks)
print("The planner, with no training, beats always stocks. Is pass?", planner > stocks20)
# The same seed and commands give the same hash. Is pass? True
# Argmax makes 1000 copies (min == max). Is pass? True
# Temperature + offset beats the 50/50 Brier score of 0.25. Is pass? True
# The learned rule beats always stocks. Is pass? True
# The planner, with no training, beats always stocks. Is pass? True
{% endhighlight %}

The full script and the lessons are available [here][folder].

So, in short: the world does not care who fills the decision slot. A score, a state machine, a model, a learned rule or a search can all decide, and each one is only as good as the world it was made or trained in.

In [part 3][part3], we will see the classic methods that check and explain a simulation: queues, verification, equations and chaos.

**Reference:**
+ [Simulation Basics - Part 1: Loops, agents and emergence][part1]
+ [Simulation Basics - Part 3: Queues, checks, equations and chaos][part3]
+ [Simulation Basics - Side note: a coding agent made the videos][sidenote]
+ [1500 Archers on a 28.8: Network Programming in Age of Empires and Beyond][aoe]
+ [Verification of forecasts expressed in terms of probability, Glenn W. Brier (1950)][brier]
+ [Q-learning, Christopher Watkins and Peter Dayan (1992)][watkins]

[part1]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-1-loops-agents-and-emergence.html
[part3]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-3-queues-checks-equations-and-chaos.html
[sidenote]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-side-note-an-agent-made-the-videos.html
[l10]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l10_utility.py
[l11]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l11_state_machine.py
[l12]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l12_lockstep.py
[l13]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l13_ecs.py
[l15]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l15_decision_slot.py
[l17]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l17_decision_model.py
[l18]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l18_calibration.py
[l19]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l19_q_learning.py
[l20]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261126_simulation_basics_2/lessons/l20_rollouts.py
[folder]: https://github.com/mrtpk/kaizen/tree/master/learnings/20261126_simulation_basics_2
[aoe]: https://www.gamedeveloper.com/programming/1500-archers-on-a-28-8-network-programming-in-age-of-empires-and-beyond
[brier]: https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2
[watkins]: https://doi.org/10.1007/BF00992698
