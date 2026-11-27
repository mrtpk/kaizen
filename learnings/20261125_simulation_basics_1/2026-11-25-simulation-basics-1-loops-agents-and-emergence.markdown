---
layout: post
title:  "Simulation Basics - Part 1: Loops, agents and emergence"
date:   2026-11-25 00:00:00 +0530
categories: simulation
mathjax: true
---

A simulation has no world and no pictures. It has only numbers in memory and a loop that changes them. This series is about what you can build from that, and about when you can trust what it shows. This note is about the basics: the loop, the seed, agents, many runs, and patterns that no rule asked for.

This series consists of 28 short lessons. Each lesson is one small Python script and one video of about a minute. The scripts need only the Python standard library, and every number in the text and in the videos comes from them.

The series:
1. Loops, agents and emergence (this note)
2. [Game AI, engines and the LLM decision slot][part2]
3. [Queues, checks, equations and chaos][part3]

A [side note][sidenote] tells how a coding agent made the 28 videos.

![Three panels. 1: part 1, the loop and the seed (L01, L02), agents and evidence (L03, L04, L05, L14), emergence (L06 to L09). 2: part 2, game AI and engines (L10 to L13), the decision slot (L15 to L18), learn or look ahead (L19, L20). 3: part 3, queues and checks (L21 to L23), equations and epidemics (L24 to L27), chaos (L28).](https://raw.githubusercontent.com/mrtpk/kaizen/master/learnings/20261125_simulation_basics_1/resources/fig0_simulation_series_map.png)
*Figure: the map of the series. Each box is a group of lessons; part 1 is the top row.*

## How does a simulation move through time?

### L01: A simulation is a loop that changes numbers
A simulation has three parts. The **state** is the numbers that exist, the **loop** is time, and the **rules** are the lines inside the loop that change the state. One pass of the loop is one step of time, called a **tick**.

Let's say a person saves 10,000 a year, and inflation takes 3 % each year. After 10 years, they paid in 100,000, but the money is worth 84,900. No line in the script says "lose 15,100". The two rules produce it together.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l01-loop.jpg" src="/assets/videos/simulation/l01-loop.mp4"></video>

The script is available [here][l01].

### L02: Randomness and the seed
A simulation takes its "random" numbers from a **pseudo-random number generator**: an algorithm that computes a long sequence that looks random. The **seed** is the start point of that sequence. The same seed gives the same numbers, and so the same history.

A market simulation with seed 7 ends at 180,818, every time. Seed 8 ends at 179,453. It means that a strange result can be replayed and debugged. The rule: make one generator from the seed, `rng = random.Random(seed)`, and take every random number from it.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l02-seed.jpg" src="/assets/videos/simulation/l02-seed.mp4"></video>

The script is available [here][l02].

## When is a simulation result evidence?

### L03: Agents, and a trait is only an IF
An **agent** is one actor with its own state. World rules act on everyone, for example the market return and a crash. Agent rules act on one agent.

Theo and Sam get the same income and the same market for 30 years. Sam has one extra rule: if the market falls more than 20 %, sell everything. With seed 1, Theo ends with 426,568 and Sam with 227,134, which is 53 % of Theo's money. A "personality" is one `if`.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l03-agents.jpg" src="/assets/videos/simulation/l03-agents.mp4"></video>

The script is available [here][l03].

### L04: One run is a story, many runs are evidence
One seed gives one history, and that history can be lucky. To learn what the rules usually do, run them with many seeds and count. This is called **Monte Carlo**.

In the world of seed 3, Theo ends with 263,054 and Sam with 219,653. That alone proves nothing. Over 1,000 worlds, Theo wins 79 %, Sam wins 18 %, and 3 % are ties: the market never fell far enough to make Sam sell. Count the ties separately, or the rate is wrong.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l04-many-runs.jpg" src="/assets/videos/simulation/l04-many-runs.mp4"></video>

The script is available [here][l04].

### L05: Statistics of many runs
How many runs are enough? A rate from random runs has an error. The 95 % interval of a rate $p$ from $n$ runs is:

$$
p \pm 1.96 \sqrt{\frac{p(1-p)}{n}}
$$

The error shrinks with the square root of the runs. With 10 runs, Theo wins 90.0 % ± 18.6 %, a range that goes above 100 %: the formula is a normal approximation, and it fails for few runs. With 10,000 runs, he wins 79.9 % ± 0.8 %.

Which parameter matters? **Sensitivity analysis** changes one parameter by −20 % and +20 %, with the same seeds for every test. The result swings 11.4 points with the crash size and 10.8 with the average return, but only 3.6 with Sam's own panic level. So "patience wins" rests mostly on two assumed inputs.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l05-statistics.jpg" src="/assets/videos/simulation/l05-statistics.mp4"></video>

The script is available [here][l05].

### L14: Tuning
Writing the rules is the easy part. Tuning the numbers is the hard part: choose a target first, run many seeds, measure, and change one parameter at a time.

The target here is "Theo beats Sam in 60 to 70 % of worlds". With no crashes, Theo wins 62 %, which meets the target, but 34 % of the worlds are ties: Sam never panics, so the two never compete. At a crash chance of 0.13, Theo wins 65 % with 1 % ties. A target number can be met by the wrong world.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l14-tuning.jpg" src="/assets/videos/simulation/l14-tuning.mp4"></video>

The script is available [here][l14].

## Where do the surprises come from?

### L06: Feedback and emergence
So far, the agents only react to the world. The interesting behaviour starts when the agents change the world, and the changed world changes the agents. This is a **feedback loop**: the price falls, some agents sell, the selling pushes the price down, and more agents sell.

Every world starts with the same −10 % shock. Without feedback, the crash stays at −10 % in all 8 worlds. With feedback, it goes to between −24 % and −33 %. No rule says "−33 %". A result that comes from interactions, not from any single rule, is called **emergence**.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l06-feedback.jpg" src="/assets/videos/simulation/l06-feedback.mp4"></video>

The script is available [here][l06].

### L07: Networks
Agents also react to each other. A **network** is a list of friends for each agent, and information, rumours and scams move along its links.

A scammer pitches to 10 of 2,000 people, and each investor tells friends. With seed 1, 562 people invested after 12 months. With seed 8, the chain broke early at 7 investors, because the first people who heard were not greedy enough. Always try a few seeds.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l07-network.jpg" src="/assets/videos/simulation/l07-network.mp4"></video>

The script is available [here][l07].

### L08: Update order
In most engines, agents act one after another inside the loop, so agent 2 sees what agent 1 changed. When agents share something, the order changes the result.

Ten agents each want 2 food a day, and there are only 12. With a fixed order, the first 6 agents get 200 food in 100 days, and the last 4 get 0. Nothing in their rules says so; only their place in the list decides it. With a **synchronous** update, all agents decide from the same old state, the food is split in proportion to the requests, and every agent gets 120.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l08-update-order.jpg" src="/assets/videos/simulation/l08-update-order.mp4"></video>

The script is available [here][l08].

### L09: Space, Schelling's segregation model
Many simulations put agents on a grid, and each agent looks only at its neighbours. In Thomas Schelling's model, each agent is happy when at least 30 % of its neighbours are like it. Unhappy agents move to a random empty cell.

At the start, 52 % of neighbours are alike. After 9 rounds, 76 % are. With a wish of 50 %, it is 86 %. Nobody wanted 76 %. A strong pattern does not prove a strong individual wish: a simulation can show that a mechanism is enough to explain a pattern, not that it is the real cause.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l09-space.jpg" src="/assets/videos/simulation/l09-space.mp4"></video>

The script is available [here][l09].

## Let's look at the code
One script runs every lesson of this part and prints each number above. Its checks:

{% highlight python %}
print("The same seed gives the same world. Is pass?", a == b != c)
print("One IF halves the final money (Sam < 60 % of Theo). Is pass?", sam < 0.6 * theo)
print("Feedback makes every crash deeper than the -10 % shock. Is pass?", max(on) < -10)
print("A fixed order starves the last 4 agents. Is pass?", fixed[-4:] == [0, 0, 0, 0])
print("The pattern is stronger than the wish (more than 30 % + 30). Is pass?", end30 > 60)
# The same seed gives the same world. Is pass? True
# One IF halves the final money (Sam < 60 % of Theo). Is pass? True
# Feedback makes every crash deeper than the -10 % shock. Is pass? True
# A fixed order starves the last 4 agents. Is pass? True
# The pattern is stronger than the wish (more than 30 % + 30). Is pass? True
{% endhighlight %}

The full script and the lessons are available [here][folder].

So, in short: a simulation is a loop over numbers, a seed makes it repeatable, and one run is only a story. The surprises come from interaction: feedback, networks, update order and space make patterns that no single rule asked for.

In [part 2][part2], we will see how games and agents decide: game AI, game engines, and an LLM in the decision slot.

**Reference:**
+ [Simulation Basics - Part 2: Game AI, engines and the LLM decision slot][part2]
+ [Simulation Basics - Part 3: Queues, checks, equations and chaos][part3]
+ [Simulation Basics - Side note: a coding agent made the videos][sidenote]
+ [Dynamic models of segregation, Thomas C. Schelling (1971)][schelling]

[part2]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-2-game-ai-engines-and-the-decision-slot.html
[part3]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-3-queues-checks-equations-and-chaos.html
[sidenote]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-side-note-an-agent-made-the-videos.html
[l01]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l01_loop.py
[l02]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l02_seed.py
[l03]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l03_agents.py
[l04]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l04_many_runs.py
[l05]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l05_statistics.py
[l14]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l14_tuning.py
[l06]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l06_feedback.py
[l07]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l07_network.py
[l08]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l08_update_order.py
[l09]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261125_simulation_basics_1/lessons/l09_space.py
[folder]: https://github.com/mrtpk/kaizen/tree/master/learnings/20261125_simulation_basics_1
[schelling]: https://doi.org/10.1080/0022250X.1971.9989794
