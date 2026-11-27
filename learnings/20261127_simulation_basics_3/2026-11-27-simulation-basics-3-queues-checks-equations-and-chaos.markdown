---
layout: post
title:  "Simulation Basics - Part 3: Queues, checks, equations and chaos"
date:   2026-11-27 00:00:00 +0530
categories: simulation
mathjax: true
---

In an 8-hour bank day, a teller who is busy 97.5 % of the time instead of 90 % makes the average wait grow by more than half. Results like this are why simulation has older, more formal methods next to agents. This note is about them: discrete events, verification, warm-up, equation models, fitting to data, tipping points and chaos.

This is part 3, the last part of the series. [Part 1][part1] covered the loop, agents and emergence, and [part 2][part2] covered what fills the decision slot. As before, every lesson has one small script and one video of about a minute, and every number in the text comes from the scripts.

## How do you simulate a queue, and how do you know the code is right?

### L21: Discrete-event simulation
The earlier lessons use a fixed tick: the loop runs every step, even when nothing happens. A **discrete-event** engine skips the empty time. It keeps a priority queue of future events sorted by time, takes the next one, handles it, and that event can schedule new ones. Python's `heapq` is enough.

One bank day of 8 hours needs 480 events here, instead of 28,800 one-second ticks, and the times are exact. The results are not linear. Averaged over 200 eight-hour days that each start empty, the mean wait at 80 % busy is 5.6 minutes; at 90 %, 10.8; at 97.5 %, 17.8. Going from 80 to 90 % doubles the wait. In the long run, the waits are longer still; [L23](#l23-warm-up-and-replications) shows why a day that starts empty does not reach them.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l21-discrete-event.jpg" src="/assets/videos/simulation/l21-discrete-event.mp4"></video>

The script is available [here][l21].

### L22: Verification and validation
These are two different questions. **Verification** asks: does the code do what I meant? **Validation** asks: does what I meant match reality? This lesson does verification only, with two tools.

The first is an **invariant**, a fact checked with an `assert` in every tick: trades move money, but never create it. It held for 50,000 trades. With `--bug`, the winner gets 0.1 % extra, and the run stops at once with `AssertionError: tick 1: money changed to 50000.0100`. The second is an exact answer for the same model: queueing theory gives a mean wait of 16.2 minutes for the bank, and 5 long runs give 13.5 to 17.5. One run alone can be 17 % off.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l22-verification.jpg" src="/assets/videos/simulation/l22-verification.mp4"></video>

The script is available [here][l22].

### L23: Warm-up and replications
A simulation starts from a state that you chose, often an empty one. The first results describe that start, not the normal situation. To measure the long-run behaviour, drop the first part of each run, the **warm-up**, and use many independent runs, called **replications**.

The bank opens with no queue, so the first 200 customers wait only 10.0 minutes. The mean of all customers is 15.3 minutes. After a 1,000-customer warm-up, it is 16.0, close to the theory value of 16.2. But if a real bank opens empty every morning, the start is real, and you keep it.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l23-warm-up.jpg" src="/assets/videos/simulation/l23-warm-up.mp4"></video>

The script is available [here][l23].

## When do equations replace agents?

### L24: Equation models and the time step
Not every simulation has agents. The SIR epidemic model describes totals of susceptible, infected and recovered people with differential equations:

$$
\frac{dS}{dt} = -\beta \frac{S I}{N}, \quad \frac{dI}{dt} = \beta \frac{S I}{N} - \gamma I, \quad \frac{dR}{dt} = \gamma I
$$

The computer takes small steps: new value = old value + rate × $dt$. This is the **Euler method**, and the step size changes the answer. With a 5-day step, the peak is 3,672 on day 50; with a 0.01-day step, 3,009 on day 38.4. The big step is 22 % too high and 12 days late. Halve the step until the result stops changing: a **convergence test**.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l24-equations.jpg" src="/assets/videos/simulation/l24-equations.mp4"></video>

The script is available [here][l24].

### L25: Agents versus equations
The same epidemic can be an equation model, with one deterministic answer, or an agent model, where each infection and recovery is a dice roll.

One infected person in 1,000, with $R_0 = 3$. The equation model gives 941 ever infected, every time. In the agent model, 11 of 30 runs died out early, because the first sick person recovered before infecting enough others. The other runs became outbreaks with a mean size of 940. This **stochastic fade-out** cannot happen in the equation model: it has no first person, only a smooth fraction.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l25-agents-vs-equations.jpg" src="/assets/videos/simulation/l25-agents-vs-equations.mp4"></video>

The script is available [here][l25].

### L26: Fit to data
"Calibration" has a second meaning in simulation: choose the parameters so that the output matches real data. A simulation usually has no formula for the best parameters, so you search. **Approximate Bayesian computation (ABC) by rejection** draws many random parameter pairs, runs the model with each, and keeps the 1 % closest to the data.

From 12 weekly case counts, the fit finds $\beta$ = 0.361, with a kept range of 0.327 to 0.401, and an $R_0$ range of 2.00 to 2.68. The hidden truth was $R_0$ = 2.50. Report the range, not one best value. And a good fit does not prove the model is right; only data that the fit did not use can test that.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l26-fit-to-data.jpg" src="/assets/videos/simulation/l26-fit-to-data.mp4"></video>

The script is available [here][l26].

### L27: Tipping points
In many systems, a parameter has a **threshold**: below it, almost nothing happens; above it, the behaviour changes in kind. For an epidemic, the threshold is $R_0 = 1$. The final share $z$ of people ever infected solves:

$$
z = 1 - e^{-R_0 z}
$$

At $R_0$ = 1.0, $z$ is 0.0 %. At 1.1, a 10 % change, it is 17.6 %. At 2.5, it is 89.3 %. It means that near the threshold, a small error in the parameter gives a huge error in the forecast.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l27-thresholds.jpg" src="/assets/videos/simulation/l27-thresholds.mp4"></video>

The script is available [here][l27].

## Can a model with no randomness still be unpredictable?

### L28: Chaos
The **logistic map** $x_{n+1} = r x_n (1 - x_n)$ is a one-line population model with no randomness. The script runs it twice, with starts that differ by 0.000000001.

At $r$ = 2.8, the gap shrinks to 1.2e-15 by step 60: both runs settle at the same value. At $r$ = 3.9, the gap is 3.8e-05 at step 20 and 0.4 at step 60: the runs have nothing in common. This is **chaos**. It is still deterministic, since the same start gives the same result, but it makes determinism fragile. A different rounding on another computer is enough to split two worlds.

<video controls playsinline preload="none" style="width:100%;height:auto" poster="/assets/videos/simulation/l28-chaos.jpg" src="/assets/videos/simulation/l28-chaos.mp4"></video>

The script is available [here][l28].

## Let's look at the code
One script runs every lesson of this part and prints each number above. Its checks:

{% highlight python %}
print("From 90 % to 97.5 % busy, the mean wait grows more than 60 %. Is pass?", waits[2] > 1.6 * waits[1])
print("A bug that creates money stops the run at tick 1. Is pass?", "tick 1:" in bug_line)
print("Dropping the warm-up moves the mean closer to theory. Is pass?",
      abs(warm[1] - warm[2]) < abs(all_ - warm[2]))
print("The agent model shows fade-out; the equation model cannot. Is pass?", died > 0)
print("Chaos: the gap grows from 1e-9 to more than 0.1 in 60 steps. Is pass?", gap[60] > 0.1)
# From 90 % to 97.5 % busy, the mean wait grows more than 60 %. Is pass? True
# A bug that creates money stops the run at tick 1. Is pass? True
# Dropping the warm-up moves the mean closer to theory. Is pass? True
# The agent model shows fade-out; the equation model cannot. Is pass? True
# Chaos: the gap grows from 1e-9 to more than 0.1 in 60 steps. Is pass? True
{% endhighlight %}

The full script and the lessons are available [here][folder].

So, in short: check the code with invariants and exact answers, drop the warm-up only when the start is not real, and test the time step until the answer stops changing. Near a threshold or in a chaotic system, report a range or an ensemble, never one path.

That ends the series. A side note tells [how a coding agent made the 28 videos][sidenote].

**Reference:**
+ [Simulation Basics - Part 1: Loops, agents and emergence][part1]
+ [Simulation Basics - Part 2: Game AI, engines and the LLM decision slot][part2]
+ [A contribution to the mathematical theory of epidemics, W. O. Kermack and A. G. McKendrick (1927)][kermack]
+ [The theory of queues with a single server, D. V. Lindley (1952)][lindley]
+ [Approximate Bayesian computation in population genetics, Beaumont, Zhang and Balding (2002)][abc], a later form of ABC with a regression step
+ [Simple mathematical models with very complicated dynamics, Robert M. May (1976)][may]

[part1]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-1-loops-agents-and-emergence.html
[part2]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-2-game-ai-engines-and-the-decision-slot.html
[sidenote]: https://www.thomaspaul.dev/2026/11/202611simulation-basics-side-note-an-agent-made-the-videos.html
[l21]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l21_discrete_event.py
[l22]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l22_verification.py
[l23]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l23_warmup.py
[l24]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l24_equations.py
[l25]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l25_agents_vs_equations.py
[l26]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l26_fit_to_data.py
[l27]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l27_tipping_point.py
[l28]: https://github.com/mrtpk/kaizen/blob/master/learnings/20261127_simulation_basics_3/lessons/l28_chaos.py
[folder]: https://github.com/mrtpk/kaizen/tree/master/learnings/20261127_simulation_basics_3
[kermack]: https://doi.org/10.1098/rspa.1927.0118
[lindley]: https://doi.org/10.1017/S0305004100027638
[abc]: https://doi.org/10.1093/genetics/162.4.2025
[may]: https://doi.org/10.1038/261459a0
