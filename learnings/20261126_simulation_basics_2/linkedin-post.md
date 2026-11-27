# LinkedIn post: Simulation Basics - Part 2: Game AI, engines and the LLM decision slot

**Attach (carousel, in order):** none; the post has the videos.

---

A model that says "80 to 100 %" was right 59 % of the time, the same as when it said "0 to 20 %". After calibration it is honest, and useless.

Every agent in a simulation has one place where it decides. Part 2 of my Simulation Basics series is about what can fill it.

A score: a character uses the fridge when hunger becomes urgent, and nobody wrote "eat at 3:00". A state machine: walk, chop, carry, drop, 15 ticks for 10 wood.

An LLM: the state becomes a prompt, the answer becomes "sell" or "hold", and a cache makes it repeatable. It is not a validated model of a person, so treat it as one more assumption.

A learned rule: after 20,000 simulated years, Q-learning finds "cash after a crash, stocks otherwise". A search finds the same rule with no training, for 1,000,000 simulator steps.

Two engine ideas sit under all of this: lockstep, where computers share only commands and compare hashes, and ECS, where a wolf becomes poisoned by adding one component.

Part 2 of 3, with all 10 videos in the blog post.

#Simulation #GameAI #ReinforcementLearning

---

**First comment:** https://www.thomaspaul.dev/2026/11/202611simulation-basics-2-game-ai-engines-and-the-decision-slot.html
