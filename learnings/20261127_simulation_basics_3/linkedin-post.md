# LinkedIn post: Simulation Basics - Part 3: Queues, checks, equations and chaos

**Attach (carousel, in order):** none; the post has the videos.

---

In an 8-hour bank day, a teller who goes from 80 % busy to 90 % busy doubles the average wait, from 5.6 to 10.8 minutes.

Part 3 of my Simulation Basics series is about the classic methods that check and explain a simulation.

Verification is not validation. An assert that money is never created stops a buggy run at tick 1. Matching queueing theory checks the code, not the model.

Start-up bias is real. A bank that opens empty makes the first 200 customers wait 10 minutes; drop that warm-up and the mean moves from 15.3 to 16.0, close to theory's 16.2.

Equations and agents disagree in one way: with one sick person in 1,000, the equation model always gives an outbreak, while 11 of 30 agent runs died out early.

And near a threshold, small errors explode. At R0 = 1.0, nobody gets sick; at 1.1, 17.6 % do. With chaos, a start that differs by 0.000000001 gives an unrelated future after 60 steps.

Part 3 of 3, with all 8 videos in the blog post.

#Simulation #Epidemiology #QueueingTheory

---

**First comment:** https://www.thomaspaul.dev/2026/11/202611simulation-basics-3-queues-checks-equations-and-chaos.html
