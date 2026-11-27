"""Figure 0: the map of the series. Three parts, ten episode groups, 28 lessons.

Source: the episode groups of the lesson video kit (not public).
"""

from figkit import row
from svglib import AMBER, BLUE, NEUTRAL, VIOLET, Diagram

d = Diagram(width=1100)
d.header("Simulation Basics: the series",
         "Simulation Basics  ·  28 short lessons, each with a script and a video, in three notes",
         params="side note: how a coding agent made the 28 videos")

y: float = 116
d.panel(y, 170, 1, "What is a simulation, and when is its result evidence?",
        "Part 1: a loop, a seed, agents, many runs, and patterns that no rule asked for.")
row(d, y + 74, [
    ("the loop and the seed", ["L01 loop", "L02 seed"], BLUE),
    ("agents and evidence", ["L03 agents, L04 many runs", "L05 statistics, L14 tuning"], BLUE),
    ("emergence", ["L06 feedback, L07 network", "L08 update order, L09 space"], BLUE),
], NEUTRAL[0])

y += 190
d.panel(y, 170, 2, "How do games and agents decide?",
        "Part 2: game AI, game engines, an LLM in the decision slot, learning and look-ahead.")
row(d, y + 74, [
    ("game AI and engines", ["L10 utility AI, L11 state machine", "L12 lockstep, L13 ECS"], AMBER),
    ("the decision slot", ["L15 slot, L16 LLM agent", "L17 model, L18 calibration"], AMBER),
    ("learn or look ahead", ["L19 Q-learning", "L20 rollouts"], AMBER),
], NEUTRAL[0])

y += 190
d.panel(y, 170, 3, "Which classic methods check and explain a simulation?",
        "Part 3: queues and checks, equations and epidemics, and chaos.")
row(d, y + 74, [
    ("queues and checks", ["L21 discrete event", "L22 verification, L23 warm-up"], VIOLET),
    ("equations and epidemics", ["L24 equations, L25 vs agents", "L26 fit, L27 thresholds"], VIOLET),
    ("chaos", ["L28 chaos"], VIOLET),
], NEUTRAL[0])

y += 190
d.legend(30, y, [(BLUE, "part 1"), (AMBER, "part 2"), (VIOLET, "part 3")])
y = d.footnotes(30, y + 40, ["Each box is one episode group of the videos.",
                             "L14 sits in part 1, as it uses the part 1 model.",
                             "Every number in the notes comes from the scripts next to each note."])
d.save(height=y + 10)
