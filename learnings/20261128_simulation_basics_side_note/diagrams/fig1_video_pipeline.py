"""Figure 1: how one lesson video is made, and which gates stop a wrong video.

Source: the lesson video kit (not public) and the published videos (video_facts.py).
"""

from figkit import row
from svglib import AMBER, BLUE, EMERALD, NEUTRAL, Diagram

d = Diagram(width=1100)
d.header("From a lesson script to a video",
         "Simulation Basics  ·  side note: the pipeline a coding agent built for the 28 lesson videos",
         params="Claude Code (Opus 5.5) · HyperFrames · cloned TTS voice · Whisper · ffmpeg")

y: float = 116
d.panel(y, 170, 1, "What does one video start from?",
        "The lesson script is the source of every number; the narration and the voice come next.")
row(d, y + 74, [
    ("spec", ["re-runs the lesson script", "asserts every narrated number"], BLUE),
    ("voice", ["TTS of the narration", "Whisper word times, >= 97 % match"], BLUE),
    ("project", ["scenes as HTML + GSAP", "captions on the word times"], BLUE),
], NEUTRAL[0])

y += 190
d.panel(y, 170, 2, "What stops a wrong video?",
        "Gates that fail the build, then the render and the sound master.")
row(d, y + 74, [
    ("checks", ["hyperframes check", "16:9 build == saved baseline"], AMBER),
    ("render", ["1920x1080, 30 fps", "one lesson at a time"], EMERALD),
    ("master", ["measured -15.3 to -14.6 LUFS", "true peak <= -1 dBTP"], EMERALD),
], NEUTRAL[0])

y += 190
d.legend(30, y, [(BLUE, "inputs"), (AMBER, "gates"), (EMERALD, "output")])
y = d.footnotes(30, y + 40, ["Simplified: music, sound effects and the quiz countdown are left out.",
                             "The baseline gate compares the generated project files, not the rendered pixels."])
d.save(height=y + 10)
